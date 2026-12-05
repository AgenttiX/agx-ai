# SPDX-License-Identifier: Apache-2.0
"""agx-ai: paged attention for Intel GPUs without XMX (attn.cl), called by the Triton backend's unified_attention().

On GPUs without XMX/DPAS (e.g. Meteor Lake's Xe-LPG), Triton's tl.dot compiles to slow FMA loops, and its attention
kernel needs more shared memory than the 64 KiB of these GPUs for Gemma 4's head size of 512. This kernel computes
the attention with register-blocked FP32 FMAs (and DP4A for Q K^T with the int8 per-token-head KV cache) from an FP16
or int8 cache, see attn.cl. Enabled with VLLM_XPU_OCL_ATTN=1 (the
default on XPU in this image); unsupported cases fall back to Triton.
"""

import os
from typing import Any

import torch

from . import ocl

ENABLED = os.environ.get("VLLM_XPU_OCL_ATTN", "1") == "1"
# Decoding (at most this many query tokens per sequence) splits the keys into segments of about SEG_TOKENS keys
# (at most MAX_SEGMENTS), so that a single sequence fills the GPU.
DECODE_MAX_QUERY_LEN = 8
SEG_TOKENS = int(os.environ.get("VLLM_XPU_OCL_ATTN_SEG_TOKENS", "256"))
MAX_SEGMENTS = 64
LOG2E = 1.4426950408889634
EXTRA_OPTS = " " + os.environ.get("AGX_ATTN_OPTS", "").replace(",", " ")


def supported(q: torch.Tensor, k: torch.Tensor, head_size: int, kv_int8: bool, kv_quantized: bool, causal: bool,
              window_size: Any, softcap: float, mm_prefix_range: torch.Tensor | None = None,
              mm_prefix_clamp_sliding_window: bool = False, **unsupported: object) -> bool:
    """Whether the kernel supports these arguments of unified_attention() (any unsupported feature set: no).

    The bidirectional ranges of images and video (mm_prefix_range [num_seqs, ranges, 2]) only within the sliding
    window (Gemma 4's mm_prefix_clamp_sliding_window) or without one: the kernel does not let a range widen the window.
    """
    if not (ENABLED and q.device.type == "xpu" and causal is True and not softcap):
        return False
    if mm_prefix_range is not None and (mm_prefix_range.ndim != 3 or not (
            mm_prefix_clamp_sliding_window or window_size is None or window_size[0] < 0)):
        return False
    if (kv_quantized and not kv_int8) or any(v is not None and v is not False for v in unsupported.values()):
        return False
    if (q.dtype != torch.float16 or head_size % 64 != 0 or q.shape[1] % k.shape[2] != 0
            or q.shape[1] // k.shape[2] not in (1, 2, 4, 8, 16)):
        return False
    # The K and V rows are read as 16-byte vectors. V starts k.shape[3] elements after K (a split of the same cache);
    # int8 per-token-head caches have their scales padded to 16 bytes (_pth_scale_pad_bytes() of vllm-intel.patch).
    if k.data_ptr() % 16 or any(st * k.element_size() % 16 for st in (*k.stride()[:3], k.shape[3])):
        return False
    return window_size is None or window_size[1] in (0, -1)


def _geometry(d: int, g: int, kv_int8: bool, decode: bool) -> tuple[int, int, int, int, int]:
    """Return the tile geometry of attn.cl: R, NSG, RB, PCG and SBUF.

    R rows (BQ = R / G tokens), NSG subgroups, RB rows per subgroup in Q K^T, PCG column groups in P V, SBUF S buffers.

    The P V accumulators (R x D per work-group) are spread over the NSG x 16 lanes, 32 floats per lane (with 64, the
    kernel spills), and each subgroup reads one 4-byte word of each V row per lane (4 int8 or 2 FP16 columns).
    Measured on the Meteor Lake iGPU: 16 rows per work-group for the int8 cache, 32 for FP16 (twice the bytes per key:
    more reuse pays). Decoding (G x query tokens <= 8): 8 rows, 8 subgroups, whose tiles of 128 keys are split into
    segments.
    """
    if decode:
        r = max(8, g)
        nsg = 8 * r // 8
    else:
        r = max(16 if kv_int8 else 32, g)
        nsg = min(64, max(1, r * d // 512))
    rb = 8 if r >= 8 else r
    while nsg % (r // rb):
        rb *= 2
    wpl = 4 if kv_int8 else 2
    pcg = max(1, d // (16 * wpl))
    while nsg % pcg or r % (nsg // pcg):
        pcg //= 2
    # Two S buffers if they fit in the 64 KiB of shared memory with Q.
    n = 16 * nsg * rb // r
    q_bytes = r * d * (1 if kv_int8 else 2) + (r * d // 16 if kv_int8 else 0)
    sbuf = 2 if q_bytes + 2 * (r * n * 4 + n * 8) + r * 12 <= 64 * 1024 else 1
    return r, nsg, rb, pcg, sbuf


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, cu_seqlens_q: torch.Tensor,
              max_seqlen_q: int, seqused_k: torch.Tensor, max_seqlen_k: int, block_table: torch.Tensor,
              softmax_scale: float, window_size: Any, kv_int8: bool, k_scale_cache: torch.Tensor | None,
              v_scale_cache: torch.Tensor | None, mm_prefix_range: torch.Tensor | None = None) -> None:
    """The attention of the queries q [T, Hq, D] over the paged KV cache into out.

    mm_prefix_range [num_seqs, ranges, 2]: inclusive ranges of positions that attend to each other bidirectionally.
    """
    t, hq, d = q.shape
    hkv = k.shape[2]
    g = hq // hkv
    window = window_size[0] if window_size is not None and window_size[0] >= 0 else -1
    num_seqs = cu_seqlens_q.shape[0] - 1
    decode = max_seqlen_q <= DECODE_MAX_QUERY_LEN
    r, nsg, rb, pcg, sbuf = _geometry(d, g, kv_int8, decode and max_seqlen_q * g <= 8)
    if os.environ.get("AGX_ATTN_GEOM"):
        r, nsg, rb, pcg, sbuf = (int(x) for x in os.environ["AGX_ATTN_GEOM"].split(","))
    bq = r // g
    tiles = t // bq + num_seqs
    nseg = 1
    if decode:
        span = min(max_seqlen_k, window + max_seqlen_q) if window >= 0 else max_seqlen_k
        nseg = max(1, min(MAX_SEGMENTS, span // SEG_TOKENS))
    opts = (f"-DD={d} -DG={g} -DR={r} -DNSG={nsg} -DRB={rb} -DPCG={pcg} -DSBUF={sbuf}"
            + (" -cl-intel-256-GRF-per-thread" if os.environ.get("AGX_ATTN_GRF", "256") == "256" else "")
            + (" -DKV_INT8" if kv_int8 else "") + (" -DMM" if mm_prefix_range is not None else "") + EXTRA_OPTS)
    # 32-bit offsets into the caches where they fit
    if max(k.shape[0] * k.stride(0), v.shape[0] * v.stride(0)) >= 2**31:
        opts += " -DADDR64"
    po = pm = pl = None
    if nseg > 1:
        po = torch.empty((nseg, t, hq, d), dtype=torch.float32, device=q.device)
        pm = torch.empty((nseg, t, hq), dtype=torch.float32, device=q.device)
        pl = torch.empty((nseg, t, hq), dtype=torch.float32, device=q.device)
    ks = k_scale_cache if kv_int8 else None
    vs = v_scale_cache if kv_int8 else None
    s_sb, s_st, s_sh = ks.stride() if ks is not None else (0, 0, 0)
    mm = mm_prefix_range.contiguous() if mm_prefix_range is not None else None
    ocl.launch(
        ocl.kernel("attn.cl", "attn", opts),
        [tiles * nsg * 16, hkv, nseg],
        [nsg * 16, 1, 1],
        [q, q.stride(0), k, v, ks, vs, k.stride(0), k.stride(1), k.stride(2), s_sb, s_st, s_sh,
         block_table, block_table.stride(0), k.shape[1], cu_seqlens_q, seqused_k, num_seqs,
         out, out.stride(0), t, hq, float(softmax_scale) * LOG2E, window, nseg, po, pm, pl,
         mm, mm.shape[1] if mm is not None else 0],
    )
    if nseg > 1:
        ocl.launch(ocl.kernel("attn.cl", "attn_combine", opts), [d // 8, hq, t], [d // 8, 1, 1],
                   [po, pm, pl, out, out.stride(0), t, hq, nseg])
