# SPDX-License-Identifier: Apache-2.0
"""agx-ai: causal attention of prompt chunks over the paged FP16 KV cache for gfx906 (attn16.hip, in the image).

Called by unified_attention() of vLLM's Triton backend (kernels.patch) for the cases it supports: FP16 queries and
cache, heads of 128, causal attention without a window, a block size of 16, and prompt chunks (max_seqlen_q > 1; the
decoding steps stay with Triton). Qwen3-Embedding-4B's attention took 2.7 times less time than with Triton's kernel
and its tuned gfx906 tiles. VLLM_GFX906_ATTN16=0 turns it off.
"""

import ctypes
import functools
import os
from pathlib import Path

import torch

ENABLED: bool = os.environ.get("VLLM_GFX906_ATTN16", "1") != "0"
HEAD_SIZE = 128
BLOCK_SIZE = 16
ROWS = 64  # query rows per workgroup: 64 / G tokens of the G query heads of a KV head
_P, _L, _I = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
# The values in words of two keys, [blocks][KV heads][128][block size / 2], and the keys, [blocks][KV heads][block size]
# [128] (one pair per device and cache shape)
_mirrors: dict[tuple[torch.device, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


class _Args(ctypes.Structure):
    """Args of attn16.hip."""

    _fields_ = [
        ("q", _P), ("q_t", _L), ("q_h", _L), ("kc", _P), ("vc", _P), ("st_b", _L), ("st_s", _L), ("st_h", _L),
        ("bt", _P), ("bt_s", _L), ("seqk", _P), ("cuq", _P), ("out", _P), ("o_t", _L), ("o_h", _L),
        ("vt", _P), ("kt", _P),
        ("seqs", _I), ("Hq", _I), ("Hk", _I), ("G", _I), ("bs", _I), ("blocks_per_seq", _I),
        ("scale_log2", ctypes.c_float),
    ]


@functools.cache
def _lib() -> ctypes.CDLL:
    """The compiled kernels."""
    return ctypes.CDLL(str(Path(__file__).resolve().parent / "libagx_attn16.so"))


def supported(
    q: torch.Tensor, k: torch.Tensor, block_table: torch.Tensor, cu_seqlens_q: torch.Tensor, seqused_k: torch.Tensor,
    max_seqlen_q: int, kv_quantized: bool, causal: bool | torch.Tensor, window_size: tuple[int, int] | None,
    softcap: float, **unsupported: object
) -> bool:
    """Whether the kernel supports these arguments of unified_attention() (any unsupported feature set: no)."""
    heads_q, heads_kv = q.shape[1], k.shape[2]
    return (
        ENABLED
        and max_seqlen_q > 1
        and not kv_quantized
        and causal is True
        and not softcap
        and all(v is None or v is False for v in unsupported.values())
        and (window_size is None or tuple(window_size) == (-1, -1))
        and q.dtype == k.dtype == torch.float16
        and q.shape[2] == k.shape[3] == HEAD_SIZE
        and heads_q % heads_kv == 0
        and ROWS % (heads_q // heads_kv) == 0
        and k.shape[1] == BLOCK_SIZE
        and q.stride(2) == 1
        and k.stride(3) == 1
        and block_table.stride(1) == 1
        and all(t.dtype == torch.int32 for t in (block_table, cu_seqlens_q, seqused_k))
    )

def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor, max_seqlen_k: int, block_table: torch.Tensor, softmax_scale: float
) -> None:
    """Compute the causal attention of the queries q [T, Hq, 128] over the paged cache into out.

    The kernels read the lengths from the device (seqused_k, cu_seqlens_q); the host's values only size the launch.
    """
    num_tokens, heads_q, _ = q.shape
    num_blocks, block_size, heads_kv, head_size = k.shape
    if v.stride() != k.stride() or out.stride(2) != 1:
        raise ValueError("agx_gfx906: unexpected layout of the KV cache or the output")
    key = (k.device, num_blocks, heads_kv, block_size)
    mirrors = _mirrors.get(key)
    if mirrors is None:
        # Zeros: blocks that no sequence of a step has written are read only with P = 0
        mirrors = (
            torch.zeros(num_blocks * heads_kv * head_size * block_size // 2, dtype=torch.int32, device=k.device),
            torch.zeros(num_blocks * heads_kv * block_size * head_size, dtype=torch.float16, device=k.device),
        )
        _mirrors[key] = mirrors
    vt, kt = mirrors
    group = heads_q // heads_kv
    seqs = seqused_k.shape[0]
    st = k.stride()
    args = _Args(
        q.data_ptr(), q.stride(0), q.stride(1), k.data_ptr(), v.data_ptr(), st[0], st[1], st[2],
        block_table.data_ptr(), block_table.stride(0), seqused_k.data_ptr(), cu_seqlens_q.data_ptr(),
        out.data_ptr(), out.stride(0), out.stride(1), vt.data_ptr(), kt.data_ptr(),
        seqs, heads_q, heads_kv, group, block_size, -(-int(max_seqlen_k) // block_size),
        float(softmax_scale) * 1.4426950408889634,  # log2(e): the kernel uses exp2
    )
    num_q_blocks = num_tokens // (ROWS // group) + seqs
    error = _lib().agx_attn16_prefill(ctypes.byref(args), num_q_blocks, _P(torch.cuda.current_stream().cuda_stream))
    if error:
        raise RuntimeError(f"agx_gfx906: HIP error {error} in the FP16 attention")
