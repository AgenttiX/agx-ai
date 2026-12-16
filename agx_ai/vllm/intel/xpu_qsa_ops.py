# SPDX-License-Identifier: Apache-2.0
"""agx-ai: Qwen4's QSA cache stores, group compression and multimodal RoPE in OpenCL C (qsa_ops.cl).

Decoding on Meteor Lake's iGPU is limited by the host's time per kernel, and a Triton launch costs several times an
OpenCL C one (xpu_hc.py). Each QSA layer of Qwen4-35B-A3B stored its cache rows with 2-3 launches of
_store_qsa_rows_kernel, pooled its key groups with _compress_qsa_groups_kernel, and rotated its queries and
compressed keys with triton_mrope (after a gather of cos and sin and two copies), and each full-attention layer
rotated q and k with triton_mrope too: ~66 Triton launches per step with MTP 2. These functions do the same with the
same roundings (vllm-intel-qwen4.patch calls them first) and return False or None where off or unsupported, so that
the Triton kernels run. Off by default (VLLM_XPU_QSA_OPS=1 turns them on): with them and the fused conv1d of MTP steps
(xpu_gdn.py), the engine died 1 of 6 times on a gather's device assertion ("index out of bounds") while decoding,
as with hc.cl's hc_combine_norm (xpu_hc.py). It also died once without these kernels, so they are probably not the
cause, which is not known; the gain was 0-2 % (vllm-l14/README.md).
"""

import os

import torch

from . import ocl

ENABLED = os.environ.get("VLLM_XPU_QSA_OPS", "0") == "1"
_INT = {torch.int32: "int", torch.int64: "long"}
_ELEM = {2: "ushort", 4: "uint", 8: "ulong"}


def _io_ok(x: torch.Tensor) -> bool:
    return ENABLED and x.device.type == "xpu" and x.dtype in (torch.float16, torch.bfloat16)


def store_rows(cache: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> bool:
    """qsa_store_cache_rows(): cache [pages, page_size, 1, width][slot] = rows [n, (1,) width] (slot < 0: skipped)."""
    if rows.ndim == 3:
        rows = rows[:, 0]
    if not (ENABLED and cache.device.type == "xpu" and cache.ndim == 4 and cache.shape[2] == 1
            and cache.dtype == rows.dtype and cache.element_size() in _ELEM and slots.dtype in _INT
            and rows.ndim == 2 and rows.shape == (slots.numel(), cache.shape[3])
            and cache.stride(3) == 1 and slots.is_contiguous()):
        return False
    n = rows.shape[0]
    if n:
        k = ocl.kernel("qsa_ops.cl", "qsa_store_rows",
                       f"-DELEM_T={_ELEM[cache.element_size()]} -DSLOT_T={_INT[slots.dtype]}")
        ocl.launch(k, [n * 16], [16], [cache, cache.stride(0), cache.stride(1), slots, rows, rows.stride(0),
                                       rows.stride(1), n, cache.shape[0], cache.shape[1], cache.shape[3]])
    return True


def compress_groups(raw_keys: torch.Tensor, raw_positions: torch.Tensor, ring: torch.Tensor,
                    ring_table: torch.Tensor, token_to_req: torch.Tensor, query_start_loc: torch.Tensor,
                    logical_positions: torch.Tensor, compressed_slots: torch.Tensor, compress_ratio: int,
                    rope_cache: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor] | None:
    """qsa_compress_groups_with_ratio(): (pooled [rows, 1, head_dim], first positions [rows, 3] int64), or None."""
    rows = token_to_req.numel()
    hd = raw_keys.shape[-1]
    if not (_io_ok(raw_keys) and raw_keys.ndim == 3 and raw_keys.shape[1] == 1 and raw_keys.stride(2) == 1
            and raw_positions.dtype == torch.int64 and raw_positions.ndim == 3
            and ring.ndim == 4 and ring.dtype == raw_keys.dtype and ring.stride(3) == 1 and ring.shape[3] == hd
            and ring.shape[1] >= compress_ratio > 0
            and all(t.dtype in _INT and t.is_contiguous() for t in
                    (token_to_req, query_start_loc, logical_positions, compressed_slots))
            and ring_table.dtype in _INT and ring_table.ndim == 2
            and (rope_cache is None or (rope_cache.dtype == torch.int64 and rope_cache.stride(3) == 1))):
        return None
    pooled = torch.empty((rows, 1, hd), dtype=raw_keys.dtype, device=raw_keys.device)
    first = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first
    rope = ring if rope_cache is None else rope_cache
    opts = (f"{ocl.dtype_opt(raw_keys)} -DRATIO={compress_ratio} -DRING={ring.shape[1]} -DHEAD_DIM={hd}"
            f" -DTABLE_T={_INT[ring_table.dtype]} -DTREQ_T={_INT[token_to_req.dtype]}"
            f" -DQSL_T={_INT[query_start_loc.dtype]} -DLPOS_T={_INT[logical_positions.dtype]}"
            f" -DSLOT_T={_INT[compressed_slots.dtype]} -cl-fp32-correctly-rounded-divide-sqrt"
            + (" -DROPE_POS" if rope_cache is not None else ""))
    k = ocl.kernel("qsa_ops.cl", "qsa_compress", opts)
    wg = min(256, 1 << (hd - 1).bit_length())
    ocl.launch(k, [rows * wg], [wg], [
        raw_keys, raw_keys.stride(0), raw_positions, raw_positions.stride(0), raw_positions.stride(2), ring,
        ring.stride(0), ring.stride(1), rope, rope.stride(0), rope.stride(1), ring_table, ring_table.stride(0),
        token_to_req, query_start_loc, logical_positions, compressed_slots, pooled, first, rows, ring.shape[0],
        query_start_loc.shape[0] - 1])
    return pooled, first


def mrope(q: torch.Tensor, k: torch.Tensor | None, positions: torch.Tensor, cos_sin_cache: torch.Tensor,
          mrope_section: list[int], head_size: int, rotary_dim: int, interleaved: bool, neox: bool) -> bool:
    """triton_mrope() in place, with cos and sin read from cos_sin_cache [max_pos, rotary_dim] at positions [3, T].

    q: [T, heads * head_size], k: [T, kv_heads * head_size] or None.
    """
    t = positions.shape[-1]
    if not (_io_ok(q) and cos_sin_cache.dtype == q.dtype and cos_sin_cache.is_contiguous()
            and cos_sin_cache.shape[-1] == rotary_dim and rotary_dim % 2 == 0 and rotary_dim <= head_size
            and positions.ndim == 2 and positions.shape[0] == 3 and positions.dtype == torch.int64
            and len(mrope_section) == 3
            and q.ndim == 2 and q.stride(1) == 1 and q.shape[0] == t and q.shape[1] % head_size == 0
            and (k is None or (k.dtype == q.dtype and k.ndim == 2 and k.stride(1) == 1 and k.shape[0] == t
                               and k.shape[1] % head_size == 0))):
        return False
    if t:
        nq = q.shape[1] // head_size
        nk = 0 if k is None else k.shape[1] // head_size
        s0, s1, s2 = mrope_section
        opts = (f"{ocl.dtype_opt(q)} -DRD={rotary_dim} -DHD={head_size} -DSEC_T={s0} -DSEC_H={s1} -DSEC_W={s2}"
                + (" -DINTERLEAVED" if interleaved else "") + (" -DNEOX" if neox else ""))
        kid = ocl.kernel("qsa_ops.cl", "mrope", opts)
        wg = min(256, 1 << ((nq + nk) * rotary_dim // 2 - 1).bit_length())
        ocl.launch(kid, [t * wg], [wg], [q, q.stride(0), nq, k, 0 if k is None else k.stride(0), nk, positions,
                                        positions.stride(0), positions.stride(1), cos_sin_cache])
    return True
