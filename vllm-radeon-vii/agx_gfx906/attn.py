# SPDX-License-Identifier: Apache-2.0
"""agx-ai: paged attention over the int8 per-token-head KV cache for gfx906 (attn.hip, compiled in the image).

Called by unified_attention() of vLLM's Triton backend (kernels.patch) for the cases it supports: one sequence, FP16
queries, head size 256 or 512, causal attention with an optional sliding window. VLLM_GFX906_ATTN_I8=0 turns it off.
"""

import ctypes
import functools
import os
from pathlib import Path

import torch

ENABLED: bool = os.environ.get("VLLM_GFX906_ATTN_I8", "1") != "0"
DECODE_MAX_QUERY_LEN = 8
# Key segments per query tile in decoding: for full attention, the waves of a layer with 2 KV heads fill the 240 SIMDs
# once per token; a sliding window of 1024 keys has 64 tiles of 16 keys. Multiples of 8 (red_kernel).
SEGMENTS_FULL = 120
SEGMENTS_WINDOW = 32
KEYS_PER_TILE = 128  # TK of attn.hip
_P, _L, _I = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int


class _Args(ctypes.Structure):
    """Args and DArgs of attn.hip, which have the same layout."""

    _fields_ = [
        ("q", _P), ("q_t", _L), ("q_h", _L), ("kc", _P), ("vc", _P), ("st_b", _L), ("st_s", _L), ("st_h", _L),
        ("ksc", _P), ("vsc", _P), ("ss_b", _L), ("ss_s", _L), ("ss_h", _L),
        ("bt", _P), ("seq", _P), ("cuq", _P), ("out", _P), ("o_t", _L), ("o_h", _L), ("buf0", _P), ("buf1", _P),
        ("T", _I), ("Hq", _I), ("Hk", _I), ("G", _I), ("bs", _I), ("window", _I), ("n", _I),
        ("scale_log2", ctypes.c_float),
    ]


@functools.cache
def _lib() -> ctypes.CDLL:
    """The compiled kernels. Not named attn.so, which Python would import instead of this module."""
    return ctypes.CDLL(str(Path(__file__).resolve().parent / "libagx_attn.so"))


def supports_heads(num_heads_q: int, num_heads_kv: int, head_size: int) -> bool:
    """Whether the kernels support these heads (Gemma 4: 16 query heads for 8 KV heads of 256 or 2 of 512)."""
    return ENABLED and head_size in (256, 512) and num_heads_q // num_heads_kv in (1, 2, 4, 8)


def supported(
    q: torch.Tensor, k: torch.Tensor, seqused_k: torch.Tensor, int8_per_token_head: bool, causal: bool | torch.Tensor,
    window_size: tuple[int, int] | None, softcap: float, **unsupported: object
) -> bool:
    """Whether the kernels support these arguments of unified_attention() (any unsupported feature set: no)."""
    if not (int8_per_token_head and causal is True and not softcap):
        return False
    if any(v is not None and v is not False for v in unsupported.values()):
        return False
    if q.dtype != torch.float16 or seqused_k.shape[0] != 1:
        return False
    if not supports_heads(q.shape[1], k.shape[2], q.shape[2]):
        return False
    if window_size is not None and window_size[1] not in (0, -1):
        return False
    block_size = k.shape[1]
    return block_size % 8 == 0 and block_size & (block_size - 1) == 0


def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int, seqused_k: torch.Tensor, max_seqlen_k: int, block_table: torch.Tensor, softmax_scale: float,
    window_size: tuple[int, int] | None, k_scale: torch.Tensor, v_scale: torch.Tensor
) -> None:
    """Compute the attention of the queries q [T, Hq, D] over the paged cache into out.

    The kernels read the lengths from the device (seqused_k, cu_seqlens_q), so that CUDA graphs can replay them and the
    tokens of a graph's padding are skipped; the host's values only size the launch and the buffers.
    """
    num_tokens, heads_q, head_size = q.shape
    heads_kv = k.shape[2]
    window = window_size[0] if window_size is not None else -1
    decode = max_seqlen_q <= DECODE_MAX_QUERY_LEN
    if decode:
        n = SEGMENTS_FULL if window < 0 else SEGMENTS_WINDOW
        buf0 = torch.empty(num_tokens * heads_q * n * head_size, dtype=torch.float16, device=q.device)
        buf1 = torch.empty(num_tokens * heads_q * n, dtype=torch.float32, device=q.device)
    else:
        n = -(-int(max_seqlen_k) // KEYS_PER_TILE)
        if window >= 0:
            n = min(n, (window + num_tokens) // KEYS_PER_TILE + 2)
        buf0 = torch.empty(heads_kv * n * head_size * 32, dtype=torch.int32, device=q.device)
        buf1 = torch.empty(heads_kv * n * 4 * KEYS_PER_TILE, dtype=torch.float32, device=q.device)
    ks, ss = k.stride(), k_scale.stride()
    if v.stride() != ks or v_scale.stride() != ss or q.stride(2) != 1 or out.stride(2) != 1:
        raise ValueError("agx_gfx906: unexpected layout of the KV cache or the queries")
    args = _Args(
        q.data_ptr(), q.stride(0), q.stride(1), k.data_ptr(), v.data_ptr(), ks[0], ks[1], ks[2],
        k_scale.data_ptr(), v_scale.data_ptr(), ss[0], ss[1], ss[2],
        block_table.data_ptr(), seqused_k.data_ptr(), cu_seqlens_q.data_ptr(),
        out.data_ptr(), out.stride(0), out.stride(1), buf0.data_ptr(), buf1.data_ptr(),
        num_tokens, heads_q, heads_kv, heads_q // heads_kv, k.shape[1], window, n,
        float(softmax_scale) * 1.4426950408889634,  # log2(e): the kernels use exp2
    )
    launch = _lib().agx_attn_decode if decode else _lib().agx_attn_prefill
    error = launch(ctypes.byref(args), head_size, _P(torch.cuda.current_stream().cuda_stream))
    if error:
        raise RuntimeError(f"agx_gfx906: HIP error {error} in the attention")
