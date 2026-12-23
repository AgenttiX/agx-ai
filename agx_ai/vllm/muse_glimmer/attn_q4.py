"""The attention over the 4-bit KV cache of Muse Glimmer's global layers.

The kernels are in ``vllm-rtx3090-muse-glimmer/kernels/attn_q4.cu``.
"""

from __future__ import annotations

import ctypes
from functools import cache
import os
from pathlib import Path

import torch

HEADS: int = 32
KV_HEADS: int = 2
DIM: int = 128
#: The bytes of the cache per token and KV head: K and V with 4 bits, and a scale and an offset in fp16 per 32 values
CELL: int = 160
#: The tokens per page of the cache
PAGE_TOKENS: int = 256
#: The warps that a step of few tokens is split into: 8 per streaming multiprocessor of the RTX 3090
WARPS: int = 656


@cache
def library() -> ctypes.CDLL:
    """The compiled kernels."""
    path = Path(os.environ.get("MUSE_KERNELS", "/opt/muse-glimmer/libmuse.so"))
    lib = ctypes.CDLL(str(path))
    pointer, integer, long = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.muse_attn_block_tokens.argtypes = [integer]
    lib.muse_attn.argtypes = [
        pointer, pointer, long, pointer, integer, pointer, pointer, ctypes.c_float, integer, pointer, pointer,
        pointer, integer, integer, integer, pointer,
    ]
    lib.muse_store.argtypes = [pointer, pointer, pointer, long, pointer, integer, pointer]
    return lib


def _stream(device: torch.device) -> int:
    return torch.cuda.current_stream(device).cuda_stream


def segments(sequences: int, max_query: int, block_tokens: int, warps: int = WARPS) -> int:
    """Into how many parts the keys are split, so that a step has up to ``warps`` warps."""
    base = sequences * KV_HEADS * -(-max_query // block_tokens) * block_tokens
    return max(1, warps // base)


def attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    page_stride: int,
    block_table: torch.Tensor,
    query_start: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    sequences: int,
    max_query: int,
    out: torch.Tensor,
) -> None:
    """Write the attention output of q [tokens, 32, 128] into out. ``max_query`` is the most tokens of a sequence."""
    lib = library()
    tokens = q.shape[0]
    parts = segments(sequences, max_query, lib.muse_attn_block_tokens(max_query))
    part = part_sum = None
    if parts > 1:
        part = torch.empty((parts, tokens, HEADS, DIM), dtype=torch.float32, device=q.device)
        part_sum = torch.empty((parts, tokens, HEADS), dtype=torch.float32, device=q.device)
    error = lib.muse_attn(
        q.data_ptr(), kv.data_ptr(), page_stride, block_table.data_ptr(), block_table.stride(0),
        query_start.data_ptr(), seq_lens.data_ptr(), scale, parts,
        None if part is None else part.data_ptr(), None if part_sum is None else part_sum.data_ptr(),
        out.data_ptr(), tokens, sequences, max_query, _stream(q.device),
    )
    if error:
        raise RuntimeError(f"the attention kernel failed with the CUDA error {error}")


def store(
    k: torch.Tensor, v: torch.Tensor, kv: torch.Tensor, page_stride: int, slots: torch.Tensor
) -> None:
    """Quantize K and V [tokens, 2, 128] in bf16 into the slots (int64, negative: none) of the cache."""
    error = library().muse_store(
        k.data_ptr(), v.data_ptr(), kv.data_ptr(), page_stride, slots.data_ptr(), k.shape[0],
        _stream(k.device))
    if error:
        raise RuntimeError(f"the KV cache kernel failed with the CUDA error {error}")
