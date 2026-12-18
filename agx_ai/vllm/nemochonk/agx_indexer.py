"""The sparse-attention indexer of Mistral 5 Nano for GPUs without FP8 (Ampere).

Each layer with attention selects the 2048 most relevant earlier tokens for each token ("DSA"). The score of a position:

    sum_h weight[h] * relu(q[h] . k[position])        over 4 heads of 128 values

The fork computes it with DeepGEMM's FP8 kernels (Hopper, Blackwell). Here the cache has the same layout, with int8
values instead of FP8 ones (``agx_ampere.py``): pages of 64 tokens, ``[64 x 128 int8 | 64 FP32 scales]``. Decode steps
are scored by a kernel that reads the pages in place, prompt chunks with BF16 matrix products over a copy of the keys,
and the exact top-k of both is selected by the kernels of ``experts/indexer.cu``.
"""

import ctypes
from typing import Any

import torch
from vllm.forward_context import get_forward_context
from vllm.models.mistral.mistral_large5.nvidia.agx_ampere import (  # pyrefly: ignore[missing-import]
    check,
    library,
    pointer,
    stream,
)

PAGE: int = 64
DIM: int = 128
#: The most scores of a prompt chunk at once (FP32)
MAX_SCORES: int = 32 * 1024 * 1024


def keys(cache: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """The BF16 keys ``[tokens, 128]`` of some pages of the cache ``[pages, 64, 132]``."""
    raw = cache.view(torch.uint8).reshape(cache.shape[0], PAGE * (DIM + 4))[pages.long()]
    values = raw[:, :PAGE * DIM].contiguous().view(torch.int8).view(-1, DIM)
    scales = raw[:, PAGE * DIM:].contiguous().view(torch.float32).view(-1, 1)
    # In BF16 (int8 values are exact in it): 0.5 GiB for 1M tokens instead of 1.5 with an FP32 copy on the way
    return values.to(torch.bfloat16) * scales.to(torch.bfloat16)


def topk(scores: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> None:
    """The positions of the largest of the first lens scores of each row, in order, and -1 after the last one."""
    lib = library()
    rows, width = scores.shape
    work = torch.empty(lib.nemo_topk_bytes(rows, width), dtype=torch.uint8, device=scores.device)
    check(lib.nemo_topk(pointer(scores), rows, width, pointer(lens), out.shape[1], pointer(out),
                        ctypes.c_size_t(out.stride(0)), pointer(work), stream()))


def score_chunk(q: torch.Tensor, weights: torch.Tensor, k: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> None:
    """Select the positions of a request's tokens in a prompt chunk.

    Args:
        q: ``[queries, heads, 128]``
        weights: ``[queries, heads]``
        k: ``[positions, 128]``
        lens: int32 ``[queries]``, the positions that each query sees (those from 0)
        out: int32 ``[queries, top-k]``
    """
    positions = k.shape[0]
    rows = max(1, MAX_SCORES // positions)
    kt = k.T
    for start in range(0, q.shape[0], rows):
        part = slice(start, start + rows)
        scores = torch.zeros((q[part].shape[0], positions), dtype=torch.float32, device=q.device)
        if positions > out.shape[1]:  # else all positions are selected
            for h in range(q.shape[1]):
                scores.addcmul_(torch.relu_(q[part, h] @ kt).float(), weights[part, h].float().unsqueeze(1))
        topk(scores, lens[part], out[part])


def step(q: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor, decode: Any, out: torch.Tensor) -> None:
    """Select the positions of the tokens of a decode step (in CUDA graphs)."""
    pages = decode.block_table
    requests = decode.decode_lens.shape[0]
    n = q.shape[0] // requests
    if n * requests != q.shape[0]:
        raise NotImplementedError("Decode steps with different numbers of tokens per request")
    lens = decode.seq_lens.reshape(requests, -1).expand(requests, n).contiguous()
    width = pages.shape[1] * PAGE
    scores = torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device)
    check(library().nemo_score(
        pointer(q), pointer(weights), pointer(cache), ctypes.c_size_t(cache.stride(0) * cache.element_size()),
        pointer(pages), ctypes.c_size_t(pages.stride(0)), pointer(lens), requests, n, pointer(scores), width, stream()))
    topk(scores, lens, out)


def indexer(q: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor, prefix: str, out: torch.Tensor) -> None:
    """Fill the rows of the top-k buffer for the tokens of this step."""
    out[:q.shape[0]] = -1
    metadata: Any = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):  # a dummy run
        return
    meta: Any = metadata[prefix]
    q, weights = q.contiguous(), weights.contiguous()
    if meta.prefill is not None:
        for chunk in meta.prefill.chunks:
            rows = slice(chunk.token_start, chunk.token_end)
            # Requests are scored one by one: token_to_seq and the cumulative lengths say where each one's keys are.
            ends = (chunk.cu_seqlen_ke - chunk.cu_seqlen_ks).int()
            seq = chunk.token_to_seq[:chunk.token_end - chunk.token_start]
            total = chunk.cu_seq_lens.tolist()
            for r in range(chunk.num_reqs):
                mine = (seq == r).nonzero().flatten()
                if not len(mine):
                    continue
                pages = (total[r + 1] - total[r] + PAGE - 1) // PAGE
                picked = torch.full((len(mine), out.shape[1]), -1, dtype=torch.int32, device=q.device)
                k = keys(cache, chunk.block_table[r, :pages])
                score_chunk(q[rows][mine], weights[rows][mine], k, ends[mine], picked)
                out[rows.start + mine] = picked
    if meta.num_decodes > 0 and meta.decode is not None:
        n = meta.num_decode_tokens
        step(q[:n], weights[:n], cache, meta.decode, out[:n])
