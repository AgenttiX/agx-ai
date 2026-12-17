"""The sparse-attention indexer of Mistral 5 Nano for GPUs without FP8 (Ampere): the reference in PyTorch.

Each layer with attention selects the 2048 most relevant earlier tokens for each token ("DSA"). The score of a position:

    sum_h weight[h] * relu(q[h] . k[position])        over 4 heads of 128 values

The fork computes it with DeepGEMM's FP8 kernels (Hopper, Blackwell). Here the cache has the same layout with int8
values instead of FP8 ones (``agx_ampere.py``): pages of 64 tokens, ``[64 x 128 int8 | 64 FP32 scales]``.
"""

from typing import Any

import torch
from vllm.forward_context import get_forward_context

PAGE: int = 64
DIM: int = 128
#: The most scores at once (FP32)
MAX_SCORES: int = 16 * 1024 * 1024


def keys(cache: torch.Tensor, blocks: torch.Tensor) -> torch.Tensor:
    """The BF16 keys ``[tokens, 128]`` of some pages of the cache ``[pages, 64, 132]``."""
    raw = cache.view(torch.uint8).reshape(cache.shape[0], PAGE * (DIM + 4))[blocks.long()]
    values = raw[:, :PAGE * DIM].contiguous().view(torch.int8).view(-1, DIM)
    scales = raw[:, PAGE * DIM:].contiguous().view(torch.float32).view(-1, 1)
    return (values.float() * scales).to(torch.bfloat16)


def select(q: torch.Tensor, weights: torch.Tensor, k: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> None:
    """The positions with the highest scores of each query, sorted by score, and -1 for none.

    Args:
        q: ``[queries, heads, 128]``
        weights: ``[queries, heads]``
        k: ``[positions, 128]``
        lens: ``[queries]``, the positions that each query sees (those from 0)
        out: int32 ``[queries, top-k]``
    """
    heads, positions = q.shape[1], k.shape[0]
    topk = min(out.shape[1], positions)
    rows = max(1, MAX_SCORES // (positions * heads))
    column = torch.arange(positions, device=q.device)
    for start in range(0, q.shape[0], rows):
        part = slice(start, start + rows)
        scores = torch.relu(q[part].reshape(-1, DIM) @ k.T).view(-1, heads, positions).float()
        scores = (scores * weights[part].float().unsqueeze(-1)).sum(dim=1)
        scores = scores.masked_fill(column >= lens[part].unsqueeze(1), -torch.inf)
        values, indices = scores.topk(topk, dim=-1)
        out[part, :topk] = indices.int().masked_fill(values == -torch.inf, -1)


def indexer(q: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor, prefix: str, out: torch.Tensor) -> None:
    """Fill the rows of the top-k buffer for the tokens of this step."""
    out[:q.shape[0]] = -1
    metadata: Any = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):  # a dummy run
        return
    meta = metadata[prefix]
    if meta.prefill is not None:
        for chunk in meta.prefill.chunks:
            rows = slice(chunk.token_start, chunk.token_end)
            # Requests are scored one by one: token_to_seq and the cumulative lengths say where each one's keys are.
            ends = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
            seq = chunk.token_to_seq[:chunk.token_end - chunk.token_start]
            total = chunk.cu_seq_lens.tolist()
            for r in range(chunk.num_reqs):
                mine = (seq == r).nonzero().flatten()
                if not len(mine):
                    continue
                pages = (total[r + 1] - total[r] + PAGE - 1) // PAGE
                picked = torch.full((len(mine), out.shape[1]), -1, dtype=torch.int32, device=q.device)
                k = keys(cache, chunk.block_table[r, :pages])
                select(q[rows][mine], weights[rows][mine], k, ends[mine], picked)
                out[rows.start + mine] = picked
    if meta.num_decodes > 0 and meta.decode is not None:
        decode = meta.decode
        requests = decode.decode_lens.shape[0]
        n = meta.num_decode_tokens // requests
        if n * requests != meta.num_decode_tokens:
            raise NotImplementedError("Decode steps with different numbers of tokens per request")
        lens = decode.seq_lens.view(requests, -1)
        for r in range(requests):
            row = slice(r * n, (r + 1) * n)
            select(q[row], weights[row], keys(cache, decode.block_table[r]), lens[r].expand(n), out[row])
