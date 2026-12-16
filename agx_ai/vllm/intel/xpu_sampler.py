# SPDX-License-Identifier: Apache-2.0
"""agx-ai: top-k and top-p of requests with a seed on Intel GPUs, without sorting the vocabulary.

vLLM's fused XPU sampler does not take requests with a seed. For those, apply_top_k_top_p_pytorch() sorts all logits (3
rows of 248320 per step of Qwen4 with MTP 2) and scatters all of them back, to keep e.g. the 20 largest. Here, topk()
finds them and only they are written back. The decoding crashes of vllm-l14 (a device assertion on the indices) are
most likely in that scatter of the sort's indices (vllm-l14/README.md).
"""

import os

import torch

# The largest top-k for which topk() replaces the sort (0: never).
MAX_K: int = int(os.environ.get("VLLM_XPU_SAMPLER_TOPK_MAX", "128"))


def apply_top_k_top_p(logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor | None, max_k: int) -> torch.Tensor:
    """The logits [N, V] outside the top-k k [N] and the top-p p [N] of each row set to -inf, in place.

    max_k: the largest k, at most MAX_K. As vLLM's function, except that of logits equal to the k-th largest one, only
    k are kept in all (vLLM keeps them all).
    """
    values, indices = logits.topk(max_k, dim=-1)  # in descending order
    ranks = torch.arange(max_k, device=logits.device)
    values = values.masked_fill(ranks >= k.unsqueeze(1), -float("inf"))
    if p is not None:
        # As vLLM: the smallest ones, whose probabilities sum up to at most 1 - p, are dropped, but never the largest.
        ascending = values.flip(-1).softmax(dim=-1).cumsum(dim=-1).flip(-1)
        drop = ascending <= 1 - p.unsqueeze(1)
        drop[:, 0] = False
        values = values.masked_fill(drop, -float("inf"))
    return logits.fill_(-float("inf")).scatter_(-1, indices, values)
