# SPDX-License-Identifier: Apache-2.0
"""agx-ai: bidirectional (encoder-only) attention with GEMMs for gfx906, for embedding models such as EmbeddingGemma 2.

vLLM's Triton backend computes encoder attention with the prefill kernel of triton_prefill_attention.py, which reached
1.2 TFLOPS on the Radeon VII with EmbeddingGemma 2's heads of 256 (2.4 TFLOPS with the best tiles): 65 % of the GPU
time of a batch of embeddings. PyTorch's SDPA (its math backend on gfx906: rocBLAS GEMMs and a softmax) took a quarter
of the time. It materializes the scores, so the texts go in groups of similar lengths (padded, with a mask), with at
most MAX_SCORES scores per call: long texts in chunks of query rows, which with a sliding window see only the keys
within it.

Called by TritonAttentionImpl._forward_encoder_attention (kernels.patch). VLLM_GFX906_ENCODER_SDPA=0 turns it off.
"""

import functools
import itertools
import os

import torch
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel

ENABLED: bool = os.environ.get("VLLM_GFX906_ENCODER_SDPA", "1") != "0"
# Scores (query heads x query rows x keys) per SDPA call. The math backend computes in FP32 and keeps the scores and
# their softmax: with 1 << 25, EmbeddingGemma 2 peaked at 4085 MiB on mixed texts instead of 2707 with Triton's kernel;
# with 1 << 23 (32 MiB of FP32 scores) at 2888 MiB, 1 % slower.
MAX_SCORES = 1 << 23
# Texts are grouped while the group's padded tokens stay within this factor of its tokens.
MAX_PADDING = 1.25


def supported(query: torch.Tensor, sinks: torch.Tensor | None) -> bool:
    """Whether forward() computes this call (else vLLM's Triton kernel)."""
    return (
        ENABLED
        and sinks is None
        and query.dtype in (torch.float16, torch.bfloat16)
        and not torch.cuda.is_current_stream_capturing()
    )


def groups(lens: list[int], num_heads: int) -> list[list[int]]:
    """Indices of the texts in groups for one SDPA call each: similar lengths, at most MAX_SCORES scores.

    A text whose scores alone exceed MAX_SCORES forms its own group (forward() splits its query rows).
    """
    order = sorted(range(len(lens)), key=lambda i: -lens[i])
    out: list[list[int]] = []
    for i in order:
        if lens[i] == 0:
            continue
        if out:
            g = out[-1]
            longest = lens[g[0]]
            n = len(g) + 1
            if (n * longest <= MAX_PADDING * (sum(lens[j] for j in g) + lens[i])
                    and n * num_heads * longest * longest <= MAX_SCORES):
                g.append(i)
                continue
        out.append([i])
    return out


def band(rows: torch.Tensor, keys: torch.Tensor, window: tuple[int, int]) -> torch.Tensor:
    """The sliding-window mask of vLLM's encoder attention: q - k <= window[0] and k - q <= window[1].

    As in Triton's kernel, a side is limited only if its window is positive.
    """
    d = rows[:, None] - keys[None, :]
    mask = torch.ones_like(d, dtype=torch.bool)
    if window[0] > 0:
        mask &= d <= window[0]
    if window[1] > 0:
        mask &= -d <= window[1]
    return mask


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, scale: float) -> torch.Tensor:
    """SDPA of [B, L, H, D] tensors (keys [B, S, Hk, D]); returns [B, L, H, D]."""
    o = functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=scale,
        enable_gqa=q.shape[2] != k.shape[2],
    )
    return o.transpose(1, 2)


def _single(q, k, v, out, start: int, length: int, window: tuple[int, int], scale: float) -> None:
    """One text, in chunks of query rows if its scores exceed MAX_SCORES."""
    num_heads = q.shape[1]
    windowed = any(w > 0 and length - 1 > w for w in window)
    # Each chunk of rows sees at most all keys.
    rows = max(1, MAX_SCORES // (num_heads * length))
    for r0 in range(0, length, rows):
        r1 = min(length, r0 + rows)
        k0, k1 = 0, length
        if windowed:
            if window[0] > 0:
                k0 = max(0, r0 - window[0])
            if window[1] > 0:
                k1 = min(length, r1 + window[1])
        mask = None
        if windowed:
            dev = q.device
            mask = band(torch.arange(r0, r1, device=dev), torch.arange(k0, k1, device=dev), window)
        o = _attend(q[None, start + r0:start + r1], k[None, start + k0:start + k1], v[None, start + k0:start + k1],
                    mask, scale)
        out[start + r0:start + r1] = o[0]


@functools.lru_cache(maxsize=16)
def _plan(starts: tuple[int, ...], num_heads: int, window: tuple[int, int], device: torch.device) -> list[tuple]:
    """The SDPA calls for these texts, on the device; cached, as all layers of a step have the same texts.

    Each entry: ("single", start, length), or ("group", token indices [n, longest], key mask or None, output rows of
    the real tokens, their positions in the padded output).
    """
    lens = [b - a for a, b in itertools.pairwise(starts)]
    out: list[tuple] = []
    for g in groups(lens, num_heads):
        longest = lens[g[0]]
        if len(g) == 1:
            out.append(("single", starts[g[0]], longest))
            continue
        # Padded to the longest: the token indices (the padding repeats the last token) and a key mask.
        pos = torch.arange(longest)
        idx = torch.stack([starts[i] + pos.clamp(max=lens[i] - 1) for i in g])
        valid = torch.stack([pos < lens[i] for i in g])
        mask = None if all(lens[i] == longest for i in g) else valid.to(device)[:, None, None, :]
        if any(w > 0 and longest - 1 > w for w in window):
            pos_d = pos.to(device)
            in_window = band(pos_d, pos_d, window)[None, None]
            mask = in_window if mask is None else mask & in_window
        flat = valid.flatten()
        out.append(("group", idx.to(device), mask, idx.flatten()[flat].to(device), flat.nonzero().flatten().to(device)))
    return out


def forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, query_start_loc_cpu: torch.Tensor,
    window: tuple[int, int], scale: float,
) -> None:
    """Bidirectional attention of the texts of query_start_loc_cpu into out ([tokens, heads, head size])."""
    plan = _plan(tuple(query_start_loc_cpu.tolist()), q.shape[1], tuple(window), q.device)
    with sdpa_kernel([SDPBackend.MATH]):
        for call in plan:
            if call[0] == "single":
                _single(q, k, v, out, call[1], call[2], window, scale)
                continue
            _, idx, mask, rows, sel = call
            o = _attend(q[idx], k[idx], v[idx], mask, scale)
            # Only the real tokens: the padded query rows are discarded.
            out.index_copy_(0, rows, o.reshape(-1, *o.shape[2:]).index_select(0, sel))
