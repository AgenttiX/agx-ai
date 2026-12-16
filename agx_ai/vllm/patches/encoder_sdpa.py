# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the attention of embedding models with PyTorch's SDPA on Pascal (EmbeddingGemma 2, Qwen3-Embedding).

Bidirectional (encoder-only) attention: vLLM's Triton backend computes it with the prefill kernel of
triton_prefill_attention.py, which does not fit EmbeddingGemma 2's full-attention heads of 512 into Pascal's 48 KiB of
shared memory per block, even with its smallest tiles (Triton computes the dot products of sm_6x in FP32, so its tiles
take twice the bytes that vLLM's estimate assumes). PyTorch's SDPA with the math backend (cuBLAS GEMMs with FP32 sums
and a softmax) runs at 0.5-0.8 TFLOPS on the MX150, its memory-efficient backend in FP16 at 0.03 (Pascal's FP16
arithmetic is 1/64 of FP32). The math backend materializes the scores, so the texts go in groups of similar lengths
(padded, with a mask), with at most MAX_SCORES scores per call: long texts in chunks of query rows, which with a sliding
window see only the keys within it (EmbeddingGemma 2's sliding-window layers: 512 tokens).

The same approach as ../../../vllm-radeon-vii/agx_gfx906/encoder_attn.py (gfx906, vLLM v0.33.0), here with the
query, keys and values in FP32 (VLLM_ENCODER_SDPA_FP32, default 1): the math backend was faster in FP32 than in FP16 on
the MX150, and exact.

Called by TritonAttentionImpl._forward_encoder_attention on GPUs below sm_70 (../../../vllm-t480/embedding.patch).
VLLM_ENCODER_SDPA=0 turns it off.

With VLLM_PREFILL_SDPA=1 (default off), TritonAttentionImpl.forward also computes the causal attention of decoder
layers with a 16-bit KV cache here (prefill()), for the causal embedding model Qwen3-Embedding-0.6B: Triton's unified
attention ran at ~0.1 TFLOPS on the MX150 (78 s for a text of 8000 tokens). Whole prompts go in groups as above, with
their keys and values from the step; a chunk that continues a prompt (or follows a prefix from the prefix cache) reads
the keys and values of the whole prompt from the paged KV cache, to which vLLM has already written those of this step.
Meant for servers without decoding (embedding models): a decoding token would get an SDPA call of its own. On the
MX150 with prefill chunks of 1024 tokens: texts of 8000 tokens in 52 instead of 78 s, of 500 tokens ~5 % faster, of 100
tokens ~8 % slower (64 texts per request, ../../../vllm-t480-embedding/README.md).

With grouped queries (EmbeddingGemma 2: 4 query heads per 2 KV heads, Qwen3-Embedding-0.6B: 16 per 8), the query heads
of a KV head go to SDPA as rows of that head, as its math backend would copy the keys and values for every query head.
"""

import functools
import itertools
import os
from typing import Any

import torch
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel

ENABLED: bool = os.environ.get("VLLM_ENCODER_SDPA", "1") != "0"
PREFILL: bool = os.environ.get("VLLM_PREFILL_SDPA", "0") == "1"
FP32: bool = os.environ.get("VLLM_ENCODER_SDPA_FP32", "1") != "0"
# Scores (query heads x query rows x keys) per SDPA call. The math backend keeps the FP32 scores and their softmax.
MAX_SCORES: int = int(os.environ.get("VLLM_ENCODER_SDPA_MAX_SCORES", str(1 << 23)))
# The same for the causal prefill: Qwen3-Embedding-0.6B's KV cache of 8192 tokens leaves ~150 MiB on the MX150, and
# 1 << 23 ran out of memory in a text of 8000 tokens.
PREFILL_MAX_SCORES: int = int(os.environ.get("VLLM_PREFILL_SDPA_MAX_SCORES", str(1 << 21)))
# Texts are grouped while the group's padded tokens stay within this factor of its tokens.
MAX_PADDING = 1.25


def supported(query: torch.Tensor, sinks: torch.Tensor | None) -> bool:
    """Whether forward() computes this call (else vLLM's Triton kernel)."""
    return (
        ENABLED
        and sinks is None
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not torch.cuda.is_current_stream_capturing()
    )


def groups(lens: list[int], num_heads: int, max_scores: int = MAX_SCORES) -> list[list[int]]:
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
                    and n * num_heads * longest * longest <= max_scores):
                g.append(i)
                continue
        out.append([i])
    return out


def band(rows: torch.Tensor, keys: torch.Tensor, window: tuple[int, int], causal: bool = False) -> torch.Tensor:
    """The sliding-window mask of vLLM's encoder attention: q - k <= window[0] and k - q <= window[1].

    As in Triton's kernel, a side is limited only if its window is positive. With causal, also k <= q.
    """
    d = rows[:, None] - keys[None, :]
    mask = d >= 0 if causal else torch.ones_like(d, dtype=torch.bool)
    if window[0] > 0:
        mask &= d <= window[0]
    if window[1] > 0:
        mask &= -d <= window[1]
    return mask


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, scale: float) -> torch.Tensor:
    """SDPA of [B, L, H, D] tensors (keys [B, S, Hk, D]); returns [B, L, H, D] in the dtype of q.

    The mask is [L, S] or broadcasts to [B, 1, L, S]. With grouped queries (H = G Hk), the G query heads of each KV
    head become G times as many rows of that head: the math backend's enable_gqa would copy the keys and values for
    every query head (Qwen3-Embedding-0.6B: 2 x 64 MiB in FP32 for 8000 tokens, out of memory on the MX150).
    """
    dtype = q.dtype
    if FP32:
        q, k, v = q.float(), k.float(), v.float()
    b, n, h, d = q.shape
    hk = k.shape[2]
    g = h // hk
    # [B, L, Hk, G, D] -> [B, Hk, L G, D]
    qh = q.view(b, n, hk, g, d).permute(0, 2, 1, 3, 4).reshape(b, hk, n * g, d)
    if mask is not None and g > 1 and mask.shape[-2] > 1:
        # A mask per query row (a key mask [B, 1, 1, S] broadcasts as it is)
        mask = mask.repeat_interleave(g, dim=-2)
    o = functional.scaled_dot_product_attention(qh, k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=scale)
    return o.view(b, hk, n, g, d).permute(0, 2, 1, 3, 4).reshape(b, n, h, d).to(dtype)


def paged(
    q: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, out: torch.Tensor, start: int, q_len: int,
    seq_len: int, blocks: torch.Tensor, window: tuple[int, int], scale: float, max_scores: int,
) -> None:
    """The causal attention of the last q_len tokens of a sequence of seq_len tokens, in chunks of query rows.

    The keys and values of the whole sequence are in the paged KV cache ([blocks, block size, KV heads, head size]) at
    blocks.
    """
    k = key_cache[blocks].flatten(0, 1)[:seq_len]
    v = value_cache[blocks].flatten(0, 1)[:seq_len]
    if FP32:
        # Once, not for every chunk of rows
        k, v = k.float(), v.float()
    ctx = seq_len - q_len
    rows = max(1, max_scores // (q.shape[1] * seq_len))
    dev = q.device
    for r0 in range(0, q_len, rows):
        r1 = min(q_len, r0 + rows)
        k0, k1 = 0, ctx + r1
        if window[0] > 0:
            k0 = max(0, ctx + r0 - window[0])
        mask = band(torch.arange(ctx + r0, ctx + r1, device=dev), torch.arange(k0, k1, device=dev), window, True)
        o = _attend(q[None, start + r0:start + r1], k[None, k0:k1], v[None, k0:k1], mask, scale)
        out[start + r0:start + r1] = o[0]


def _single(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, start: int, length: int,
    window: tuple[int, int], scale: float, causal: bool, max_scores: int,
) -> None:
    """One text, in chunks of query rows if its scores exceed max_scores."""
    num_heads = q.shape[1]
    windowed = any(w > 0 and length - 1 > w for w in window)
    masked = windowed or causal
    # Each chunk of rows sees at most all keys.
    rows = max(1, max_scores // (num_heads * length))
    for r0 in range(0, length, rows):
        r1 = min(length, r0 + rows)
        k0, k1 = 0, length
        if windowed:
            if window[0] > 0:
                k0 = max(0, r0 - window[0])
            if window[1] > 0:
                k1 = min(length, r1 + window[1])
        if causal:
            # The rows of this chunk see no keys after its last row.
            k1 = min(k1, r1)
        mask = None
        if masked:
            dev = q.device
            mask = band(torch.arange(r0, r1, device=dev), torch.arange(k0, k1, device=dev), window, causal)
        o = _attend(q[None, start + r0:start + r1], k[None, start + k0:start + k1], v[None, start + k0:start + k1],
                    mask, scale)
        out[start + r0:start + r1] = o[0]


@functools.lru_cache(maxsize=16)
def _plan(
    segments: tuple[tuple[int, int], ...], num_heads: int, window: tuple[int, int], device: torch.device,
    causal: bool, max_scores: int,
) -> list[tuple]:
    """The SDPA calls for these texts (their first token and length), on the device.

    Cached, as all layers of a step have the same texts.
    Each entry: ("single", start, length), or ("group", token indices [n, longest], key mask or None, output rows of
    the real tokens, their positions in the padded output).
    """
    starts = [a for a, _ in segments]
    lens = [n for _, n in segments]
    out: list[tuple] = []
    for g in groups(lens, num_heads, max_scores):
        longest = lens[g[0]]
        if len(g) == 1:
            out.append(("single", starts[g[0]], longest))
            continue
        # Padded to the longest: the token indices (the padding repeats the last token) and a key mask.
        pos = torch.arange(longest)
        idx = torch.stack([starts[i] + pos.clamp(max=lens[i] - 1) for i in g])
        valid = torch.stack([pos < lens[i] for i in g])
        mask = None if all(lens[i] == longest for i in g) else valid.to(device)[:, None, None, :]
        if causal or any(w > 0 and longest - 1 > w for w in window):
            pos_d = pos.to(device)
            in_window = band(pos_d, pos_d, window, causal)[None, None]
            mask = in_window if mask is None else mask & in_window
        flat = valid.flatten()
        out.append(("group", idx.to(device), mask, idx.flatten()[flat].to(device), flat.nonzero().flatten().to(device)))
    return out


def forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, query_start_loc: torch.Tensor,
    window: tuple[int, int], scale: float, causal: bool = False,
) -> None:
    """Bidirectional (or causal) attention of the texts into out ([tokens, heads, head size]).

    query_start_loc: the first token of each text and the end of the last one.
    """
    starts = query_start_loc.tolist()
    grouped(
        q, k, v, out, tuple((a, b - a) for a, b in itertools.pairwise(starts)), window, scale, causal, MAX_SCORES,
    )


def prefill(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    out: torch.Tensor, attn_metadata: Any, window: tuple[int, int], scale: float,
) -> None:
    """The causal attention of a step of decoder layers.

    Whole prompts from q, k and v, the other requests from the paged KV cache (key_cache and value_cache: [blocks,
    block size, KV heads, head size]). attn_metadata: vLLM's TritonAttentionMetadata.
    """
    # The requests of the step, once per step: all layers share the metadata.
    plan = getattr(attn_metadata, "agx_sdpa_plan", None)
    if plan is None:
        starts = attn_metadata.query_start_loc.tolist()
        seq_lens = attn_metadata.seq_lens.tolist()
        whole, partial = [], []
        for i, (a, b) in enumerate(itertools.pairwise(starts)):
            if b - a == seq_lens[i]:
                whole.append((a, b - a))
            elif b > a:
                partial.append((i, a, b - a, seq_lens[i]))
        plan = (tuple(whole), partial)
        attn_metadata.agx_sdpa_plan = plan
    whole, partial = plan
    if whole:
        grouped(q, k, v, out, whole, window, scale, True, PREFILL_MAX_SCORES)
    if partial:
        block_size = key_cache.shape[1]
        with sdpa_kernel([SDPBackend.MATH]):
            for i, start, q_len, seq_len in partial:
                blocks = attn_metadata.block_table[i, :(seq_len + block_size - 1) // block_size]
                paged(
                    q, key_cache, value_cache, out, start, q_len, seq_len, blocks, window, scale, PREFILL_MAX_SCORES,
                )


def grouped(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, segments: tuple[tuple[int, int], ...],
    window: tuple[int, int], scale: float, causal: bool, max_scores: int,
) -> None:
    """The attention of whole texts (their first token and length), with their keys and values from k and v."""
    plan = _plan(segments, q.shape[1], tuple(window), q.device, causal, max_scores)
    with sdpa_kernel([SDPBackend.MATH]):
        for call in plan:
            if call[0] == "single":
                _single(q, k, v, out, call[1], call[2], window, scale, causal, max_scores)
                continue
            _, idx, mask, rows, sel = call
            o = _attend(q[idx], k[idx], v[idx], mask, scale)
            # Only the real tokens: the padded query rows are discarded.
            out.index_copy_(0, rows, o.reshape(-1, *o.shape[2:]).index_select(0, sel))
