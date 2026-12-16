"""Tests of the SDPA attention of the Pascal image (agx_ai/vllm/patches/encoder_sdpa.py) against a plain reference.

They run on the CPU with any PyTorch and are skipped without it. The module computes on the GPU in the image, but its
grouping, masks, query-head folding and paged gathers are the same on the CPU.
"""

from __future__ import annotations

import itertools
import types

import pytest

torch: types.ModuleType = pytest.importorskip("torch")

from agx_ai.vllm.patches import encoder_sdpa as es  # noqa: E402


def reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, starts: list[int], window: tuple[int, int], scale: float,
    causal: bool,
) -> torch.Tensor:
    """Each text alone, with the query heads' KV heads repeated, in FP64."""
    out = torch.empty(q.shape, dtype=torch.float64)
    g = q.shape[1] // k.shape[1]
    for a, b in itertools.pairwise(starts):
        pos = torch.arange(b - a)
        mask = es.band(pos, pos, window, causal)
        qq = q[a:b].double().transpose(0, 1)
        kk = k[a:b].double().repeat_interleave(g, 1).transpose(0, 1)
        vv = v[a:b].double().repeat_interleave(g, 1).transpose(0, 1)
        scores = (qq @ kk.transpose(1, 2)) * scale
        scores = scores.masked_fill(~mask, float("-inf"))
        out[a:b] = (scores.softmax(-1) @ vv).transpose(0, 1)
    return out


@pytest.mark.parametrize(
    ("heads", "kv_heads", "window", "causal", "lens", "max_scores"),
    [
        # EmbeddingGemma 2's sliding-window layers: bidirectional, 512 tokens each way
        (4, 2, (31, 31), False, [70, 50, 48, 3, 300], 1 << 23),
        # Long texts in chunks of query rows
        (4, 2, (31, 31), False, [300, 290, 10], 4096),
        (4, 2, (-1, -1), False, [100, 90, 200], 1 << 23),
        # Qwen3-Embedding's causal layers
        (16, 8, (-1, -1), True, [100, 95, 120, 40], 1 << 23),
        (16, 8, (-1, -1), True, [100, 95, 120, 40], 8192),
    ],
)
def test_grouped_matches_reference(
    heads: int, kv_heads: int, window: tuple[int, int], causal: bool, lens: list[int], max_scores: int,
) -> None:
    torch.manual_seed(0)
    starts = [0, *itertools.accumulate(lens)]
    d = 16
    q = torch.randn(starts[-1], heads, d)
    k = torch.randn(starts[-1], kv_heads, d)
    v = torch.randn_like(k)
    out = torch.full_like(q, float("nan"))
    segments = tuple((a, b - a) for a, b in itertools.pairwise(starts))
    es.grouped(q, k, v, out, segments, window, d**-0.5, causal, max_scores)
    torch.testing.assert_close(out.double(), reference(q, k, v, starts, window, d**-0.5, causal), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("max_scores", [1 << 23, 256])
def test_paged_matches_reference(max_scores: int) -> None:
    """The last q_len tokens of a sequence whose keys and values are in scattered blocks of a paged cache."""
    torch.manual_seed(1)
    block_size, seq_len, q_len, heads, kv_heads, d = 4, 37, 9, 4, 2, 8
    num_blocks = (seq_len + block_size - 1) // block_size
    blocks = torch.randperm(20)[:num_blocks]
    k_full = torch.randn(seq_len, kv_heads, d)
    v_full = torch.randn_like(k_full)
    q_full = torch.randn(seq_len, heads, d)
    key_cache = torch.zeros(20, block_size, kv_heads, d)
    value_cache = torch.zeros_like(key_cache)
    pad = num_blocks * block_size - seq_len
    key_cache[blocks] = torch.nn.functional.pad(k_full, (0, 0, 0, 0, 0, pad)).view(-1, block_size, kv_heads, d)
    value_cache[blocks] = torch.nn.functional.pad(v_full, (0, 0, 0, 0, 0, pad)).view(-1, block_size, kv_heads, d)
    q = q_full[seq_len - q_len:]
    out = torch.full_like(q, float("nan"))
    es.paged(q, key_cache, value_cache, out, 0, q_len, seq_len, blocks, (-1, -1), d**-0.5, max_scores)
    expected = reference(q_full, k_full, v_full, [0, seq_len], (-1, -1), d**-0.5, True)[seq_len - q_len:]
    torch.testing.assert_close(out.double(), expected, atol=1e-5, rtol=1e-5)


def test_prefill_splits_whole_and_continued_requests() -> None:
    """A step with a whole prompt and the second chunk of another: both match the reference."""
    torch.manual_seed(2)
    block_size, heads, kv_heads, d = 4, 4, 2, 8
    whole_len, seq_len, q_len = 10, 13, 5
    k_whole, v_whole = torch.randn(whole_len, kv_heads, d), torch.randn(whole_len, kv_heads, d)
    k_seq, v_seq = torch.randn(seq_len, kv_heads, d), torch.randn(seq_len, kv_heads, d)
    q_whole, q_seq = torch.randn(whole_len, heads, d), torch.randn(seq_len, heads, d)
    key_cache = torch.zeros(10, block_size, kv_heads, d)
    value_cache = torch.zeros_like(key_cache)
    blocks = torch.tensor([7, 2, 5, 0])
    key_cache[blocks] = torch.nn.functional.pad(k_seq, (0, 0, 0, 0, 0, 3)).view(-1, block_size, kv_heads, d)
    value_cache[blocks] = torch.nn.functional.pad(v_seq, (0, 0, 0, 0, 0, 3)).view(-1, block_size, kv_heads, d)
    metadata = types.SimpleNamespace(
        query_start_loc=torch.tensor([0, whole_len, whole_len + q_len]),
        seq_lens=torch.tensor([whole_len, seq_len]),
        block_table=torch.stack([torch.tensor([9, 9, 9, 9]), blocks]),
    )
    q = torch.cat([q_whole, q_seq[seq_len - q_len:]])
    k = torch.cat([k_whole, k_seq[seq_len - q_len:]])
    v = torch.cat([v_whole, v_seq[seq_len - q_len:]])
    out = torch.full_like(q, float("nan"))
    es.prefill(q, k, v, key_cache, value_cache, out, metadata, (-1, -1), d**-0.5)
    assert metadata.agx_sdpa_plan == (((0, whole_len),), [(1, whole_len, q_len, seq_len)])
    scale = d**-0.5
    torch.testing.assert_close(
        out[:whole_len].double(), reference(q_whole, k_whole, v_whole, [0, whole_len], (-1, -1), scale, True),
        atol=1e-5, rtol=1e-5,
    )
    torch.testing.assert_close(
        out[whole_len:].double(),
        reference(q_seq, k_seq, v_seq, [0, seq_len], (-1, -1), scale, True)[seq_len - q_len:],
        atol=1e-5, rtol=1e-5,
    )


def test_groups_respect_padding_and_score_budget() -> None:
    # Similar lengths share a call, a much shorter text does not (padding), a long one is alone (scores).
    assert es.groups([100, 95, 30, 1000], 4, 1 << 23) == [[3], [0, 1], [2]]
    assert es.groups([100, 100, 100], 4, 4 * 100 * 100 * 2) == [[0, 1], [2]]
    assert es.groups([0, 5], 4) == [[1]]
