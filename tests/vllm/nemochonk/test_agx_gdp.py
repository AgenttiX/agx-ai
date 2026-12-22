"""Tests of the parts of a prompt chunk's recurrence (agx_ai/vllm/nemochonk/agx_gdp.py)."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

import torch

from agx_ai.vllm.nemochonk import agx_gdp


@pytest.mark.parametrize(("tokens", "part", "count"), [
    (8192, 2048, 4), (7744, 2048, 4), (3072, 2048, 1), (3073, 2048, 2), (100, 2048, 1), (8192, 0, 1)])
def test_part_ranges(tokens: int, part: int, count: int) -> None:
    ranges = agx_gdp.part_ranges(tokens, part)
    assert len(ranges) == count
    assert (ranges[0][0], ranges[-1][1]) == (0, tokens)
    assert all(a[1] == b[0] and a[1] % 64 == 0 for a, b in pairwise(ranges))
    assert all(b - a <= max(part * 3 // 2, 0) for a, b in ranges) or part == 0


def test_requests_of_leaves_out_requests_without_tokens() -> None:
    starts = [0, 100, 164, 5000, 7744, 7744]
    assert agx_gdp.requests_of(starts, 0, 2048) == ([0, 1, 2], [0, 100, 164, 2048])
    assert agx_gdp.requests_of(starts, 2048, 4096) == ([2], [0, 2048])
    assert agx_gdp.requests_of(starts, 4096, 7744) == ([2, 3], [0, 904, 3648])


@pytest.mark.parametrize("starts", [[0, 6000], [0, 10, 2500, 6000, 6000], [0, 2048, 4096, 6000]])
def test_prefill_is_the_same_as_at_once(monkeypatch: pytest.MonkeyPatch, starts: list[int]) -> None:
    def run(x: torch.Tensor, state: torch.Tensor, first: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A recurrence with the interface of the fork's: running sums per request."""
        begins: Any = first.tolist()
        assert all(a < b for a, b in pairwise(begins)) or begins == starts
        out, last = torch.empty_like(x), state.clone()
        for i, (a, b) in enumerate(pairwise(begins)):
            out[a:b] = state[i] + x[a:b].cumsum(0)
            if b > a:
                last[i] = out[b - 1]
        return out, last

    monkeypatch.setattr(agx_gdp, "PART", 2048)
    x = torch.randint(-5, 6, (6000, 3)).float()
    state, first = torch.randint(-5, 6, (len(starts) - 1, 3)).float(), torch.tensor(starts, dtype=torch.int32)
    expected = run(x, state, first)
    result = agx_gdp.prefill(run, (x,), state, first)
    assert result is not None
    assert torch.equal(result[0], expected[0])
    assert torch.equal(result[1], expected[1])
    assert agx_gdp.prefill(run, (x[:3000],), state[:1], torch.tensor([0, 3000])) is None
