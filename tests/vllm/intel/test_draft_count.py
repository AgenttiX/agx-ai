"""Tests of agx_ai.vllm.intel.draft_count."""

import pytest

from agx_ai.vllm.intel import draft_count
from agx_ai.vllm.intel.draft_count import DraftCount


def run(count: DraftCount, request: str, steps: int, *, accept_all: bool) -> int:
    """Run steps of a request that accept all or no drafts -> the next number of drafts."""
    for _ in range(steps):
        drafted = count.next(request)
        count.update(request, drafted, drafted if accept_all else 0)
    return count.next(request)


def test_count_follows_the_acceptance() -> None:
    count = DraftCount(1, 4, 0.2)
    assert count.next("a") in (1, 2)
    assert run(count, "a", 40, accept_all=True) == 4
    assert count.next("b") in (1, 2)  # another request starts anew
    assert run(count, "b", 40, accept_all=True) == 4
    assert run(count, "b", 40, accept_all=False) == 1


def test_limits_and_cost() -> None:
    count = DraftCount(2, 3, 0.2)
    assert run(count, "a", 40, accept_all=False) == 2
    # Cheap drafts are worth it at the same acceptance, expensive ones are not
    assert DraftCount(1, 4, 0.01).next("a") == 4
    assert DraftCount(1, 4, 0.8).next("a") == 1


def test_only_reached_drafts_count() -> None:
    count = DraftCount(1, 4, 0.2)
    count.update("a", 4, 1)  # the first accepted, the second rejected, the others unknown
    assert count.accept[0] > draft_count.START > count.accept[1]
    assert count.accept[2:] == [draft_count.START] * 2
    before = list(count.accept)
    count.update("a", 0, 0)
    assert count.accept == before


def test_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_XPU_DRAFTS", raising=False)
    assert draft_count.make(3) is None
    assert draft_count.make(3, {}) is None
    count = draft_count.make(4, {"xpu_drafts": "1-4:0.2"})
    assert count is not None
    assert (count.least, count.most, count.cost) == (1, 4, 0.2)
    assert draft_count.make(0, {"xpu_drafts": "1-4:0.2"}) is None
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        draft_count.make(3, {"xpu_drafts": "1-4:0.2"})
    monkeypatch.setenv("VLLM_XPU_DRAFTS", "1-3:0.1")
    count = draft_count.make(3, {"xpu_drafts": "1-4:0.2"})
    assert count is not None
    assert count.most == 3
    for wrong in ("4", "3-2:0.1", "0-2:0.1", "1-4"):
        with pytest.raises(ValueError, match="xpu_drafts"):
            draft_count.parse(wrong)
