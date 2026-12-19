"""Tests of agx_ai.vllm.nemochonk.agx_draft_count."""

import pytest

from agx_ai.vllm.nemochonk import agx_draft_count
from agx_ai.vllm.nemochonk.agx_draft_count import DraftCount


def test_count_follows_the_acceptance() -> None:
    count = DraftCount(2, 3, 0.16)
    assert count.next("a") == 2
    for _ in range(40):
        count.update("a", 2, 2)
    assert count.next("a") == 3
    assert count.next("b") == 2  # another request starts anew
    for _ in range(40):
        count.update("a", 3, 0)
    assert count.next("a") == 2
    count.update("b", 2, 2)
    assert count.next("b") == 2


def test_gain_against_cost() -> None:
    # 80 % and 70 % accepted: the third draft is accepted in ~61 % of the steps, against 2.5 tokens per step
    count = DraftCount(2, 3, 0.16)
    count.request, count.one, count.two = "a", 0.8, 0.7
    assert count.next("a") == 3
    count.cost = 0.3
    assert count.next("a") == 2
    # As in chat
    count.cost, count.one, count.two = 0.16, 0.6, 0.35
    assert count.next("a") == 2


def test_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEMOCHONK_DRAFTS", raising=False)
    assert agx_draft_count.make() is None
    monkeypatch.setenv("NEMOCHONK_DRAFTS", "2,3")
    count = agx_draft_count.make()
    assert count is not None
    assert (count.few, count.many) == (2, 3)
    with pytest.raises(ValueError, match="two numbers"):
        DraftCount(3, 3)
