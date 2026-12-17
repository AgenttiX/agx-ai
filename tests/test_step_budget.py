"""Tests of agx_ai.vllm.hyperqwen.step_budget, the draft tokens by the number of requests."""

from dataclasses import dataclass

import pytest

from agx_ai.vllm.hyperqwen import step_budget


@dataclass
class Request:
    """The attributes of vLLM's request that the module reads."""

    num_computed_tokens: int
    num_prompt_tokens: int


def test_step_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGX_SPEC_STEP_TOKENS", raising=False)
    assert step_budget.step_tokens() == 0
    for value, tokens in (("", 0), ("0", 0), (" 16 ", 16)):
        monkeypatch.setenv("AGX_SPEC_STEP_TOKENS", value)
        assert step_budget.step_tokens() == tokens
    for value in ("1", "-8", "x", "8.5"):
        monkeypatch.setenv("AGX_SPEC_STEP_TOKENS", value)
        with pytest.raises(ValueError, match="AGX_SPEC_STEP_TOKENS"):
            step_budget.step_tokens()


def test_draft_limit() -> None:
    assert [step_budget.draft_limit(n, 6, 8) for n in range(1, 6)] == [6, 3, 1, 1, 1]
    assert [step_budget.draft_limit(n, 6, 16) for n in range(1, 5)] == [6, 6, 4, 3]
    assert step_budget.draft_limit(4, 6, 0) == 6
    assert step_budget.draft_limit(0, 6, 8) == 6


@pytest.mark.parametrize("budget", [8, 16, 28])
@pytest.mark.parametrize("most", [1, 3, 6])
def test_steps_have_graphs(budget: int, most: int) -> None:
    """Every step within the budget has a graph of its shape, and no graph is larger than the budget."""
    lens = step_budget.graph_query_lens(range(2, most + 2), 4, budget)
    assert all(q * n <= budget for q, n in lens.items())
    for n in range(1, 5):
        for k in range(1, step_budget.draft_limit(n, most, budget) + 1):
            assert n * (1 + k) > budget or lens[1 + k] >= n


def test_graph_query_lens_without_budget() -> None:
    assert step_budget.graph_query_lens([2, 7], 4, 0) == {2: 4, 7: 4}
    assert step_budget.graph_query_lens([2, 9], 4, 8) == {2: 4}


def test_prompts_do_not_take_drafts() -> None:
    """A request that is still reading its prompt does not count; one that reads the last of it does."""
    requests = {"a": Request(120, 100), "b": Request(2048, 9000), "c": Request(8000, 9000)}
    assert step_budget.step_limit({"a": 7, "b": 2048}, requests, 6, 8) == 6
    assert step_budget.step_limit({"a": 7, "c": 1000}, requests, 6, 8) == 3
    assert step_budget.step_limit({"a": 7, "c": 1000}, requests, 6, 0) == 6
    assert step_budget.count_drafting({"gone": 1}, requests) == 1
