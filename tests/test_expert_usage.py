"""Tests of the rankings of the experts (agx_ai/benchmark/vllm/expert_usage.py)."""

from __future__ import annotations

import numpy as np
import pytest

from agx_ai.benchmark.vllm import expert_usage


def test_cold_share_counts_the_uses_outside_of_the_hot_experts() -> None:
    counts = np.array([[1, 5, 4], [0, 0, 10]])
    ranking = expert_usage.rank(counts)
    assert ranking[0].tolist() == [1, 2, 0]
    assert expert_usage.cold_share(ranking, counts, 1) == pytest.approx(5 / 20)
    assert expert_usage.cold_share(ranking, counts, 3) == 0


def test_cross_validation_does_not_see_the_tested_conversation() -> None:
    # Each conversation uses its own expert: perfect in-sample, useless for the others
    per = np.eye(4, dtype=np.int64)[:, None, :] * 10
    assert expert_usage.cross_validate(per, None, 0, hot=3, folds=4) == pytest.approx(1)
    # All use the same one: a ranking from the others covers it
    same = np.zeros((4, 1, 4), dtype=np.int64)
    same[:, :, 2] = 10
    assert expert_usage.cross_validate(same, None, 0, hot=1, folds=4) == pytest.approx(0)


def test_conversations_are_distinct_and_mix_tasks_and_topics() -> None:
    prompts = expert_usage.conversations()
    assert len(set(prompts)) == len(prompts) == len(expert_usage.TASKS) * len(expert_usage.TOPICS)
