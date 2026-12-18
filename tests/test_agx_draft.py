"""Tests of the drafted rows' split between tensor-parallel GPUs (agx_ai/vllm/nemochonk/agx_draft.py)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from agx_ai.vllm.nemochonk import agx_draft


@pytest.mark.parametrize("per_rank", [
    [[1, 2, 3, 4, 5, 6, 7], [70, 80]],  # the frequent tokens mostly in the first GPU's part
    [[1, 2], [70, 80, 90]],
    [[1, 2, 3], []],
    [[1], [70], [140, 150, 160, 170]],  # three GPUs
])
def test_balanced_split_covers_every_token_once(per_rank: list[list[int]]) -> None:
    ranks, vocab = len(per_rank), 1000
    width = max(len(own) for own in per_rank)
    full = [i for own in per_rank for i in own + [-1] * (width - len(own))]  # the gathered rows' token ids
    columns: list[int] = []
    for rank in range(ranks):
        mine, share, targets = agx_draft.balanced_split(per_rank, width, rank, vocab)
        assert len(targets) == ranks * share
        assert len(mine) <= share
        # The rows this GPU keeps are those of its columns in the all-gathered logits, in order
        assert [full[p] for p in mine] == [t for t in targets[rank * share:(rank + 1) * share] if t != vocab]
        columns = targets
    real = [i for own in per_rank for i in own]
    assert sorted(t for t in columns if t != vocab) == sorted(real)
    # Balanced: the GPUs' counts differ by at most one
    counts = [len(agx_draft.balanced_split(per_rank, width, r, vocab)[0]) for r in range(ranks)]
    assert max(counts) - min(counts) <= 1
