"""Tests of the places of the cold experts in RAM (agx_ai/vllm/nemochonk/agx_places.py)."""

from __future__ import annotations

import pytest

from agx_ai.vllm.nemochonk.agx_places import runs


@pytest.mark.parametrize(("places", "expected"), [
    ([], []),
    ([3], [(3, 4)]),
    ([2, 0, 1], [(0, 3)]),
    ([7, 1, 5, 2, 6], [(1, 3), (5, 8)]),
])
def test_runs(places: list[int], expected: list[tuple[int, int]]) -> None:
    assert runs(places) == expected
