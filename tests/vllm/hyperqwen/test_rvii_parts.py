"""Test of the parts of large prefill chunks in rvii.py (vllm-rtx3090-hyperqwen-qwen4/hyperqwen-rvii.patch)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

PATCH: Path = Path(__file__).parents[3] / "vllm-rtx3090-hyperqwen-qwen4" / "hyperqwen-rvii.patch"


@pytest.fixture
def part_bounds() -> Callable[[int, int], list[tuple[int, int]]]:
    """The function from the patch, as the module itself needs vLLM and a GPU."""
    m = re.search(r"^\+def part_bounds\(.*?(?=^\+\n\+\n)", PATCH.read_text(), re.DOTALL | re.MULTILINE)
    assert m is not None
    names: dict = {"triton": SimpleNamespace(cdiv=lambda a, b: -(-a // b))}
    exec(re.sub(r"^\+", "", m[0], flags=re.MULTILINE), names)
    return names["part_bounds"]


@pytest.mark.parametrize("most", [2304, 7])
def test_part_bounds(part_bounds: Callable[[int, int], list[tuple[int, int]]], most: int) -> None:
    for tokens in range(1, 4 * most, max(1, most // 50)):
        parts = part_bounds(tokens, most)
        # All tokens once and in order, in the fewest parts
        assert [t for a, b in parts for t in range(a, b)] == list(range(tokens))
        assert all(0 < b - a <= most for a, b in parts)
        assert len(parts) == -(-tokens // most)
    assert part_bounds(2 * most, most) == [(0, most), (most, 2 * most)]
