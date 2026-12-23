"""Tests of the n-gram lookup of agx_ai/vllm/frame/cpu_mtp.py."""

import ast
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SOURCE = Path(__file__).resolve().parents[3] / "agx_ai" / "vllm" / "frame" / "cpu_mtp.py"
type Match = Callable[[np.ndarray, int, int, int], tuple[int, int]]


def load() -> Match:
    """ngram_match alone, as the module imports vLLM's CPU backend."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    body: list[ast.stmt] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ngram_match"]
    namespace: dict[str, Any] = {"np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["ngram_match"]


ngram_match: Match = load()


def brute_force(tokens: list[int], min_n: int, max_n: int, expected: int) -> tuple[int, int]:
    """The same by comparing every window."""
    for n in range(min(max_n, len(tokens) - 1), min_n - 1, -1):
        starts = [i + n for i in range(len(tokens) - n) if tokens[i : i + n] == tokens[-n:]]
        if starts:
            return (starts[-1] if expected < 0 else min(starts, key=lambda s: abs(s - expected))), n
    return 0, 0


def test_ngram_match_random() -> None:
    """The same match as by brute force, for random tokens of a small vocabulary."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        tokens = rng.integers(0, 4, rng.integers(1, 80))
        min_n = int(rng.integers(1, 4))
        max_n = min_n + int(rng.integers(0, 8))
        expected = int(rng.integers(-1, len(tokens) + 1))
        assert ngram_match(tokens, min_n, max_n, expected) == brute_force(tokens.tolist(), min_n, max_n, expected)


def test_ngram_match_nearest() -> None:
    """Of equally long matches, the one nearest to the expected position, or else the latest one."""
    tokens = np.array([1, 2, 5, 0, 1, 2, 6, 0, 1, 2, 7, 9, 1, 2])
    assert ngram_match(tokens, 2, 4, -1) == (10, 2)
    assert ngram_match(tokens, 2, 4, 3) == (2, 2)
    assert ngram_match(tokens, 2, 4, 7) == (6, 2)
    assert ngram_match(np.array([1, 2, 3, 4]), 2, 4, -1) == (0, 0)
