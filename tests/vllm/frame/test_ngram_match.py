"""Tests of the n-gram drafts of agx_ai/vllm/frame/cpu_mtp.py."""

import ast
from collections.abc import Callable
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

SOURCE = Path(__file__).resolve().parents[3] / "agx_ai" / "vllm" / "frame" / "cpu_mtp.py"
type Match = Callable[[np.ndarray, int, int, int], tuple[int, int]]


def load() -> dict[str, Any]:
    """The n-gram functions alone, as the module imports vLLM's CPU backend."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    names = ("ngram_match", "_NgramRequest", "confident_drafts")
    body: list[ast.stmt] = [n for n in tree.body
                            if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names]
    namespace: dict[str, Any] = {"np": np, "dataclasses": dataclasses, "NGRAM_PRIOR": 0.5, "NGRAM_RATE": 0.1}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


MODULE: dict[str, Any] = load()
ngram_match: Match = MODULE["ngram_match"]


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


def test_request_copy() -> None:
    """A copy raises the estimate and continues in place; a wrong proposal lowers the estimate."""
    source = np.arange(100, 160)
    request = MODULE["_NgramRequest"]()
    tokens = np.concatenate([source, [1], source[:10]])
    proposal, p = request.propose(tokens, 2, 8, 15)
    assert proposal.tolist() == list(range(110, 125))
    assert p == 0.5
    tokens = np.concatenate([tokens, proposal])
    proposal, p = request.propose(tokens, 2, 8, 15)
    assert proposal.tolist() == list(range(125, 140))
    assert abs(p - (1 - 0.5 * 0.9**15)) < 1e-9
    _, lower = request.propose(np.concatenate([tokens, [7], source[30:38]]), 2, 8, 15)
    assert abs(lower - 0.9 * p) < 1e-9


def test_confident_drafts() -> None:
    """The most drafts that are all right with the given probability, within those available."""
    confident_drafts = MODULE["confident_drafts"]
    assert confident_drafts(0.5, 15, 0.5) == 1
    assert confident_drafts(0.9, 15, 0.5) == 6
    assert confident_drafts(1.0, 15, 0.5) == 15
    assert confident_drafts(0.99, 4, 0.5) == 4
    assert confident_drafts(0.99, 0, 0.5) == 0
