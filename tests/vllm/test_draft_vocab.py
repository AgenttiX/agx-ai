"""Tests of agx_ai/vllm/draft_vocab.py."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from agx_ai.vllm import draft_vocab


def test_rank_weighs_both_counts_equally() -> None:
    # Token 7 is 50 % of the generations, token 3 50 % of the corpus, token 5 a quarter of both: all score 0.25.
    generated = Counter({7: 2, 5: 1, 9: 1})
    corpus = Counter({3: 200, 5: 100, 1: 100})
    assert draft_vocab.rank(generated, corpus) == [3, 5, 7, 1, 9]


def test_rank_ties_to_lower_id() -> None:
    assert draft_vocab.rank(Counter({4: 1, 2: 1}), Counter({4: 1, 2: 1})) == [2, 4]


def test_write_vocab(tmp_path: Path) -> None:
    path = tmp_path / "v.txt"
    draft_vocab.write_vocab(path, [5, 1, 3], "comment")
    assert path.read_text(encoding="utf-8") == "# comment\n5\n1\n3\n"


def test_corpus_files_filters(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.bin").write_bytes(b"\0")
    (tmp_path / "big.md").write_text("y" * 50)
    for d in (".git", "__pycache__", "sub"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "c.py").write_text("z = 2\n")
    found = [p.relative_to(tmp_path).as_posix() for p in draft_vocab.corpus_files([tmp_path], max_bytes=20)]
    assert found == ["a.py", "sub/c.py"]


def test_main_from_saved_counts(tmp_path: Path) -> None:
    counts = tmp_path / "counts.json"
    counts.write_text('{"generated": {"7": 3, "2": 1}, "corpus": {"2": 5, "9": 5}, "files": 2}')
    out = tmp_path / "vocab.txt"
    assert draft_vocab.main(["--counts", str(counts), "--limit", "2", "--out", str(out)]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("# Qwen/Qwen4-35B-A3B token ids by frequency in 4 generated tokens and 10 tokens of 2")
    # 7 and 2 both score 0.375 (ties to the lower id), 9 0.25.
    assert lines[1:] == ["2", "7"]
