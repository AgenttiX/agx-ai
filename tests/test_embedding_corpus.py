"""Tests of the corpus builder of the embedding retrieval test."""

from pathlib import Path
import subprocess

from agx_ai.benchmark import embedding_corpus as ec


def test_chunk_text_skips_short_chunks() -> None:
    text = "a" * 2500 + "b" * 300 + " " * 2200 + "c" * 100
    chunks = list(ec.chunk_text(text))
    assert chunks == ["a" * 2500, "b" * 300 + " " * 2200]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_repo_markdown_reads_the_commit_not_the_working_tree(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "b.md").write_text("x" * 300)
    (tmp_path / "a.md").write_text("y" * 300)
    (tmp_path / "c.txt").write_text("z" * 300)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
    (tmp_path / "a.md").write_text("changed" * 100)
    (tmp_path / "d.md").write_text("untracked" * 100)
    files = ec.repo_markdown(tmp_path, "HEAD")
    assert files == [("a.md", "y" * 300), ("b.md", "x" * 300)]
    chunks = ec.build(files)
    assert [c["source"] for c in chunks] == ["a.md", "b.md"]


def test_stdlib_files_are_sorted(tmp_path: Path) -> None:
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "z.py").write_text("z")
    (tmp_path / "pkg" / "sub" / "a.py").write_text("a")
    assert ec.stdlib_files(tmp_path, ("pkg",)) == [("stdlib/pkg/sub/a.py", "a"), ("stdlib/pkg/z.py", "z")]
