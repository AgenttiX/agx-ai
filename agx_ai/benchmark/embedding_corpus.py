r"""Build the corpus of the embedding retrieval test: this repository's Markdown files and ten stdlib packages.

The chunks are written as JSON lines (``text`` and ``source`` per line) for
[`embedding_retrieval_eval.py`](embedding_retrieval_eval.py). The corpus is deterministic for a given git commit and
Python version:

- The Markdown files are read from the git commit (default ``HEAD``) with ``git ls-tree`` and ``git show``, not from
  the working tree, so uncommitted changes and the copies in ``.claude/worktrees`` are not included.
- The Python files of ten packages of the standard library of the Python that runs this script (by default
  ``asyncio``, ``email``, ``json``, ``http``, ``concurrent``, ``logging``, ``unittest``, ``importlib``,
  ``xml/etree`` and ``sqlite3``), so run it with the same Python version (``uv run --python 3.14.x``) to get the
  same chunks.
- The files are sorted by path and cut into chunks of 2500 characters; chunks with less than 200 characters of
  non-whitespace are skipped.

The script prints the number of chunks and the SHA-256 of the output, so that two corpora can be compared without
storing them. The questions are then written by an LLM with ``embedding_retrieval_eval questions`` (temperature 0, a
seeded sample of the chunks).

The corpus of 2026-12-14 (vllm-radeon-vii-embedding/README.md) was made from the working tree with the same chunking
and included 276 chunks of the worktree copies; this script leaves them out, so its numbers are not comparable.

Example:
    uv run --python 3.14 -m agx_ai.benchmark.embedding_corpus --commit HEAD --out /tmp/chunks.jsonl
"""

import argparse
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import sysconfig

REPO = Path(__file__).resolve().parents[2]
STDLIB_PACKAGES = (
    "asyncio", "email", "json", "http", "concurrent", "logging", "unittest", "importlib", "xml/etree", "sqlite3",
)
CHUNK_CHARS = 2500
MIN_CHARS = 200


def chunk_text(text: str, size: int = CHUNK_CHARS, min_chars: int = MIN_CHARS) -> Iterator[str]:
    """Cut a text into chunks of ``size`` characters, skipping chunks with little content."""
    for i in range(0, len(text), size):
        chunk = text[i : i + size]
        if len(chunk.strip()) >= min_chars:
            yield chunk


def repo_markdown(repo: Path, commit: str) -> list[tuple[str, str]]:
    """Return (path, text) of the Markdown files of a git commit, sorted by path."""
    names = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", "-z", commit],
        check=True, capture_output=True,
    ).stdout.decode().split("\0")
    files = []
    for name in sorted(n for n in names if n.endswith(".md")):
        data = subprocess.run(
            ["git", "-C", str(repo), "show", f"{commit}:{name}"], check=True, capture_output=True,
        ).stdout
        files.append((name, data.decode("utf-8", errors="replace")))
    return files


def stdlib_files(stdlib: Path, packages: tuple[str, ...]) -> list[tuple[str, str]]:
    """Return (path relative to the stdlib, text) of the Python files of the given packages."""
    return [
        (f"stdlib/{path.relative_to(stdlib).as_posix()}", path.read_text(errors="replace"))
        for package in packages
        for path in sorted((stdlib / package).rglob("*.py"))
    ]


def build(files: list[tuple[str, str]]) -> list[dict[str, str]]:
    """Return the chunks of the files in order."""
    return [{"text": chunk, "source": source} for source, text in files for chunk in chunk_text(text)]


def main() -> None:
    """Parse the arguments and write the corpus."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="JSON lines file for the chunks")
    parser.add_argument("--commit", default="HEAD", help="git commit of the Markdown files (default %(default)s)")
    parser.add_argument("--repo", type=Path, default=REPO, help="git repository (default: this repository)")
    parser.add_argument("--no-stdlib", action="store_true", help="only the Markdown files of the repository")
    args = parser.parse_args()

    commit = subprocess.run(
        ["git", "-C", str(args.repo), "rev-parse", args.commit], check=True, capture_output=True, text=True,
    ).stdout.strip()
    files = repo_markdown(args.repo, commit)
    if not args.no_stdlib:
        files += stdlib_files(Path(sysconfig.get_paths()["stdlib"]), STDLIB_PACKAGES)
    chunks = build(files)
    data = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks).encode()
    args.out.write_bytes(data)
    python = "" if args.no_stdlib else f", Python {sys.version.split()[0]}"
    print(
        f"{len(chunks)} chunks of {len(files)} files (commit {commit[:12]}{python}) -> {args.out}\n"
        f"sha256 {hashlib.sha256(data).hexdigest()}"
    )


if __name__ == "__main__":
    main()
