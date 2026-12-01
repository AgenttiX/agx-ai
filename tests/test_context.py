"""Tests for the script that prints the context usage of a Claude Code session."""

import json
import os
from pathlib import Path

import pytest

from agx_ai.claude import context


def assistant(tokens: int, sidechain: bool = False) -> dict:
    return {
        "type": "assistant",
        "isSidechain": sidechain,
        "message": {
            "model": "claude-test",
            "usage": {"input_tokens": 1, "cache_read_input_tokens": tokens, "cache_creation_input_tokens": 10},
        },
    }


def write_transcript(path: Path, entries: list[dict | str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [entry if isinstance(entry, str) else json.dumps(entry) for entry in entries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_context_usage(tmp_path: Path) -> None:
    transcript = write_transcript(tmp_path / "a.jsonl", [
        {"type": "user", "message": {"content": "hi"}},
        assistant(100),
        "not json with \"usage\"",
        assistant(200),
        assistant(5000, sidechain=True),
        {"type": "user", "message": {"content": "\"usage\""}},
    ])
    usage = context.context_usage(transcript)
    assert usage is not None
    assert usage.total == 211
    assert usage.model == "claude-test"
    assert context.context_usage(write_transcript(tmp_path / "b.jsonl", [{"type": "user"}])) is None


def test_find_transcript(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    write_transcript(projects / "-work-repo" / "other.jsonl", [])
    transcript = write_transcript(projects / "-elsewhere" / "abc-123.jsonl", [])
    assert context.find_transcript("abc-123", projects) == transcript
    assert context.find_transcript("missing", projects) is None
    with pytest.raises(ValueError, match="Invalid"):
        context.find_transcript("../x", projects)


def test_latest_transcript(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    old = write_transcript(projects / "-work-repo" / "old.jsonl", [])
    new = write_transcript(projects / "-work-repo" / "new.jsonl", [])
    os.utime(old, (1, 1))
    write_transcript(projects / "-elsewhere" / "other.jsonl", [])
    assert context.latest_transcript(Path("/work/repo"), projects) == new
    assert context.latest_transcript(Path("/none"), projects) is None


def test_project_dir_name() -> None:
    assert context.project_dir_name(Path("/home/user/git/phd-research")) == "-home-user-git-phd-research"
    assert context.project_dir_name(Path("/a/b.c_d")) == "-a-b-c-d"


def test_main_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    monkeypatch.setattr(context, "PROJECTS_DIR", tmp_path)
    write_transcript(tmp_path / context.project_dir_name(Path.cwd()) / "a.jsonl", [assistant(989)])
    for argv in (["--latest"], ["-s", "latest"]):
        assert context.main(argv) == 0
        assert capsys.readouterr().out == "1000\n"


def test_main_without_session(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    assert context.main([]) == 1
    assert capsys.readouterr().out.startswith("unknown (CLAUDE_CODE_SESSION_ID is not set.")


def test_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    transcript = write_transcript(tmp_path / "a.jsonl", [assistant(989)])
    assert context.main(["-t", str(transcript)]) == 0
    assert capsys.readouterr().out == "1000\n"
    assert context.main(["-t", str(transcript), "-w", "8000"]) == 0
    assert capsys.readouterr().out == "12.5\n"
    assert context.main(["-t", str(transcript), "-v"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 1000
    assert context.main(["-t", str(tmp_path / "missing.jsonl")]) == 1
    assert context.main(["-s", "../x"]) == 2
