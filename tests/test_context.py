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


def test_project_dir_name() -> None:
    assert context.project_dir_name(Path("/home/user/git/phd-research")) == "-home-user-git-phd-research"
    assert context.project_dir_name(Path("/a/b.c_d")) == "-a-b-c-d"


def test_find_transcript(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    old = write_transcript(projects / "-work-repo" / "old.jsonl", [])
    new = write_transcript(projects / "-work-repo" / "new.jsonl", [])
    os.utime(old, (1, 1))
    other = write_transcript(projects / "-elsewhere" / "abc-123.jsonl", [])
    assert context.find_transcript(None, Path("/work/repo"), projects) == new
    assert context.find_transcript("abc-123", Path("/work/repo"), projects) == other
    assert context.find_transcript("missing", projects_dir=projects) is None
    assert context.find_transcript(None, Path("/none"), projects) is None
    with pytest.raises(ValueError, match="Invalid"):
        context.find_transcript("../x", projects_dir=projects)


def test_session_id_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "from-env")
    assert context.session_id_from_env(tmp_path) == "from-env"
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID")
    monkeypatch.delenv("CLAUDE_PID", raising=False)
    assert context.session_id_from_env(tmp_path) is None
    monkeypatch.setenv("CLAUDE_PID", "42")
    assert context.session_id_from_env(tmp_path) is None
    (tmp_path / "42.json").write_text(json.dumps({"sessionId": "from-pid"}), encoding="utf-8")
    assert context.session_id_from_env(tmp_path) == "from-pid"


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
