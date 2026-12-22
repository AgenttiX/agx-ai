"""Tests for the headers of the GitHub MCP server."""

import json
from pathlib import Path
import shutil
import subprocess
import typing as tp

import pytest

from agx_ai.claude import github

REPO_DIR: Path = Path(__file__).resolve().parent.parent.parent
PLUGIN_DIR: Path = REPO_DIR / "claude" / "mods" / "github"


def mock_gh(monkeypatch: pytest.MonkeyPatch, stdout: str = "", returncode: int = 0) -> list[list[str]]:
    """Replace the GitHub CLI, and return the list where its commands are recorded."""
    commands: list[list[str]] = []

    def run(command: list[str], **_: tp.Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode, stdout, "")

    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/gh")
    monkeypatch.setattr(subprocess, "run", run)
    return commands


def test_main(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    commands = mock_gh(monkeypatch, "test-token\n")
    assert github.main() == 0
    assert json.loads(capsys.readouterr().out) == {"Authorization": "Bearer test-token"}
    assert commands == [["/usr/bin/gh", "auth", "token", "--hostname", "github.com"]]


@pytest.mark.parametrize(("stdout", "returncode"), [("", 0), ("", 1), ("test-token", 1)])
def test_no_token(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stdout: str, returncode: int) -> None:
    mock_gh(monkeypatch, stdout, returncode)
    assert github.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "gh auth login" in captured.err
    assert "test-token" not in captured.err


def test_gh_missing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert github.main() == 1
    assert "not found" in capsys.readouterr().err


def test_timeout(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def run(command: list[str], **_: tp.Any) -> tp.NoReturn:
        raise subprocess.TimeoutExpired(command, github.TIMEOUT)

    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/gh")
    monkeypatch.setattr(subprocess, "run", run)
    assert github.main() == 1
    assert "TimeoutExpired" in capsys.readouterr().err


def test_plugin_script_path() -> None:
    """The plugin refers to the script relative to its own directory."""
    config = json.loads((PLUGIN_DIR / ".mcp.json").read_text(encoding="utf-8"))
    helper = config["mcpServers"]["github"]["headersHelper"]
    script = helper.split('"')[1].replace("${CLAUDE_PLUGIN_ROOT}", str(PLUGIN_DIR))
    assert Path(script).resolve() == Path(github.__file__).resolve()
