"""Print the context usage of a Claude Code session from its transcript.

The status line (:mod:`agx_ai.claude.statusline`) shows the context usage, but status lines are not shown in
Remote Control sessions, and an agent cannot run ``/context``. Instead, this script reads the token usage of
the latest assistant message from the transcript ``~/.claude/projects/<project>/<session ID>.jsonl``.
The context size is the sum of its ``input_tokens``, ``cache_read_input_tokens`` and
``cache_creation_input_tokens``. The transcript is written after each message, so the result lags by the
message that is being generated.

The session is given by the ``--session`` argument, or by ``CLAUDE_CODE_SESSION_ID``, which Claude Code sets
in its shells. Without either, the script prints "unknown" with the reason and exits with code 1.
The transcript is searched in all projects, as the working directory of a session may have changed.
``--latest`` (or ``--session latest``) uses the most recently modified transcript of the project of the working
directory instead, e.g. outside Claude Code. It may be that of another session in the same project.

The transcript does not record the size of the context window, so a percentage is printed only with
``--window``. The transcript format is not documented, so the field names may change.
Uses only the Python standard library, so it can be run with plain `python3`.

Example::

    python3 -m agx_ai.claude.context              # 92273
    python3 -m agx_ai.claude.context -w 1000000   # 9.2
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import typing as tp

CONFIG_DIR: Path = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))
LATEST: str = "latest"
PROJECTS_DIR: Path = CONFIG_DIR / "projects"
SESSION_ID_RE: re.Pattern[str] = re.compile(r"[\w-]+")
USAGE_KEYS: tuple[str, ...] = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


@dataclass(frozen=True, slots=True)
class ContextUsage:
    """Token usage of the latest assistant message of a transcript."""

    transcript: Path
    input_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    model: str | None

    @property
    def total(self) -> int:
        """The number of tokens in the context."""
        return self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens


def context_usage(transcript: Path) -> ContextUsage | None:
    """Return the usage of the latest assistant message of the main thread, or None if there is none."""
    latest: dict[str, tp.Any] | None = None
    with transcript.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            # Skip the other entry types cheaply, as transcripts can be large.
            if '"usage"' not in line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict) or entry.get("type") != "assistant" or entry.get("isSidechain"):
                continue
            message = entry.get("message")
            if isinstance(message, dict) and isinstance(message.get("usage"), dict):
                latest = message
    if latest is None:
        return None
    usage = latest["usage"]
    tokens = [usage.get(key) for key in USAGE_KEYS]
    model = latest.get("model")
    return ContextUsage(
        transcript,
        *(value if isinstance(value, int) and not isinstance(value, bool) else 0 for value in tokens),
        model=model if isinstance(model, str) else None,
    )


def find_transcript(session_id: str, projects_dir: Path | None = None) -> Path | None:
    """Return the transcript of a session in any project, or None if it is not found."""
    if projects_dir is None:
        projects_dir = PROJECTS_DIR
    if not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(f"Invalid session ID: {session_id!r}")
    matches = sorted(projects_dir.glob(f"*/{session_id}.jsonl"), key=lambda path: path.stat().st_mtime)
    return matches[-1] if matches else None


def latest_transcript(cwd: Path | None = None, projects_dir: Path | None = None) -> Path | None:
    """Return the most recently modified transcript of the project of a working directory, or None."""
    if projects_dir is None:
        projects_dir = PROJECTS_DIR
    project = projects_dir / project_dir_name(Path.cwd() if cwd is None else cwd)
    transcripts = sorted(project.glob("*.jsonl"), key=lambda path: path.stat().st_mtime)
    return transcripts[-1] if transcripts else None


def project_dir_name(cwd: Path) -> str:
    """Return the name of the project directory of a working directory, e.g. ``-home-user-git-repo``."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(cwd))


def main(argv: list[str] | None = None) -> int:
    """Print the context usage of the current or given session. Return the exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument(
        "-s", "--session", help=f"session ID, or {LATEST!r} for --latest (default: the current session)"
    )
    parser.add_argument(
        "-l", "--latest", action="store_const", const=LATEST, dest="session",
        help="use the latest transcript of the project of the working directory",
    )
    parser.add_argument("-t", "--transcript", type=Path, help="path of the transcript (overrides --session)")
    parser.add_argument("-w", "--window", type=int, help="context window size: print the usage in percent")
    parser.add_argument("-v", "--verbose", action="store_true", help="print the details as JSON")
    args = parser.parse_args(argv)

    transcript: Path | None = args.transcript
    if transcript is None:
        session_id = args.session or os.environ.get("CLAUDE_CODE_SESSION_ID")
        if not session_id:
            print(
                "unknown (CLAUDE_CODE_SESSION_ID is not set. This command is for Claude Code only.)"
            )
            return 1
        if session_id == LATEST:
            transcript = latest_transcript()
        else:
            try:
                transcript = find_transcript(session_id)
            except ValueError as error:
                print(error, file=sys.stderr)
                return 2
    if transcript is None or not transcript.is_file():
        print("Transcript not found", file=sys.stderr)
        return 1
    usage = context_usage(transcript)
    if usage is None:
        print(f"No token usage in {transcript}", file=sys.stderr)
        return 1

    percentage = 100 * usage.total / args.window if args.window else None
    if args.verbose:
        print(json.dumps({
            "transcript": str(usage.transcript),
            "model": usage.model,
            **{key: getattr(usage, key) for key in USAGE_KEYS},
            "total": usage.total,
            "window": args.window,
            "percentage": None if percentage is None else round(percentage, 1),
        }, indent=2))
    elif percentage is not None:
        print(f"{percentage:.1f}")
    else:
        print(usage.total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
