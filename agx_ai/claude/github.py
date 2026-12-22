"""Print the HTTP headers for the GitHub MCP server, using the token of the GitHub CLI.

Claude Code runs this script as the ``headersHelper`` of the plugin ``claude/mods/github`` each time it connects
to the server. The token therefore does not have to be stored in an environment variable, where it would expire.
Log in first with ``gh auth login``. The output contains the token, so do not run this where it would be logged.
Uses only the Python standard library, so it can be run with plain `python3`.
"""

import json
import shutil
import subprocess
import sys

HOST: str = "github.com"
# Claude Code stops waiting for the headers after 10 seconds.
TIMEOUT: float = 8


def github_token(host: str = HOST) -> str:
    """Return the token of the GitHub CLI. Raise RuntimeError if it is not available."""
    gh = shutil.which("gh")
    if gh is None:
        raise RuntimeError("The GitHub CLI (gh) was not found.")
    try:
        result = subprocess.run(
            [gh, "auth", "token", "--hostname", host],
            capture_output=True, check=False, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Running the GitHub CLI failed: {type(error).__name__}") from error
    token = result.stdout.strip()
    if result.returncode != 0 or not token:
        raise RuntimeError(f"The GitHub CLI has no token for {host}. Log in with: gh auth login")
    return token


def main() -> int:
    """Print the headers as JSON. Return the exit code."""
    try:
        token = github_token()
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps({"Authorization": f"Bearer {token}"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
