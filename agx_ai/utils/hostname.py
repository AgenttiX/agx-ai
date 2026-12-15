"""The name of this computer that may be written in this repository.

Run ``uv run -m agx_ai.utils.hostname`` to print it (``uv run agx-ai info`` prints it with other information).

Gives "big-machine" for the big machine, "censored" if the hostname is gitignored in ``benchmark/results/``
and must therefore not be written in this repository, and the hostname otherwise.
"""

import hashlib
from pathlib import Path
import socket
import subprocess

REPO_DIR = Path(__file__).resolve().parent.parent.parent
# The hostname of the big machine is not written in this repository, only its hash.
BIG_MACHINE_SHA256 = "6840565ab99a668b85233d4271338291da04c90517c43ca37382f9fff09d5c91"


def repo_alias(host: str) -> str | None:
    """The name in this repository of a computer whose hostname is not written here (the big machine), or None."""
    if hashlib.sha256(host.encode()).hexdigest() == BIG_MACHINE_SHA256:
        return "big-machine"
    return None


def repo_hostname() -> str | None:
    """The name of this computer for this repository, or None if the hostname is censored."""
    host = socket.gethostname()
    alias = repo_alias(host)
    if alias:
        return alias
    try:
        # Exit code 0 means ignored and 1 not ignored. Errors are treated as ignored to be on the safe side.
        ignored = subprocess.run(
            ["git", "-C", str(REPO_DIR), "check-ignore", "-q", f"benchmark/results/{host}.jsonl"], check=False
        ).returncode != 1
    except FileNotFoundError:
        ignored = True
    return None if ignored else host


def main() -> None:
    """Print the name of this computer."""
    print(repo_hostname() or "censored")


if __name__ == "__main__":
    main()
