"""Generic helpers: run commands, capture their output, write to the files of /sys and /proc, and format sizes."""

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import subprocess


def capture(cmd: Sequence[str], cwd: Path | None = None, env: Mapping[str, str] | None = None) -> str:
    """The standard output of a command, which must succeed."""
    return subprocess.run(list(cmd), check=True, text=True, capture_output=True, cwd=cwd, env=env).stdout


def gib(n_bytes: float) -> str:
    """A size in GiB with one decimal."""
    return f"{n_bytes / 2**30:.1f} GiB"


def run(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stdin: str | None = None,
    quiet: bool = False,
    check: bool = True,
    echo: bool = True,
) -> int:
    """Run a command with its output on the terminal, and return its exit code.

    :param cmd: the command and its arguments
    :param cwd: the working directory
    :param env: the environment (default: this process's)
    :param stdin: the text to give to the standard input
    :param quiet: discard the standard output
    :param check: raise CalledProcessError if the command fails (and FileNotFoundError if the program is missing);
        otherwise a missing program gives the exit code 127, as in a shell
    :param echo: print the command first, after "+ "
    """
    if echo:
        print("+", " ".join(cmd), flush=True)
    try:
        return subprocess.run(
            list(cmd), check=check, text=True, cwd=cwd, env=env, input=stdin,
            stdout=subprocess.DEVNULL if quiet else None,
        ).returncode
    except FileNotFoundError:
        if check:
            raise
        print(f"{cmd[0]} not found")
        return 127


def write_root(path: Path, value: str) -> None:
    """Write a value to a file of /sys or /proc, with sudo unless running as root."""
    if os.geteuid() == 0:
        path.write_text(value)
    else:
        run(["sudo", "tee", str(path)], stdin=value, quiet=True)
