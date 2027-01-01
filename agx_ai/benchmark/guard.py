"""Checks before a benchmark: only one runs at a time on this computer, and the CPU is not busy with something else.

Each benchmark script calls ``add_arguments`` for the command-line flags and ``start`` before its first request.

- **One at a time:** a lock on ``LOCK_PATH``, which is the same for all checkouts of this repository of the user. The
  operating system releases it when the process exits, also if it crashes, so a leftover file does no harm.
  ``--allow-parallel`` runs the benchmark anyway, e.g. for two servers on different GPUs.
- **CPU load:** the load average of the past minute, i.e. the processes that run or wait for a CPU or the disk. Other
  programs can halve the speed of a model with experts on the CPU (Mistral 5 on agx-z2e with 20-60 busy cores).
  ``--allow-busy-cpu`` runs the benchmark anyway.

The load average also has the minute before, e.g. the previous benchmark or the start of the server. With
``--wait-idle SECONDS``, the benchmark waits up to that long until the load is low enough.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import os
from pathlib import Path
import sys
import time
from typing import IO

LOCK_PATH: Path = Path.home() / ".cache" / "agx-ai" / "benchmark.lock"
# The highest load: a share of the logical CPUs, but at least MIN_LOAD, as a desktop alone has a load of ~1.
MAX_LOAD_SHARE: float = 0.1
MIN_LOAD: float = 1.5
POLL_S: float = 5.0
WINDOWS_SAMPLE_S: float = 10.0

# The lock is held as long as this file is open, i.e. until the process exits.
held: IO[str] | None = None


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the flags of the checks to the command line of a benchmark."""
    group = parser.add_argument_group("checks before the start")
    group.add_argument("--allow-parallel", action="store_true",
                       help="run also if another benchmark is running on this computer")
    group.add_argument("--allow-busy-cpu", action="store_true",
                       help="run also if the CPU load of the past minute is high")
    group.add_argument("--wait-idle", type=float, default=0, metavar="SECONDS",
                       help="wait up to this long for a low CPU load, e.g. after the start of the server or another "
                            "benchmark (default: do not wait)")


def _windows_busy_cpus(cpus: int) -> float:
    """The mean number of busy CPUs during the next seconds, as Windows has no load average."""
    kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009 (exists only on Windows)

    def times() -> tuple[int, int]:
        idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value  # the kernel time includes the idle time

    idle_0, total_0 = times()
    time.sleep(WINDOWS_SAMPLE_S)
    idle_1, total_1 = times()
    return cpus * (1 - (idle_1 - idle_0) / max(1, total_1 - total_0))


def cpu_load() -> float:
    """The mean number of processes that ran or waited during the past minute."""
    if hasattr(os, "getloadavg"):
        return os.getloadavg()[0]
    return _windows_busy_cpus(os.cpu_count() or 1)


def max_load() -> float:
    """The highest load with which a benchmark starts."""
    return max(MIN_LOAD, MAX_LOAD_SHARE * (os.cpu_count() or 1))


def check_cpu(wait_s: float = 0) -> None:
    """Exit with a message if the CPU is busy, after waiting up to ``wait_s`` seconds."""
    limit = max_load()
    end = time.monotonic() + wait_s
    load = cpu_load()
    if load > limit and wait_s > 0:
        print(f"waiting up to {wait_s:g} s for a CPU load of at most {limit:.1f} (now {load:.1f})...", file=sys.stderr)
    while load > limit and time.monotonic() < end:
        time.sleep(min(POLL_S, max(0.0, end - time.monotonic())))
        load = cpu_load()
    if load > limit:
        raise SystemExit(
            f"The CPU is busy: the load of the past minute is {load:.1f}, and the limit {limit:.1f} "
            f"({os.cpu_count()} logical CPUs), so the results could be wrong. Stop the other programs, wait for them "
            "with --wait-idle SECONDS, or start anyway with --allow-busy-cpu."
        )


def _lock(file: IO[str]) -> bool:
    """Lock the open file without waiting. False if another process has locked it."""
    try:
        if sys.platform == "win32":
            import msvcrt  # noqa: PLC0415 (exists only on Windows)

            # Far behind the text, as others cannot read a locked part of a file.
            file.seek(1 << 30)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415 (does not exist on Windows)

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def acquire(name: str) -> None:
    """Take the lock until the process exits, or exit with a message if another benchmark has it."""
    global held  # noqa: PLW0603
    if held is not None:
        return
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    file = LOCK_PATH.open("a+", encoding="utf-8")
    if not _lock(file):
        file.seek(0)
        holder = file.read().strip() or "unknown"
        file.close()
        raise SystemExit(f"Another benchmark is running ({holder}), and both would be slower. Wait until it has "
                         "finished, or start anyway with --allow-parallel.")
    # Not the command line, as it may contain an API key.
    file.seek(0)
    file.truncate()
    file.write(f"{name}, PID {os.getpid()}, since {dt.datetime.now().astimezone().isoformat(timespec='seconds')}\n")
    file.flush()
    held = file


def start(args: argparse.Namespace) -> None:
    """Do the checks that the command line does not turn off. Call this before the first request."""
    if not args.allow_parallel:
        acquire(Path(sys.argv[0]).stem)
    if not args.allow_busy_cpu:
        check_cpu(args.wait_idle)
