"""Tests of agx_ai.benchmark.guard."""

import argparse
import ast
from pathlib import Path
import subprocess
import sys

import pytest

from agx_ai.benchmark import guard
from agx_ai.utils.hostname import REPO_DIR

BENCHMARKS = REPO_DIR / "agx_ai" / "benchmark"
# Scripts that only read files, start a server or print the temperatures
NOT_BENCHMARKS = {"core_fault", "embedding_corpus", "memprobe", "profile_kernels", "temps", "test_server"}


@pytest.fixture(autouse=True)
def _fresh_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard, "LOCK_PATH", tmp_path / "cache" / "benchmark.lock")
    monkeypatch.setattr(guard, "held", None)


def parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    guard.add_arguments(parser)
    return parser.parse_args(argv)


def hold_lock() -> subprocess.Popen[str]:
    """Another process that has the lock until its standard input is closed."""
    code = ("import sys; from pathlib import Path; from agx_ai.benchmark import guard; "
            f"guard.LOCK_PATH = Path({str(guard.LOCK_PATH)!r}); guard.acquire('other'); "
            "print('locked', flush=True); sys.stdin.read()")
    process = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               cwd=REPO_DIR)
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "locked"
    return process


def test_one_benchmark_at_a_time() -> None:
    with hold_lock() as other:
        with pytest.raises(SystemExit, match=rf"Another benchmark is running \(other, PID {other.pid}, since .*"
                                             "--allow-parallel"):
            guard.start(parse())
        guard.start(parse("--allow-parallel"))
        assert guard.held is None
        # The operating system releases the lock of a process that is killed.
        other.kill()
    guard.start(parse())
    assert guard.held is not None
    guard.start(parse())  # The same process may run several benchmarks.


def test_busy_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(guard, "cpu_load", lambda: 6.3)
    guard.start(parse())
    monkeypatch.setattr(guard, "cpu_load", lambda: 6.5)
    with pytest.raises(SystemExit, match=r"is 6\.5, and the limit 6\.4 \(64 logical CPUs\).*--allow-busy-cpu"):
        guard.start(parse())
    guard.start(parse("--allow-busy-cpu"))


def test_wait_idle(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    now = [0.0]
    monkeypatch.setattr(guard.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(guard.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(guard, "cpu_load", lambda: 100.0 - now[0])
    guard.start(parse("--wait-idle", "200"))
    assert 90 <= now[0] <= 100
    assert "waiting up to 200 s" in capsys.readouterr().err
    now[0] = 0
    with pytest.raises(SystemExit, match="The CPU is busy"):
        guard.start(parse("--wait-idle", "12"))
    assert now[0] == 12


def test_limit_of_small_computers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard.os, "cpu_count", lambda: 8)
    assert guard.max_load() == guard.MIN_LOAD


def test_all_benchmarks_have_the_checks() -> None:
    """A new script in agx_ai/benchmark either has the checks or is listed above."""
    scripts = [p for p in BENCHMARKS.rglob("*.py") if '__name__ == "__main__"' in p.read_text(encoding="utf-8")]
    assert len(scripts) > 15
    for path in scripts:
        calls = {ast.unparse(n.func) for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(n, ast.Call)}
        assert ({"guard.add_arguments", "guard.start"} <= calls) == (path.stem not in NOT_BENCHMARKS), path
