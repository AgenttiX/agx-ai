"""Tests of agx_ai.benchmark.docker and agx_ai.info."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from agx_ai import info
from agx_ai.__main__ import main
from agx_ai.benchmark import RESULTS_DIR, docker
from agx_ai.info import hostname


def test_matching_lines() -> None:
    log = "start\nERROR one\nok\nCUDA out of memory\nException two\n"
    assert docker.matching_lines(log, ("error", "exception")) == ["ERROR one", "Exception two"]
    assert docker.matching_lines(log, ("error", "out of memory", "exception"), 2) == [
        "CUDA out of memory", "Exception two"]
    assert docker.matching_lines(log, ("missing",)) == []


def test_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker, "is_running", lambda _: True)
    states = iter([None, None, True])
    assert docker.wait("x", lambda: next(states), timeout=10, interval=0)
    assert not docker.wait("x", lambda: False, timeout=10, interval=0)
    assert not docker.wait("x", lambda: None, timeout=0.01, interval=0)
    # The container stopped
    monkeypatch.setattr(docker, "is_running", lambda _: False)
    assert not docker.wait("x", lambda: None, timeout=10, interval=0)


def test_results_dir() -> None:
    assert RESULTS_DIR == hostname.REPO_DIR / "benchmark" / "results"
    assert RESULTS_DIR.is_dir()


def test_repo_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    # A hostname that is not gitignored in benchmark/results/
    monkeypatch.setattr(hostname.socket, "gethostname", lambda: "agx-unit-test")
    assert hostname.repo_hostname() == "agx-unit-test"
    # A hostname that is gitignored (see .gitignore)
    monkeypatch.setattr(hostname.socket, "gethostname", lambda: "dx2-unit-test")
    assert hostname.repo_hostname() is None


def test_repo_hostname_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(hostname.subprocess, "run", no_git)
    monkeypatch.setattr(hostname.socket, "gethostname", lambda: "agx-unit-test")
    assert hostname.repo_hostname() is None


def test_hostname_module() -> None:
    out = subprocess.run([sys.executable, "-m", "agx_ai.info.hostname"], capture_output=True, text=True, check=True,
                         cwd=hostname.REPO_DIR).stdout.strip()
    assert out == (hostname.repo_hostname() or "censored")


def test_engine_is_docker_or_podman() -> None:
    assert docker.ENGINE in ("docker", "podman") or os.environ.get("LLAMA_BENCH_ENGINE") == docker.ENGINE


def test_perf_advice() -> None:
    assert info.perf_advice(None, None) == []
    assert info.perf_advice(0, "agent") == []
    assert info.perf_advice(-1, None) == []
    assert len(info.perf_advice(1, None)) == 1
    user = info.perf_advice(2, None)
    assert len(user) == 1
    assert info.PERF_COMMAND in user[0]
    assert "AI agent" not in user[0]
    agent = info.perf_advice(4, "claude-code")
    assert len(agent) == 1
    assert info.PERF_COMMAND in agent[0]
    assert "ask the user" in agent[0]


def test_xe_profiling_advice() -> None:
    assert info.xe_profiling_advice(None, None) == []
    assert info.xe_profiling_advice(0, "agent") == []
    user = info.xe_profiling_advice(1, None)
    assert len(user) == 1
    assert info.XE_PROFILING_COMMAND in user[0]
    assert "AI agent" not in user[0]
    agent = info.xe_profiling_advice(1, "claude-code")
    assert len(agent) == 1
    assert info.XE_PROFILING_COMMAND in agent[0]
    assert "ask the user" in agent[0]


def test_info_command(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(info, "perf_event_paranoid", lambda: 2)
    monkeypatch.setattr(info, "xe_observation_paranoid", lambda: 1)
    monkeypatch.delenv("AI_AGENT", raising=False)
    main(["info"])
    out = capsys.readouterr().out
    for label in ("Hostname:", "Repository hostname:", "Default configuration:", "OS:", "Kernel:"):
        assert label in out
    assert (hostname.repo_hostname() or "censored") in out
    assert info.PERF_COMMAND in out
    assert info.XE_PROFILING_COMMAND in out


def test_ram_modules() -> None:
    assert info.ram_modules({}) is None
    props = {
        "MEMORY_DEVICE_0_SIZE": str(16 * 1024**3), "MEMORY_DEVICE_0_TYPE": "DDR4",
        "MEMORY_DEVICE_0_SPEED_MTS": "3200", "MEMORY_DEVICE_0_CONFIGURED_SPEED_MTS": "2666",
        "MEMORY_DEVICE_1_SIZE": str(16 * 1024**3), "MEMORY_DEVICE_1_TYPE": "DDR4",
        "MEMORY_DEVICE_1_SPEED_MTS": "3200", "MEMORY_DEVICE_1_CONFIGURED_SPEED_MTS": "2666",
        "MEMORY_DEVICE_2_SIZE": str(32 * 1024**3), "MEMORY_DEVICE_2_TYPE": "DDR5",
        "MEMORY_DEVICE_2_SPEED_MTS": "5600",
        # An empty slot
        "MEMORY_DEVICE_3_SIZE": "0",
    }
    assert info.ram_modules(props) == "1 x 32 GiB DDR5, 5600 MT/s; 2 x 16 GiB DDR4, 2666 MT/s (rated 3200 MT/s)"
