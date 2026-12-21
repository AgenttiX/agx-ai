"""Tests of agx_ai.utils.packages and the NVIDIA profiling check of agx_ai.utils.info."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from agx_ai.utils import info, packages


def test_required_packages() -> None:
    assert packages.required_packages(nvidia=False) == packages.PACKAGES
    assert "nsight-compute-*" in packages.required_packages(nvidia=True)
    assert "cuda-sanitizer-*" in packages.required_packages(nvidia=True)


def test_install_name(monkeypatch: pytest.MonkeyPatch) -> None:
    names = "nsight-compute-2025.4.1\nnsight-compute-2026.2.1\nnsight-compute-target\nnsight-compute-2026.10.0\n"

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, stdout=names)

    monkeypatch.setattr(packages.subprocess, "run", fake_run)
    assert packages.install_name("gdb") == "gdb"
    assert packages.install_name("nsight-compute-*") == "nsight-compute-2026.10.0"
    names = ""
    assert packages.install_name("nsight-compute-*") == "nsight-compute-*"


def test_package_advice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packages, "install_name", lambda p: "cuda-sanitizer-13-3" if p.endswith("*") else p)
    assert packages.package_advice([], None) == []
    user = packages.package_advice(["gdb", "cuda-sanitizer-*"], None)
    assert len(user) == 1
    assert "`sudo apt install gdb cuda-sanitizer-13-3`" in user[0]
    agent = packages.package_advice(["gdb"], "claude-code")
    assert len(agent) == 1
    assert "Tell the user" in agent[0]


def test_is_installed_unknown_package() -> None:
    if not packages.has_dpkg():
        pytest.skip("no dpkg-query")
    assert not packages.is_installed("agx-no-such-package")


def test_nvidia_profiling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    params = tmp_path / "params"
    params.write_text("ResmanDebugLevel: 4294967295\nRmProfilingAdminOnly: 1\nEnableMSI: 1\n")
    monkeypatch.setattr(info, "NVIDIA_PARAMS", params)
    assert info.nvidia_profiling_admin_only() == 1
    assert info.nvidia_profiling_advice(0, None) == []
    assert info.nvidia_profiling_advice(None, None) == []
    assert info.NVIDIA_PROFILING_COMMAND in info.nvidia_profiling_advice(1, None)[0]
    assert "ask the user" in info.nvidia_profiling_advice(1, "claude-code")[0]
    monkeypatch.setattr(info, "NVIDIA_PARAMS", tmp_path / "missing")
    assert info.nvidia_profiling_admin_only() is None


def test_installed_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    out = ("ii \tnsight-compute-2026.2.1\t2026.2.1.5-1\nrc \tnsight-compute-2025.1.0\t2025.1.0.1-1\n"
           "ii \tnsight-compute-2025.4.1\t2025.4.1.3-1\n")

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, stdout=out)

    monkeypatch.setattr(packages.subprocess, "run", fake_run)
    assert packages.installed_versions("nsight-compute-*") == [
        ("nsight-compute-2025.4.1", "2025.4.1.3-1"), ("nsight-compute-2026.2.1", "2026.2.1.5-1")]
    assert packages.is_installed("nsight-compute-*")
    out = "un \tgdb\t\n"
    assert packages.installed_versions("gdb") == []
    assert not packages.is_installed("gdb")
    # A held package is installed.
    out = "hi \tcuda-sanitizer-13-5\t13.5.76-1\n"
    assert packages.installed_versions("cuda-sanitizer-*") == [("cuda-sanitizer-13-5", "13.5.76-1")]


def test_alternatives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packages, "installed_versions", lambda p: [(p, "1.0")] if p == "linux-tools-7.0.0-1" else [])
    assert packages.is_installed("linux-perf|linux-tools-7.0.0-1")
    assert not packages.is_installed("linux-perf|linux-tools-6.8.0-1")
    assert packages.PERF_PACKAGE.startswith("linux-perf|linux-tools-")

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        command = args[0]
        assert isinstance(command, list)
        out = "linux-tools-7.0.0-1\n" if command[-1].startswith("linux-tools") else ""
        return subprocess.CompletedProcess([], 0, stdout=out)

    monkeypatch.setattr(packages.subprocess, "run", fake_run)
    assert packages.install_name("linux-perf|linux-tools-7.0.0-1") == "linux-tools-7.0.0-1"
    assert packages.install_name("linux-perf|linux-tools-6.8.0-1") == "linux-perf"


def test_check_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packages, "has_dpkg", lambda: True)
    monkeypatch.setattr(packages, "has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(packages, "installed_versions",
                        lambda p: [] if p in ("gdb", "cuda-sanitizer-*") else [(p.rstrip("*") + "1", "1.0")])
    installed, missing = packages.check_packages()
    assert missing == ["gdb", "cuda-sanitizer-*"]
    assert "bpftrace1 1.0" in installed
    assert "nsight-compute-1 1.0" in installed
