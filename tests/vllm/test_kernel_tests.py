"""Tests of agx_ai.vllm.kernel_tests."""

import subprocess

import pytest

from agx_ai.vllm import kernel_tests


def test_main(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []

    def run(cmd: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        assert not check
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 5)

    monkeypatch.setattr(kernel_tests.subprocess, "run", run)
    assert kernel_tests.main([]) == 5
    assert commands[-1][-2:] == ["sh", kernel_tests.TESTS]
    assert kernel_tests.IMAGE in commands[-1]
    assert commands[-1][commands[-1].index("--gpus") + 1] == "all"
    kernel_tests.main(["--gpus", "none", "--image", "img", "tests/a.py", "--run-slow", "--", "-s", "-k", "x"])
    assert commands[-1][-6:] == ["sh", "tests/a.py", "--run-slow", "-s", "-k", "x"]
    assert "--gpus" not in commands[-1]
    assert "img" in commands[-1]
