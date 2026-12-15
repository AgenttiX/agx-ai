"""Tests of agx_ai.utils.misc."""

import subprocess

import pytest

from agx_ai.utils import misc


def test_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert misc.run(["true"]) == 0
    assert capsys.readouterr().out == "+ true\n"
    assert misc.run(["false"], check=False, echo=False) == 1
    assert capsys.readouterr().out == ""
    with pytest.raises(subprocess.CalledProcessError):
        misc.run(["false"], echo=False)


def test_run_missing_program(capsys: pytest.CaptureFixture[str]) -> None:
    assert misc.run(["agx-no-such-program"], check=False, echo=False) == 127
    assert "agx-no-such-program not found" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError):
        misc.run(["agx-no-such-program"], echo=False)


def test_capture_and_gib() -> None:
    assert misc.capture(["printf", "a b"]) == "a b"
    assert misc.gib(1.5 * 2**30) == "1.5 GiB"
