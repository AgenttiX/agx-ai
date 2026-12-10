"""Tests of vllm-radeon-vii/vllm_serve_warm.py."""

import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest

SCRIPT = Path(__file__).parents[1] / "vllm-radeon-vii" / "vllm_serve_warm.py"


@pytest.fixture
def warm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The script as a module, with its cache in a temporary directory."""
    spec = importlib.util.spec_from_file_location("vllm_serve_warm", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(module, "BUILD_ID", tmp_path / "build-id")
    return module


def test_warm_up_only_once(warm: types.ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("model: a\n")
    warmed: list[list[str]] = []
    served: list[list[str]] = []
    monkeypatch.setattr(warm, "warm_up", lambda _config, args: warmed.append(args) or False)
    monkeypatch.setattr(os, "execvp", lambda _file, args: served.append(args))
    argv = ["--config", str(config), "--api-key", "secret", "--port", "8000", "--max-model-len", "1024"]
    monkeypatch.setattr(sys, "argv", ["vllm-serve-warm", *argv])
    warm.main()
    warm.main()
    # The first server gets neither the API key nor the port, and runs only once, also if it failed.
    assert warmed == [["--max-model-len", "1024"]]
    assert served == [["vllm", "serve", *argv]] * 2
    config.write_text("model: b\n")
    warm.main()
    warm.BUILD_ID.write_text("2")
    warm.main()
    assert len(warmed) == 3
