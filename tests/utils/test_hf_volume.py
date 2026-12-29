"""Tests of agx_ai.utils.hf_volume."""

from pathlib import Path
import shutil
import subprocess

import pytest

from agx_ai.utils import hf_volume

COMMIT: str = "0123456789abcdef"
SNAPSHOT: str = f"models--owner--name/snapshots/{COMMIT}"


@pytest.fixture
def hub(tmp_path: Path) -> Path:
    """A Hugging Face cache with one model."""
    (tmp_path / SNAPSHOT / "sub").mkdir(parents=True)
    (tmp_path / SNAPSHOT / "config.json").write_text("{}")
    (tmp_path / SNAPSHOT / "sub" / "a file.txt").write_text("a")
    (tmp_path / "models--owner--name" / "refs").mkdir()
    (tmp_path / "models--owner--name" / "refs" / "main").write_text(COMMIT)
    return tmp_path


def test_plan_cache_layout(hub: Path) -> None:
    assert hf_volume.plan("owner/name", None, hub) == hf_volume.Copy(
        hub, SNAPSHOT, SNAPSHOT, COMMIT, "models--owner--name/refs/main")


def test_plan_name(hub: Path) -> None:
    assert hf_volume.plan("owner/name", "flat", hub) == hf_volume.Copy(hub, SNAPSHOT, "flat")


def test_plan_directory(hub: Path) -> None:
    directory = hub / SNAPSHOT / "sub"
    assert hf_volume.plan(str(directory), None, hub) == hf_volume.Copy(directory.parent.resolve(), "sub", "sub")


def test_plan_missing(hub: Path) -> None:
    with pytest.raises(FileNotFoundError, match="neither"):
        hf_volume.plan("owner/other", None, hub)
    shutil.rmtree(hub / SNAPSHOT)
    with pytest.raises(FileNotFoundError, match="snapshot"):
        hf_volume.plan("owner/name", None, hub)


def test_hub_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert hf_volume.hub_dir() == tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    assert hf_volume.hub_dir() == tmp_path / "cache"


def test_docker_command(hub: Path) -> None:
    cmd = hf_volume.docker_command(hf_volume.plan("owner/name", None, hub), "vol")
    assert f"{hub}:/src:ro" in cmd
    assert "vol:/dst" in cmd
    assert cmd[-4:] == [SNAPSHOT, SNAPSHOT, COMMIT, "models--owner--name/refs/main"]


@pytest.mark.skipif(shutil.which("sh") is None or not Path("/bin/sh").exists(), reason="needs a POSIX shell")
def test_script(hub: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    dst = tmp_path_factory.mktemp("volume")
    script = hf_volume.SCRIPT.replace("/src/", f"{hub}/").replace("/dst/", f"{dst}/")
    cmd = ["sh", "-c", script, "sh", SNAPSHOT, SNAPSHOT, COMMIT, "models--owner--name/refs/main"]
    subprocess.run(cmd, check=True)
    assert (dst / SNAPSHOT / "sub" / "a file.txt").read_text() == "a"
    assert (dst / "models--owner--name" / "refs" / "main").read_text() == COMMIT
    assert not (dst / f"{SNAPSHOT}.partial").exists()
    # A model that is already in the volume is not overwritten.
    assert subprocess.run(cmd, check=False, capture_output=True).returncode == 3
