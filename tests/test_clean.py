"""Tests of agx_ai.utils.clean (no Docker or sudo: the commands are recorded)."""

from collections.abc import Sequence
from pathlib import Path

from agx_ai.utils import clean


def _dumps(tmp_path: Path) -> Path:
    for name, size in (
        ("core.llama-server.0.abc.1.1796685397000000.zst", 30),
        ("core.VLLM::Worker.0.abc.2.1795926015000000.zst", 20),
        ("core.steamwebhelper.1000.abc.3.1795982009000000.zst", 10),
    ):
        (tmp_path / name).write_bytes(b"x" * size)
    return tmp_path


def test_coredumps_selects_llm_servers_largest_first(tmp_path: Path) -> None:
    names = [p.name for p in clean.coredumps(_dumps(tmp_path))]
    assert names == ["core.llama-server.0.abc.1.1796685397000000.zst", "core.VLLM::Worker.0.abc.2.1795926015000000.zst"]
    assert clean.coredumps(tmp_path / "missing") == []


def test_clean_runs_docker_and_sudo_rm(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []
    code = clean.clean(runner=lambda cmd: calls.append(cmd) or 0, coredump_dir=_dumps(tmp_path), hf_cache=tmp_path)
    assert code == 0
    assert list(calls[0]) == ["docker", "builder", "prune", "--all", "--force"]
    assert list(calls[1]) == ["docker", "image", "prune", "--force"]
    assert list(calls[2][:4]) == ["sudo", "rm", "-f", "--"]
    assert sorted(Path(p).name for p in calls[2][4:]) == sorted(p.name for p in clean.coredumps(tmp_path))


def test_clean_dry_run_and_failures(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []
    record = lambda cmd: calls.append(cmd) or 0  # noqa: E731
    assert clean.clean(dry_run=True, runner=record, coredump_dir=_dumps(tmp_path), hf_cache=tmp_path) == 0
    assert calls == []
    assert clean.clean(dumps=False, runner=lambda _cmd: 1, coredump_dir=tmp_path, hf_cache=tmp_path) == 1
    # Without core dumps, sudo is not run.
    calls.clear()
    assert clean.clean(docker=False, runner=record, coredump_dir=tmp_path / "x", hf_cache=tmp_path) == 0
    assert calls == []


def test_incomplete_downloads(tmp_path: Path) -> None:
    blobs = tmp_path / "models--org--name" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc.incomplete").write_bytes(b"x" * 5)
    (blobs / "def").write_bytes(b"x" * 5)
    assert [p.name for p in clean.incomplete_downloads(tmp_path)] == ["abc.incomplete"]
    clean.clean(docker=False, dumps=False, hf_cache=tmp_path, runner=lambda _cmd: 0)
    assert not (blobs / "abc.incomplete").exists()
    assert (blobs / "def").exists()
