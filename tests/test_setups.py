"""Tests of agx_ai.setups, agx_ai.utils.docker and the agx-ai command, with the Docker and root commands replaced."""

from __future__ import annotations

import grp
import os
from pathlib import Path
import subprocess

import pytest

from agx_ai import setups
from agx_ai.__main__ import main
from agx_ai.utils import docker, misc

FLASH_NEXT = setups.REPO_DIR / "vllm-rtx3090-flash-next"
HYPERQWEN = setups.REPO_DIR / "vllm-rtx3090-hyperqwen"
RTX3090 = setups.REPO_DIR / "vllm-rtx3090"
HYPERQWEN_QWEN4 = setups.REPO_DIR / "vllm-rtx3090-hyperqwen-qwen4"


def test_resolve_directory() -> None:
    assert setups.resolve_directory(None, host="agx-z2e-kubuntu") == HYPERQWEN_QWEN4
    assert setups.resolve_directory("vllm-rtx3090-hyperqwen", host="other") == HYPERQWEN
    assert setups.resolve_directory(str(HYPERQWEN)) == HYPERQWEN
    assert setups.resolve_directory(None, host="big-machine") == setups.REPO_DIR / "vllm-rtx-a4000-hyperqwen-qwen4"
    with pytest.raises(SystemExit):
        setups.resolve_directory(None, host="unknown-host")
    with pytest.raises(SystemExit):
        setups.resolve_directory("no-such-configuration")


def test_published_ports() -> None:
    config = {"services": {"a": {"ports": [{"published": "9931", "target": 8000}]}, "b": {"ports": None}, "c": {}}}
    assert docker.published_ports(config) == {"9931"}


def test_conflicting_containers(monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"name": "vllm-rtx3090-flash-next", "services": {"s": {"ports": [{"published": "9931"}]}}}
    containers = [
        docker.Container("vllm-flash-next", "vllm-rtx3090-flash-next", str(FLASH_NEXT), frozenset({"9931"})),
        docker.Container("llama-cpp-rtx3090", "llama-cpp-rtx3090", "/x", frozenset({"9931"})),
        docker.Container("radeon", "llama-cpp-radeon-vii", str(setups.REPO_DIR / "llama-cpp-radeon-vii"),
                      frozenset({"9932"})),
        docker.Container("other", "", "", frozenset({"8080"})),
        # Another RTX 3090 configuration on another port
        docker.Container("vllm-rtx3090", "vllm-rtx3090", str(setups.REPO_DIR / "vllm-rtx3090"), frozenset({"9999"})),
    ]
    names = [c.name for c in setups.conflicting_containers(FLASH_NEXT, config, containers)]
    assert names == ["llama-cpp-rtx3090", "radeon", "vllm-rtx3090"]
    # Only the port for a configuration without listed conflicts
    names = [c.name for c in setups.conflicting_containers(HYPERQWEN, {**config, "name": "x"}, containers)]
    assert names == ["vllm-flash-next", "llama-cpp-rtx3090"]
    # Qwen4 (another Compose file of vllm-rtx3090) stops Flash-Next's containers on other ports too (its Radeon VII
    # worker), and those of the other project in its own directory
    monkeypatch.setenv("COMPOSE_FILE", "docker-compose.qwen4.yml")
    worker = docker.Container("rvii-experts", "vllm-rtx3090-flash-next", str(FLASH_NEXT), frozenset())
    names = [c.name for c in setups.conflicting_containers(RTX3090, {**config, "name": "vllm-rtx3090-qwen4"},
                                                        [*containers, worker])]
    assert names == ["vllm-flash-next", "llama-cpp-rtx3090", "radeon", "vllm-rtx3090", "rvii-experts"]
    # The other models of vllm-rtx3090 stop Qwen4's services without a port, and leave the Radeon VII's servers
    monkeypatch.delenv("COMPOSE_FILE")
    vision = docker.Container("qwen4-rvii-vision", "vllm-rtx3090-qwen4", str(RTX3090), frozenset())
    names = [c.name for c in setups.conflicting_containers(RTX3090, {**config, "name": "vllm-rtx3090"}, [
        *containers, vision])]
    assert names == ["vllm-flash-next", "llama-cpp-rtx3090", "qwen4-rvii-vision"]


def test_big_machine_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The big machine is recognized by the hash of its hostname, which is not written in the repository."""
    monkeypatch.setattr(setups, "repo_alias", lambda host: "big-machine" if host == "hashed-host" else None)
    assert setups.default_directory("hashed-host") == "vllm-rtx-a4000-hyperqwen-qwen4"
    assert setups.default_directory("other-host") is None


def test_a4000_conflicts() -> None:
    """The configurations of the two RTX A4000 stop each other, also llama.cpp on another port."""
    qwen4 = setups.REPO_DIR / "vllm-rtx-a4000-hyperqwen-qwen4"
    config = {"name": "vllm-rtx-a4000-hyperqwen-qwen4", "services": {"s": {"ports": [{"published": "9932"}]}}}
    containers = [
        docker.Container("llama", "llama-cpp-rtx-a4000", str(setups.REPO_DIR / "llama-cpp-rtx-a4000"),
                         frozenset({"9931"})),
        docker.Container("vllm", "vllm-rtx-a4000", str(setups.REPO_DIR / "vllm-rtx-a4000"), frozenset({"9932"})),
        docker.Container("own", "vllm-rtx-a4000-hyperqwen-qwen4", str(qwen4), frozenset({"9932"})),
        docker.Container("rtx3090", "vllm-rtx3090", str(setups.REPO_DIR / "vllm-rtx3090"), frozenset({"9999"})),
    ]
    assert [c.name for c in setups.conflicting_containers(qwen4, config, containers)] == ["llama", "vllm"]


def test_t480_conflicts() -> None:
    """The embedding server of the MX150 and its LLM servers stop each other, although their ports differ."""
    embedding = setups.REPO_DIR / "vllm-t480-embedding"
    config = {"name": "vllm-t480-embedding", "services": {"s": {"ports": [{"published": "9933"}]}}}
    containers = [
        docker.Container("vllm", "vllm-t480", str(setups.REPO_DIR / "vllm-t480"), frozenset({"9931"})),
        docker.Container("other", "openvino-l14", str(setups.REPO_DIR / "openvino-l14"), frozenset({"9999"})),
    ]
    assert [c.name for c in setups.conflicting_containers(embedding, config, containers)] == ["vllm"]
    vllm = setups.REPO_DIR / "vllm-t480"
    containers = [docker.Container("emb", "vllm-t480-embedding", str(embedding), frozenset({"9933"}))]
    config = {"name": "vllm-t480", "services": {"s": {"ports": [{"published": "9931"}]}}}
    assert [c.name for c in setups.conflicting_containers(vllm, config, containers)] == ["emb"]


def test_no_hugepages_by_default() -> None:
    """The huge pages are disabled for all configurations, so that they start without root."""
    assert all(not setup.hugepages_1g for setup in setups.SETUPS.values())


class FakeHost:
    """Records the commands and simulates the huge pages of the host."""

    def __init__(self, available: int) -> None:
        self.available: int = available
        self.pages: int = 0
        self.commands: list[list[str]] = []
        self.envs: list[dict[str, str] | None] = []
        self.cwds: list[Path | None] = []
        self.writes: list[tuple[str, str]] = []

    def run(self, cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None,
            stdin: str | None = None, quiet: bool = False, check: bool = True, echo: bool = True) -> int:
        """Record a command (with the signature of misc.run)."""
        del stdin, quiet, check, echo
        self.cwds.append(cwd)
        self.commands.append(list(cmd))
        self.envs.append(env)
        return 0

    def write_root(self, path: Path, value: str) -> None:
        """Record a write, and reserve the huge pages that are available."""
        self.writes.append((path.name, value))
        if path.name == "nr_hugepages":
            self.pages = min(int(value), self.available)

    def hugepages(self) -> tuple[int, int]:
        """The reserved and free huge pages."""
        return self.pages, self.pages


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> FakeHost:
    fake = FakeHost(available=100)
    # The huge pages of Flash-Next as they were before they were disabled
    monkeypatch.setitem(setups.SETUPS, "vllm-rtx3090-flash-next", setups.Setup(
        hugepages_1g=56, hugepages_env="QWEN38_EXPERT_STORE_HUGETLB",
        conflicts=setups.SETUPS["vllm-rtx3090-flash-next"].conflicts))
    monkeypatch.setattr(misc, "run", fake.run)
    monkeypatch.setattr(misc, "write_root", fake.write_root)
    monkeypatch.setattr(setups, "hugepages", fake.hugepages)
    monkeypatch.setattr(docker, "compose_config", lambda *_: {"name": "p", "services": {}})
    monkeypatch.setattr(docker, "running_containers", list)
    # As run by an AI agent, so that the RAM is not defragmented (see test_compact_memory)
    monkeypatch.setenv("AI_AGENT", "test")
    return fake


def test_start_stop_hugepages(host: FakeHost) -> None:
    setups.start(FLASH_NEXT)
    assert host.pages == 56
    assert ("drop_caches", "3") in host.writes
    assert host.commands[0] == ["docker", "compose", "pull", "--ignore-buildable", "--ignore-pull-failures"]
    assert host.commands[-1] == ["docker", "compose", "up", "-d", "--remove-orphans"]
    assert host.cwds[-1] == FLASH_NEXT
    env = host.envs[-1]
    assert env is not None
    assert env["QWEN38_EXPERT_STORE_HUGETLB"] == "1G"
    setups.stop(FLASH_NEXT)
    assert host.commands[-1] == ["docker", "compose", "stop"]
    assert host.pages == 0


def test_start_not_enough_hugepages(host: FakeHost) -> None:
    host.available = 30
    setups.start(FLASH_NEXT)
    # The partial reservation is released, and the runtime uses transparent huge pages.
    assert host.pages == 0
    env = host.envs[-1]
    assert env is not None
    assert env["QWEN38_EXPERT_STORE_HUGETLB"] == "0"


def test_companions(host: FakeHost) -> None:
    """The embedding server is started after the default configuration of agx-z2e, and stopped before it."""
    embedding = setups.REPO_DIR / "vllm-radeon-vii-embedding"
    up = ["docker", "compose", "up", "-d", "--remove-orphans"]
    setups.start(HYPERQWEN_QWEN4, pull=False)
    assert list(zip(host.cwds, host.commands, strict=True)) == [(HYPERQWEN_QWEN4, up), (embedding, up)]
    host.cwds.clear()
    setups.stop(HYPERQWEN_QWEN4, stop_all=True)
    assert host.cwds == [embedding, HYPERQWEN_QWEN4]
    # Every companion exists, does not conflict with its configuration, and conflicts with the others on its GPU.
    for name, setup in setups.SETUPS.items():
        for companion in setup.companions:
            assert (setups.REPO_DIR / companion / "docker-compose.yml").is_file(), name
            assert companion not in setup.conflicts
    assert "vllm-radeon-vii-embedding" in setups.SETUPS["vllm-rtx3090/docker-compose.qwen4.yml"].conflicts


def test_companions_first(host: FakeHost) -> None:
    """The embedding pair is started before Mistral 5 Nano, in its RAM variant (COMPOSE_FILE), and stopped first.

    Mistral's experts take the part of the Radeon VII that the pair leaves.
    """
    nemochonk = setups.REPO_DIR / "vllm-rtx3090-mistral5"
    embedding = setups.REPO_DIR / "vllm-radeon-vii-embedding"
    up = ["docker", "compose", "up", "-d", "--remove-orphans"]
    setups.start(nemochonk, pull=False)
    assert list(zip(host.cwds, host.commands, strict=True)) == [(embedding, up), (nemochonk, up)]
    embedding_env, nemochonk_env = host.envs[-2:]
    assert embedding_env is not None
    assert nemochonk_env is not None
    assert embedding_env["COMPOSE_FILE"] == "docker-compose.yml:docker-compose.ram.yml"
    assert (embedding / "docker-compose.ram.yml").is_file()
    assert nemochonk_env.get("COMPOSE_FILE") == os.environ.get("COMPOSE_FILE")
    host.cwds.clear()
    setups.stop(nemochonk, stop_all=True)
    assert host.cwds == [embedding, nemochonk]


def test_stop_companion_kept(host: FakeHost) -> None:
    """On agx-z2e, the embedding pair on the Radeon VII stays running when Mistral 5 Nano is stopped, unless --all."""
    nemochonk = setups.REPO_DIR / "vllm-rtx3090-mistral5"
    embedding = setups.REPO_DIR / "vllm-radeon-vii-embedding"
    setups.stop(nemochonk, host="agx-z2e-kubuntu")
    assert host.cwds == [nemochonk]
    host.cwds.clear()
    setups.stop(nemochonk, stop_all=True, host="agx-z2e-kubuntu")
    assert host.cwds == [embedding, nemochonk]
    # A configuration of the Radeon VII that is named itself is stopped.
    host.cwds.clear()
    setups.stop(embedding, host="agx-z2e-kubuntu")
    assert host.cwds == [embedding]


def _z2e_containers() -> list[docker.Container]:
    """Running containers of agx-z2e: Mistral 5 Nano with its Radeon VII worker, the embedding pair, and others."""
    def container(name: str, directory: str) -> docker.Container:
        return docker.Container(name, directory, str(setups.REPO_DIR / directory), frozenset())
    return [
        container("vllm-rtx3090-mistral5", "vllm-rtx3090-mistral5"),
        container("nemochonk-rvii-experts", "vllm-rtx3090-mistral5"),
        container("vllm-radeon-vii-embedding", "vllm-radeon-vii-embedding"),
        container("vllm-radeon-vii-reranker", "vllm-radeon-vii-embedding"),
        container("llama-cpp-radeon-vii", "llama-cpp-radeon-vii"),
        docker.Container("open-webui", "open-webui", "/srv/open-webui", frozenset({"8080"})),
        docker.Container("plain", "", "", frozenset()),
        # A directory of the repository that is not a configuration
        docker.Container("misc", "agx_ai", str(setups.REPO_DIR / "agx_ai"), frozenset()),
    ]


def test_stop_all_configurations(host: FakeHost, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    """Without a directory, all configurations of the repository are stopped, on agx-z2e except the Radeon VII's."""
    monkeypatch.setattr(docker, "running_containers", _z2e_containers)
    setups.stop_all_configurations(host="agx-z2e-kubuntu")
    assert host.commands == [["docker", "stop", "vllm-rtx3090-mistral5", "nemochonk-rvii-experts"]]
    out = capsys.readouterr().out
    assert "Leaving llama-cpp-radeon-vii running" in out
    assert "Leaving vllm-radeon-vii-embedding running" in out
    host.commands.clear()
    setups.stop_all_configurations(stop_all=True, host="agx-z2e-kubuntu")
    assert host.commands == [["docker", "stop", "vllm-rtx3090-mistral5", "nemochonk-rvii-experts",
                              "vllm-radeon-vii-embedding", "vllm-radeon-vii-reranker", "llama-cpp-radeon-vii"]]
    # Other computers keep nothing running.
    host.commands.clear()
    setups.stop_all_configurations(host="other-host")
    assert len(host.commands) == 1
    assert len(host.commands[0]) == 2 + 5
    # Nothing to stop
    host.commands.clear()
    monkeypatch.setattr(docker, "running_containers", lambda: _z2e_containers()[2:])
    setups.stop_all_configurations(host="agx-z2e-kubuntu")
    assert host.commands == []
    assert "No configuration of this repository is running apart from those." in capsys.readouterr().out


def test_stop_all_command(host: FakeHost, monkeypatch: pytest.MonkeyPatch) -> None:
    """``agx-ai stop`` without a directory stops all configurations, also on a computer without a default one."""
    monkeypatch.setattr(docker, "running_containers", _z2e_containers)
    monkeypatch.setattr(setups.socket, "gethostname", lambda: "agx-z2e-kubuntu")
    main(["stop"])
    assert host.commands == [["docker", "stop", "vllm-rtx3090-mistral5", "nemochonk-rvii-experts"]]
    host.commands.clear()
    main(["stop", "--all"])
    assert host.commands[0][-1] == "llama-cpp-radeon-vii"
    host.commands.clear()
    main(["stop", "vllm-rtx3090-mistral5"])
    assert host.cwds[-1:] == [setups.REPO_DIR / "vllm-rtx3090-mistral5"]
    assert host.commands == [["docker", "compose", "stop"]]
    monkeypatch.setattr(setups.socket, "gethostname", lambda: "unknown-host")
    host.commands.clear()
    main(["stop"])
    assert host.commands[0][-1] == "llama-cpp-radeon-vii"


def test_kept_on_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    assert setups.kept_on_stop("agx-z2e-kubuntu") == (
        "llama-cpp-radeon-vii", "vllm-radeon-vii", "vllm-radeon-vii-embedding")
    monkeypatch.setattr(setups, "repo_alias", lambda host: "agx-z2e-kubuntu" if host == "hashed" else None)
    assert setups.kept_on_stop("hashed") == setups.kept_on_stop("agx-z2e-kubuntu")
    assert setups.kept_on_stop("other-host") == ()
    for name in setups.kept_on_stop("agx-z2e-kubuntu"):
        assert (setups.REPO_DIR / name / "docker-compose.yml").is_file()


def test_start_without_hugepages(host: FakeHost) -> None:
    main(["start", "vllm-rtx3090-flash-next", "--no-hugepages", "--no-pull", "--keep-orphans"])
    assert host.writes == []
    assert host.commands == [["docker", "compose", "up", "-d"]]
    env = host.envs[-1]
    assert env is not None
    assert env["QWEN38_EXPERT_STORE_HUGETLB"] == "0"
    main(["stop", "vllm-rtx3090-flash-next", "--keep-hugepages"])
    assert host.writes == []


def test_other_configuration(host: FakeHost, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker, "running_containers", lambda: [
        docker.Container("vllm-flash-next", "vllm-rtx3090-flash-next", str(FLASH_NEXT), frozenset({"9931"}))])
    monkeypatch.setattr(docker, "compose_config",
                        lambda *_: {"name": "vllm-rtx3090-hyperqwen",
                                   "services": {"vllm": {"ports": [{"published": "9931"}]}}})
    main(["start", "vllm-rtx3090-hyperqwen"])
    assert host.commands == [
        ["docker", "compose", "pull", "--ignore-buildable", "--ignore-pull-failures"],
        ["docker", "stop", "vllm-flash-next"],
        ["docker", "compose", "up", "-d", "--remove-orphans"],
    ]
    assert host.writes == []
    main(["stop", "vllm-rtx3090-hyperqwen"])
    assert host.writes == []


def test_failed_command(host: FakeHost, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(3, ["docker"])
    monkeypatch.setattr(misc, "run", fail)
    with pytest.raises(SystemExit) as info:
        main(["stop", "vllm-rtx3090-hyperqwen"])
    assert info.value.code == 3


def test_status(host: FakeHost, capsys: pytest.CaptureFixture[str]) -> None:
    host.pages = 56
    main(["status", "vllm-rtx3090-flash-next"])
    assert host.commands == [["docker", "compose", "ps", "-a"]]
    assert "56 reserved, 56 free (the configuration uses 56)" in capsys.readouterr().out


def test_running_containers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(misc, "capture", lambda *_args, **_kwargs: (
        "vllm-flash-next\tvllm-rtx3090-flash-next\t/repo/vllm-rtx3090-flash-next\t"
        "0.0.0.0:9931->8000/tcp, [::]:9931->8000/tcp\n"
        "plain\t\t\t\n"))
    assert docker.running_containers() == [
        docker.Container("vllm-flash-next", "vllm-rtx3090-flash-next", "/repo/vllm-rtx3090-flash-next",
                      frozenset({"9931"})),
        docker.Container("plain", "", "", frozenset()),
    ]


def test_served_models(tmp_path: Path) -> None:
    vllm_config = tmp_path / "config.yaml"
    vllm_config.write_text("model: org/Model-AWQ\nserved-model-name: org/Model\nrunner: pooling\nmax-num-seqs: 8\n")
    preset = tmp_path / "preset.ini"
    preset.write_text("version = 1\n\n[*]\nctx-size = 4096\nparallel = 2\n\n[org/Chat]\nhf = x ; comment\n"
                      "parallel = 4\n\n[org/Embed]\nembedding = 1\n")
    config = {"services": {
        "embedding": {"ports": [{"published": "9934", "target": 8000}],
                      "volumes": [{"type": "bind", "source": str(vllm_config), "target": setups.VLLM_CONFIG}]},
        "router": {"ports": [{"published": "9931", "target": 9931}],
                   "volumes": [{"type": "bind", "source": str(preset), "target": setups.LLAMA_CPP_PRESET}]},
        "hyperqwen": {"ports": [{"published": "9932", "target": 8000}], "entrypoint": ["/bin/sh", "-c", "serve"],
                      "environment": {"EXTRA_ARGS": "--tensor-parallel-size 2 --served-model-name org/Hyper",
                                      "SEQS": "6"}},
        "unpublished": {"command": ["--served-model-name", "org/Hidden"]},
    }}
    assert setups.served_models(config) == [
        setups.Model("org/Model", 9934, True, "embedding", 8),
        setups.Model("org/Chat", 9931, False, "router", 4),
        setups.Model("org/Embed", 9931, True, "router", 2),
        setups.Model("org/Hyper", 9932, False, "hyperqwen", 6),
    ]
    # A reranker is neither a chat nor an embedding model.
    vllm_config.write_text("model: org/Reranker\nrunner: pooling\n"
                           'hf-overrides: {"architectures": ["Qwen3VLForSequenceClassification"]}\n')
    assert setups.served_models({"services": {"reranker": config["services"]["embedding"]}}) == [
        setups.Model("org/Reranker", 9934, False, "reranker", None, reranker=True)]
    assert setups.Model("m", 9932, False, "s").url() == "http://localhost:9932/v1"
    assert setups.Model("m", 9932, False, "s").url("example.org") == "http://example.org:9932/v1"


def test_conflicts_of_a_clone_elsewhere(tmp_path: Path) -> None:
    directory = tmp_path / "vllm-rtx-a4000"
    config = {"name": "vllm-rtx-a4000", "services": {}}
    llama = docker.Container("llama", "llama-cpp-rtx-a4000", str(tmp_path / "llama-cpp-rtx-a4000"), frozenset())
    assert setups.conflicting_containers(directory, config, [llama]) == [llama]


def test_max_num_seqs_in_arguments() -> None:
    config = {"services": {"s": {"ports": [{"published": "9932"}],
                                 "command": ["--served-model-name", "org/M", "--max-num-seqs", "12"]}}}
    assert setups.served_models(config) == [setups.Model("org/M", 9932, False, "s", 12)]


@pytest.mark.parametrize(("agent", "sudo", "compacts"), [(None, True, True), ("claude", True, False),
                                                       ("", True, True), (None, False, False)])
def test_compact_memory(host: FakeHost, monkeypatch: pytest.MonkeyPatch,
                        agent: str | None, sudo: bool, compacts: bool) -> None:
    """The RAM is defragmented once, after the conflicts are stopped, if a person in the group sudo starts."""
    if agent is None:
        monkeypatch.delenv("AI_AGENT")
    else:
        monkeypatch.setenv("AI_AGENT", agent)
    monkeypatch.setattr(setups, "in_sudo_group", lambda: sudo)
    compact = ["sudo", "sysctl", "vm.compact_memory=1"]
    up = ["docker", "compose", "up", "-d", "--remove-orphans"]
    setups.start(HYPERQWEN_QWEN4, pull=False)
    assert host.commands == ([compact] if compacts else []) + [up, up]
    host.commands.clear()
    main(["start", "vllm-rtx3090-hyperqwen", "--no-pull", "--no-compact-memory"])
    assert host.commands == [up]
    host.commands.clear()
    if compacts:
        main(["compact"])
    else:
        with pytest.raises(SystemExit, match="not defragmented"):
            main(["compact"])
    assert host.commands == ([compact] if compacts else [])


def test_compact_memory_failure(host: FakeHost, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed sudo (e.g. a wrong password) does not stop the start, but fails the compact command."""
    monkeypatch.delenv("AI_AGENT")
    monkeypatch.setattr(setups, "in_sudo_group", lambda: True)

    def run(cmd: list[str], **kwargs: object) -> int:
        host.run(cmd)
        if cmd[0] == "sudo":
            assert kwargs.get("check") is False
            return 1
        return 0
    monkeypatch.setattr(misc, "run", run)
    setups.start(HYPERQWEN, pull=False)
    assert host.commands[-1] == ["docker", "compose", "up", "-d", "--remove-orphans"]
    with pytest.raises(SystemExit, match="not defragmented"):
        main(["compact"])


def test_in_sudo_group(monkeypatch: pytest.MonkeyPatch) -> None:
    def getgrnam(name: str) -> grp.struct_group:
        if name != "sudo":
            raise KeyError(name)
        return grp.struct_group(("sudo", "x", 27, []))
    monkeypatch.setattr(grp, "getgrnam", getgrnam)
    monkeypatch.setattr(os, "getgid", lambda: 1000)
    monkeypatch.setattr(os, "getgroups", lambda: [1000, 27])
    assert setups.in_sudo_group()
    monkeypatch.setattr(os, "getgroups", lambda: [1000])
    assert not setups.in_sudo_group()
    monkeypatch.setattr(grp, "getgrnam", lambda name: (_ for _ in ()).throw(KeyError(name)))
    assert not setups.in_sudo_group()
