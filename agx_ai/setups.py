"""Start, stop and show the status of the Docker Compose configurations of this repository.

A configuration is a directory of the repository with a ``docker-compose.yml``, e.g. ``vllm-rtx3090-hyperqwen``; the
default depends on the computer (agx-z2e: ``vllm-rtx3090-hyperqwen-qwen4``, agx-t480: ``vllm-t480``, the big
machine: ``vllm-rtx-a4000-hyperqwen-qwen4``, whose ``.env`` selects its ``tp2-embedding`` variant).
Another Compose file of the directory is selected as with ``docker compose``, with the environment variable
``COMPOSE_FILE``, e.g. ``COMPOSE_FILE=docker-compose.qwen4.yml`` for Qwen4 in ``vllm-rtx3090``.

``start`` pulls the latest images, stops the running containers of other configurations that publish the same
host ports (only one model fits on a GPU at a time) and those that the configuration lists as conflicts (e.g. the
other RTX 3090 and the Radeon VII configurations for Qwen4 and Flash-Next), defragments the RAM (see
:func:`compact_memory`), and then runs ``docker compose up -d --remove-orphans``.
A configuration can also reserve 1 GiB huge pages before the start (needs sudo) and tell the
runtime to use them, and ``stop`` gives them back after stopping the containers; this is disabled for all
configurations, so that they start without root (Flash-Next's expert arena uses transparent huge pages instead, see
``vllm-rtx3090-flash-next/HOST_TUNING.md``). A configuration can have companions, which are started and stopped with it
(for ``vllm-rtx3090-hyperqwen-qwen4`` and ``vllm-rtx3090-muse-glimmer`` the embedding model and the reranker of
``vllm-radeon-vii-embedding``; for
``vllm-rtx3090-mistral5`` the same pair in its variant with the weights in RAM, started first).

``stop`` without a directory stops the running containers of all configurations of this repository on this computer,
except those that the computer keeps running (:data:`KEEP_ON_STOP`: on agx-z2e the configurations of the Radeon VII,
i.e. the embedding model and the reranker that other services use, and its LLM servers; the expert workers that the
RTX 3090 configurations run on the Radeon VII are stopped with them). ``--all`` stops those too, and it also applies to
the companions when a directory is given: ``stop vllm-rtx3090-mistral5`` leaves the embedding pair running, while a
configuration that is named itself is always stopped.

``models`` lists the models that a configuration serves through an OpenAI-compatible API, with their host ports, as
the configuration is set in its ``.env``. They are read from the resolved Compose configuration and the files that it
mounts: the ``served-model-name`` (else ``model``) of a vLLM YAML configuration mounted at ``/etc/vllm/config.yaml``
(``runner: pooling`` marks an embedding model, or a reranker if ``hf-overrides`` sets a ``SequenceClassification``
architecture), the sections of a llama.cpp preset mounted at
``/etc/llama.cpp/preset.ini`` (``embedding = 1`` marks an embedding model), or else the ``--served-model-name`` in the
entrypoint, the command or the environment of the service (e.g. HyperQwen's ``EXTRA_ARGS``). The most requests that
a server processes at once are read from the same places: ``max-num-seqs`` of the YAML, ``parallel`` of the preset
(or of its ``[*]`` section), ``--max-num-seqs`` or ``--parallel`` in the arguments, or else ``SEQS`` of HyperQwen's
Qwen4 launcher.
"""

import configparser
from dataclasses import dataclass, field
import grp
import os
from pathlib import Path
import re
import socket
import sys

import yaml

from agx_ai.utils import docker, misc
from agx_ai.utils.docker import Container
from agx_ai.utils.hostname import repo_alias

REPO_DIR: Path = Path(__file__).resolve().parent.parent
HUGEPAGES_1G_DIR: Path = Path("/sys/kernel/mm/hugepages/hugepages-1048576kB")
#: The mount points of the configuration files of vLLM and of the llama.cpp router in the containers
VLLM_CONFIG: str = "/etc/vllm/config.yaml"
LLAMA_CPP_PRESET: str = "/etc/llama.cpp/preset.ini"
_SERVED_MODEL_NAME_RE = re.compile(r"--served-model-name[ =]+[\"']?([^\s\"']+)")
_POOLING_RE = re.compile(r"--(?:runner[ =]+pooling|task[ =]+embed|convert[ =]+embed)\b")
_MAX_NUM_SEQS_RE = re.compile(r"(?:--max-num-seqs|--parallel|-np)[ =]+(\d+)\b")
#: The environment variables of launchers that set vLLM's max-num-seqs (HyperQwen's qwen4/serve.sh)
MAX_NUM_SEQS_ENV: tuple[str, ...] = ("SEQS",)


@dataclass(frozen=True, slots=True)
class Model:
    """A model that a configuration serves through an OpenAI-compatible API."""

    #: The model id of the API (``GET /v1/models``)
    name: str
    #: The host port of the server
    port: int
    #: Whether this is an embedding model (else a chat model, or a reranker if :attr:`reranker` is set)
    embedding: bool
    #: The Compose service of the server
    service: str
    #: The most requests that the server processes at once (vLLM's max-num-seqs, llama.cpp's parallel), if configured
    max_num_seqs: int | None = None
    #: Whether this is a reranker (vLLM's ``/rerank``), which is neither a chat nor an embedding model
    reranker: bool = False

    def url(self, host: str = "localhost") -> str:
        """The OpenAI-compatible base URL of the server on a host."""
        return f"http://{host}:{self.port}/v1"


@dataclass(frozen=True, slots=True)
class Setup:
    """What a configuration needs beyond ``docker compose up -d``."""

    #: The number of 1 GiB huge pages to reserve before the start and to release after the stop
    hugepages_1g: int = 0
    #: The environment variable that is set to "1G" when the huge pages are reserved and to "0" otherwise
    #: (interpolated in the compose file)
    hugepages_env: str = ""
    #: The configuration directories whose running containers are stopped before the start, in addition to those
    #: that publish the same host ports
    conflicts: tuple[str, ...] = ()
    #: The configuration directories that are started after this one and stopped with it, e.g. an embedding server on
    #: another GPU
    companions: tuple[str, ...] = ()
    #: Environment variables for the ``docker compose`` of the companions, e.g. ``COMPOSE_FILE`` for a variant of theirs
    companion_env: dict[str, str] = field(default_factory=dict)
    #: Whether the companions are started before this configuration instead of after it, e.g. when this one takes the
    #: VRAM that they leave
    companions_first: bool = False


#: The configurations of the RTX 3090 and the Radeon VII of agx-z2e (also those on other ports): the expert workers
#: of Qwen4 and Flash-Next need the whole Radeon VII.
_Z2E_GPU_DIRS: tuple[str, ...] = (
    "llama-cpp-rtx3090", "vllm-rtx3090", "vllm-rtx3090-hyperqwen", "vllm-rtx3090-hyperqwen-qwen4",
    "vllm-rtx3090-flash-next", "vllm-rtx3090-mistral5", "vllm-rtx3090-muse-glimmer",
    "llama-cpp-radeon-vii", "vllm-radeon-vii", "vllm-radeon-vii-embedding",
)

#: The configurations of the Radeon VII of agx-z2e that run on it alone (the expert workers of the RTX 3090
#: configurations are services of those configurations)
_Z2E_RADEON_VII_DIRS: tuple[str, ...] = ("llama-cpp-radeon-vii", "vllm-radeon-vii", "vllm-radeon-vii-embedding")

#: The configurations of the two RTX A4000 of the big machine (also those on other ports)
_A4000_GPU_DIRS: tuple[str, ...] = (
    "llama-cpp-rtx-a4000", "vllm-rtx-a4000", "vllm-rtx-a4000-hyperqwen-qwen4", "vllm-rtx-a4000-mistral5",
)

#: The configurations of the MX150 (2 GB) of the T480: the embedding server is on another port than the LLMs, but only
#: one of them fits on the GPU.
_T480_GPU_DIRS: tuple[str, ...] = ("llama-cpp-t480", "vllm-t480", "vllm-t480-embedding")

SETUPS: dict[str, Setup] = {
    **{d: Setup(conflicts=tuple(o for o in _A4000_GPU_DIRS if o != d)) for d in _A4000_GPU_DIRS},
    **{d: Setup(conflicts=tuple(o for o in _T480_GPU_DIRS if o != d)) for d in _T480_GPU_DIRS},
    # Qwen4 in the same directory is a Compose project of its own (docker-compose.qwen4.yml). Each of the two stops all
    # services of the other, also Qwen4's on the Radeon VII, which publish no port.
    "vllm-rtx3090": Setup(conflicts=("vllm-rtx3090",)),
    "vllm-rtx3090/docker-compose.qwen4.yml": Setup(conflicts=_Z2E_GPU_DIRS),
    # ~43 GiB of pinned RAM, so the expert workers of the others on the Radeon VII are stopped too. The
    # Radeon VII has room for the embedding model and the reranker next to the experts of 5 layers.
    "vllm-rtx3090-hyperqwen-qwen4": Setup(
        conflicts=tuple(d for d in _Z2E_GPU_DIRS
                        if d not in ("vllm-rtx3090-hyperqwen-qwen4", "vllm-radeon-vii-embedding")),
        companions=("vllm-radeon-vii-embedding",),
    ),
    # The whole Radeon VII
    "llama-cpp-radeon-vii": Setup(conflicts=("vllm-radeon-vii-embedding", "vllm-rtx3090-hyperqwen-qwen4")),
    "vllm-radeon-vii": Setup(conflicts=("vllm-radeon-vii-embedding", "vllm-rtx3090-hyperqwen-qwen4")),
    # Mistral 5 Nano: its experts' worker takes the Radeon VII next to the embedding model and the reranker with their
    # weights in RAM (docker-compose.ram.yml of vllm-radeon-vii-embedding, ~2.8 GiB), which are started (or switched to
    # that variant) first.
    "vllm-rtx3090-mistral5": Setup(
        conflicts=tuple(d for d in _Z2E_GPU_DIRS if d not in ("vllm-rtx3090-mistral5", "vllm-radeon-vii-embedding")),
        companions=("vllm-radeon-vii-embedding",),
        companion_env={"COMPOSE_FILE": "docker-compose.yml:docker-compose.ram.yml"},
        companions_first=True,
    ),
    # Muse Glimmer 1.5 leaves the Radeon VII to the embedding model and the reranker.
    "vllm-rtx3090-muse-glimmer": Setup(
        conflicts=tuple(d for d in _Z2E_GPU_DIRS
                        if d not in ("vllm-rtx3090-muse-glimmer", "vllm-radeon-vii-embedding")),
        companions=("vllm-radeon-vii-embedding",),
    ),
    "vllm-rtx3090-flash-next": Setup(
        # The 1 GiB huge pages of the arena of the cold experts (55.3 GiB, i.e. 56 pages) need root, so they are
        # disabled: the arena uses transparent huge pages. To reserve them again, uncomment these two lines.
        # hugepages_1g=56,
        # hugepages_env="QWEN38_EXPERT_STORE_HUGETLB",
        conflicts=tuple(d for d in _Z2E_GPU_DIRS if d != "vllm-rtx3090-flash-next"),
    ),
}
#: The default configuration directory of each computer (by its hostname, or by its name in the repository for the
#: computers whose hostname is not written here)
DEFAULT_DIRS: dict[str, str] = {
    "agx-t480-kubuntu": "vllm-t480",
    "agx-z2e-kubuntu": "vllm-rtx3090-hyperqwen-qwen4",
    "big-machine": "vllm-rtx-a4000-hyperqwen-qwen4",
}

#: The configuration directories that ``stop`` leaves running unless ``--all`` is given, per computer (by its hostname,
#: or by its name in the repository)
KEEP_ON_STOP: dict[str, tuple[str, ...]] = {
    "agx-z2e-kubuntu": _Z2E_RADEON_VII_DIRS,
}


def kept_on_stop(host: str | None = None) -> tuple[str, ...]:
    """The directories that ``stop`` leaves running without ``--all`` on a computer (default: this one)."""
    host = host or socket.gethostname()
    return KEEP_ON_STOP.get(host) or KEEP_ON_STOP.get(repo_alias(host) or "") or ()


def default_directory(host: str | None = None) -> str | None:
    """The name of the default configuration directory of a computer (default: this one), or None."""
    host = host or socket.gethostname()
    return DEFAULT_DIRS.get(host) or DEFAULT_DIRS.get(repo_alias(host) or "")


def resolve_directory(name: str | None, host: str | None = None) -> Path:
    """The configuration directory for a name (relative to the repository or a path), or the computer's default."""
    if name is None:
        name = default_directory(host)
        if name is None:
            raise SystemExit(f"No default configuration for this computer ({host or socket.gethostname()}): "
                             "give a directory.")
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = REPO_DIR / name
    path = path.resolve()
    if not (path / "docker-compose.yml").is_file():
        raise SystemExit(f"{path} has no docker-compose.yml.")
    return path


def setup_of(directory: Path) -> Setup:
    """The extra settings of a configuration directory, or of its Compose file in ``COMPOSE_FILE`` if it has its own."""
    variant = SETUPS.get(f"{directory.name}/{os.environ.get('COMPOSE_FILE', '')}")
    return variant or SETUPS.get(directory.name, Setup())


def companions_of(directory: Path) -> list[Path]:
    """The configuration directories that are started and stopped with this one (its siblings)."""
    return [directory.parent / name for name in setup_of(directory).companions]


def hugepages() -> tuple[int, int]:
    """The reserved and the free 1 GiB huge pages of the host."""
    try:
        total = int((HUGEPAGES_1G_DIR / "nr_hugepages").read_text())
        free = int((HUGEPAGES_1G_DIR / "free_hugepages").read_text())
    except (OSError, ValueError):
        return 0, 0
    return total, free


def reserve_hugepages(count: int) -> bool:
    """Reserve 1 GiB huge pages, compacting the RAM first. Returns whether all of them were reserved.

    If fewer were available (fragmented RAM), the partial reservation is released, as the runtime would not use it.
    """
    total, _ = hugepages()
    if total >= count:
        print(f"{total} 1 GiB huge pages are already reserved.")
        return True
    print(f"Reserving {count} 1 GiB huge pages (sudo)")
    misc.run(["sync"])
    misc.write_root(Path("/proc/sys/vm/drop_caches"), "3")
    misc.write_root(Path("/proc/sys/vm/compact_memory"), "1")
    misc.write_root(HUGEPAGES_1G_DIR / "nr_hugepages", str(count))
    total, _ = hugepages()
    if total >= count:
        return True
    print(f"Only {total} of {count} huge pages could be reserved (fragmented RAM): releasing them and using "
          "transparent huge pages instead.", file=sys.stderr)
    misc.write_root(HUGEPAGES_1G_DIR / "nr_hugepages", "0")
    return False


def models(directory: Path) -> list[Model]:
    """The models that a configuration serves, as set in its ``.env`` (see the module docstring)."""
    return served_models(docker.compose_config(directory))


def _int_or_none(value: object) -> int | None:
    """An integer setting, or None if it is missing or not an integer."""
    try:
        return int(str(value).strip()) if value is not None and str(value).strip() else None
    except ValueError:
        return None


def _service_models(service: dict) -> list[tuple[str, bool, int | None, bool]]:
    """The models of a resolved Compose service.

    :return: the id of each model, whether it is an embedding model, its max_num_seqs, and whether it is a reranker
    """
    mounts = {
        v["target"]: Path(v["source"]) for v in service.get("volumes") or () if v.get("type") == "bind"
        and v.get("source") and v.get("target")
    }
    if (path := mounts.get(VLLM_CONFIG)) is not None and path.is_file():
        config = {str(k).replace("_", "-"): v for k, v in (yaml.safe_load(path.read_text()) or {}).items()}
        name = config.get("served-model-name") or config.get("model")
        if isinstance(name, list):
            name = name[0] if name else None
        overrides = config.get("hf-overrides") or {}
        reranker = any("SequenceClassification" in str(a) for a in overrides.get("architectures") or ())
        embedding = not reranker and (
            config.get("runner") == "pooling" or "embed" in (config.get("task"), config.get("convert")))
        return [(str(name), embedding, _int_or_none(config.get("max-num-seqs")), reranker)] if name else []
    if (path := mounts.get(LLAMA_CPP_PRESET)) is not None and path.is_file():
        # The global keys before the first section (e.g. "version = 1") need a section of their own.
        parser = configparser.ConfigParser(interpolation=None, strict=False, inline_comment_prefixes=(";", "#"))
        parser.read_string("[__global__]\n" + path.read_text())
        default_parallel = parser.get("*", "parallel", fallback=None) if parser.has_section("*") else None
        return [
            (section, parser.getboolean(section, "embedding", fallback=False),
             _int_or_none(parser.get(section, "parallel", fallback=default_parallel)), False)
            for section in parser.sections() if section not in ("__global__", "*")
        ]
    environment = service.get("environment") or {}
    parts = [*_strings(service.get("entrypoint")), *_strings(service.get("command")),
             *(str(v) for v in environment.values() if v is not None)]
    text = " ".join(parts)
    embedding = bool(_POOLING_RE.search(text))
    match = _MAX_NUM_SEQS_RE.search(text)
    max_num_seqs = int(match.group(1)) if match else next(
        (n for v in MAX_NUM_SEQS_ENV if (n := _int_or_none(environment.get(v))) is not None), None)
    return [(name, embedding, max_num_seqs, False) for name in dict.fromkeys(_SERVED_MODEL_NAME_RE.findall(text))]


def _strings(value: str | list | None) -> list[str]:
    """The entrypoint or command of a service as a list of strings."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def served_models(config: dict) -> list[Model]:
    """The models of a resolved Compose configuration (``docker compose config --format json``).

    Only the services that publish a host port are included. A server's port is its first published host port.
    """
    result = []
    for service_name, service in (config.get("services") or {}).items():
        ports = [p["published"] for p in service.get("ports") or () if p.get("published")]
        if not ports:
            continue
        result.extend(
            Model(name, int(ports[0]), embedding, service_name, max_num_seqs, reranker)
            for name, embedding, max_num_seqs, reranker in _service_models(service)
        )
    return result


def release_hugepages() -> None:
    """Release the reserved 1 GiB huge pages."""
    total, free = hugepages()
    if total == 0:
        return
    if free < total:
        print(f"{total - free} of the {total} huge pages are still in use; releasing the free ones.", file=sys.stderr)
    print(f"Releasing {total} 1 GiB huge pages (sudo)")
    misc.write_root(HUGEPAGES_1G_DIR / "nr_hugepages", "0")


def conflicting_containers(directory: Path, config: dict, containers: list[Container]) -> list[Container]:
    """The running containers of other configurations that would conflict with this one.

    The conflicting configurations are the sibling directories of this one, so that this also works for a clone of the
    repository elsewhere than the installed package.
    """
    ports = docker.published_ports(config)
    conflict_dirs = {str((directory.parent / name).resolve()) for name in setup_of(directory).conflicts}
    return [
        c for c in containers
        if c.project != config.get("name") and (c.ports & ports or c.working_dir in conflict_dirs)
    ]


def in_sudo_group() -> bool:
    """Whether this process belongs to the group ``sudo`` (False if there is no such group)."""
    try:
        gid = grp.getgrnam("sudo").gr_gid
    except KeyError:
        return False
    return gid in os.getgroups() or gid == os.getgid()


def compact_memory() -> bool:
    """Defragment the RAM with ``sudo sysctl vm.compact_memory=1``, if a person in the group ``sudo`` runs this.

    The models and other programs then get more 2 MiB blocks: transparent huge pages, and programs that wait for them
    (e.g. NumPy's large arrays) stall less once the models fill the RAM. It is skipped when ``AI_AGENT`` is set (an AI
    agent cannot enter the sudo password) and for users outside the group ``sudo``. It takes seconds, and other
    processes may pause briefly. A failure (e.g. a wrong password) is reported and does not stop the start.

    :return: whether the RAM was defragmented (False if it was skipped or failed)
    """
    if os.environ.get("AI_AGENT") or not in_sudo_group():
        return False
    print("Defragmenting the RAM (sudo)")
    if misc.run(["sudo", "sysctl", "vm.compact_memory=1"], quiet=True, check=False):
        print("Defragmenting the RAM failed.", file=sys.stderr)
        return False
    return True


def start(directory: Path, use_hugepages: bool = True, pull: bool = True, remove_orphans: bool = True,
          compact: bool = True, extra_env: dict[str, str] | None = None) -> None:
    """Pull, stop the conflicts, defragment the RAM, reserve the huge pages if needed and start the configuration.

    The images are pulled before anything is stopped, to keep the downtime short. Images that are built locally are
    not pulled, and a failed pull (e.g. offline) leaves the local image. The RAM is defragmented after the conflicting
    containers have released theirs (:func:`compact_memory`). The companions of the configuration are started after it
    (or before it, see :attr:`Setup.companions_first`) in the same way, with :attr:`Setup.companion_env`, without
    defragmenting the RAM again.
    """
    env = dict(os.environ) | (extra_env or {})
    config = docker.compose_config(directory, env)
    if pull:
        misc.run(["docker", "compose", "pull", "--ignore-buildable", "--ignore-pull-failures"], cwd=directory,
                 env=env)
    conflicts = conflicting_containers(directory, config, docker.running_containers())
    if conflicts:
        misc.run(["docker", "stop", *(c.name for c in conflicts)])
    if compact:
        compact_memory()
    setup = setup_of(directory)
    if setup.companions_first:
        for companion in companions_of(directory):
            start(companion, use_hugepages, pull, remove_orphans, compact=False, extra_env=setup.companion_env)
    if setup.hugepages_1g:
        reserved = use_hugepages and reserve_hugepages(setup.hugepages_1g)
        if setup.hugepages_env:
            env[setup.hugepages_env] = "1G" if reserved else "0"
    misc.run(["docker", "compose", "up", "-d", *(["--remove-orphans"] if remove_orphans else [])],
               cwd=directory, env=env)
    print(f"Started {directory.name}; follow it with: docker compose -f {directory / 'docker-compose.yml'} logs -f")
    if not setup.companions_first:
        for companion in companions_of(directory):
            start(companion, use_hugepages, pull, remove_orphans, compact=False, extra_env=setup.companion_env)


def stop(directory: Path, keep_hugepages: bool = False, stop_all: bool = False, host: str | None = None) -> None:
    """Stop the companions of the configuration and the configuration, and release its huge pages.

    The companions that the computer keeps running (:data:`KEEP_ON_STOP`) are left running unless ``stop_all``.
    """
    kept = () if stop_all else kept_on_stop(host)
    for companion in companions_of(directory):
        if companion.name not in kept:
            stop(companion, keep_hugepages, stop_all, host)
    misc.run(["docker", "compose", "stop"], cwd=directory)
    if setup_of(directory).hugepages_1g and not keep_hugepages:
        release_hugepages()


def configuration_containers(containers: list[Container]) -> dict[str, list[Container]]:
    """The containers of the configurations of this repository, by the name of their configuration directory."""
    result: dict[str, list[Container]] = {}
    for c in containers:
        if not c.working_dir:
            continue
        path = Path(c.working_dir)
        if path.parent == REPO_DIR and (path / "docker-compose.yml").is_file():
            result.setdefault(path.name, []).append(c)
    return result


def stop_all_configurations(keep_hugepages: bool = False, stop_all: bool = False, host: str | None = None) -> None:
    """Stop the running containers of all configurations of this repository on this computer.

    Those of the configurations that the computer keeps running (:data:`KEEP_ON_STOP`) are left running unless
    ``stop_all``. The containers are stopped by name, so that also the services of a variant's extra compose file are
    stopped, with the stop timeouts that Compose gave them.
    """
    kept = () if stop_all else kept_on_stop(host)
    by_dir = configuration_containers(docker.running_containers())
    to_stop = {name: cs for name, cs in by_dir.items() if name not in kept}
    for name in sorted(by_dir.keys() - to_stop.keys()):
        print(f"Leaving {name} running (stop it with --all or by its directory).")
    if not to_stop:
        print("No configuration of this repository is running" + (" apart from those." if by_dir else "."))
    else:
        print("Stopping " + ", ".join(sorted(to_stop)))
        misc.run(["docker", "stop", *(c.name for cs in to_stop.values() for c in cs)])
    if not keep_hugepages and any(setup_of(REPO_DIR / name).hugepages_1g for name in to_stop):
        release_hugepages()


def status(directory: Path) -> None:
    """Print the containers of the configuration, the others on its ports and the huge pages."""
    print(f"{directory.name}:", flush=True)
    misc.run(["docker", "compose", "ps", "-a"], cwd=directory)
    others = conflicting_containers(directory, docker.compose_config(directory), docker.running_containers())
    if others:
        print("Running and conflicting:", ", ".join(f"{c.name} ({c.working_dir or 'no Compose project'})"
                                                     for c in others))
    setup = setup_of(directory)
    total, free = hugepages()
    if setup.hugepages_1g or total:
        print(f"1 GiB huge pages: {total} reserved, {free} free"
              + (f" (the configuration uses {setup.hugepages_1g})" if setup.hugepages_1g else ""))
    for companion in companions_of(directory):
        status(companion)
