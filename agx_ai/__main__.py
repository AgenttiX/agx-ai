"""Start, stop and show the status of the Docker Compose configurations of this repository, or show system info.

Run with ``uv run agx-ai {status,start,stop} [DIRECTORY]`` (or ``python -m agx_ai``). DIRECTORY is a configuration
directory of the repository, e.g. ``vllm-rtx3090-hyperqwen``; the default depends on the computer (agx-z2e:
``vllm-rtx3090-qwen4``, agx-t480: ``vllm-t480``, the big machine: ``vllm-rtx-a4000-qwen4``, whose ``.env`` selects
its ``tp2-embedding`` variant).

``start`` pulls the latest images, stops the running containers of other configurations that publish the same
host ports (only one model fits on a GPU at a time) and those that the configuration lists as conflicts (e.g. the
other RTX 3090 and the Radeon VII configurations for Qwen4 and Flash-Next), and then runs ``docker compose up -d
--remove-orphans``. A configuration can also reserve 1 GiB huge pages before the start (needs sudo) and tell the
runtime to use them, and ``stop`` gives them back after stopping the containers; this is disabled for all
configurations, so that they start without root (Flash-Next's expert arena uses transparent huge pages instead, see
``vllm-rtx3090-flash-next/HOST_TUNING.md``).

``uv run agx-ai info`` prints the hostname, the hostname to be used in this repository, the default configuration,
the OS, the kernel and whether profiling needs a kernel or GPU driver setting changed first (e.g. ``sudo sysctl
kernel.perf_event_paranoid=0``, see :mod:`agx_ai.info`).
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

from agx_ai.info import print_info
from agx_ai.info.hostname import repo_alias

REPO_DIR: Path = Path(__file__).resolve().parent.parent
HUGEPAGES_1G_DIR: Path = Path("/sys/kernel/mm/hugepages/hugepages-1048576kB")


@dataclass(frozen=True)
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


#: The configurations of the RTX 3090 and the Radeon VII of agx-z2e (also those on other ports): the expert workers
#: of Qwen4 and Flash-Next need the whole Radeon VII.
_Z2E_GPU_DIRS: tuple[str, ...] = (
    "llama-cpp-rtx3090", "vllm-rtx3090", "vllm-rtx3090-hyperqwen", "vllm-rtx3090-flash-next", "vllm-rtx3090-qwen4",
    "llama-cpp-radeon-vii", "vllm-radeon-vii",
)

#: The configurations of the two RTX A4000 of the big machine (also those on other ports)
_A4000_GPU_DIRS: tuple[str, ...] = ("llama-cpp-rtx-a4000", "vllm-rtx-a4000", "vllm-rtx-a4000-qwen4")

SETUPS: dict[str, Setup] = {
    **{d: Setup(conflicts=tuple(o for o in _A4000_GPU_DIRS if o != d)) for d in _A4000_GPU_DIRS},
    "vllm-rtx3090-qwen4": Setup(conflicts=tuple(d for d in _Z2E_GPU_DIRS if d != "vllm-rtx3090-qwen4")),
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
    "agx-z2e-kubuntu": "vllm-rtx3090-qwen4",
    "big-machine": "vllm-rtx-a4000-qwen4",
}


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
    """The extra settings of a configuration directory."""
    return SETUPS.get(directory.name, Setup())


def run(
    cmd: Sequence[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    stdin: str | None = None,
    quiet: bool = False,
) -> None:
    """Run a command, printing it first. With quiet, its standard output is discarded."""
    print("+", " ".join(cmd), flush=True)
    subprocess.run(
        list(cmd), check=True, text=True, cwd=cwd, env=env, input=stdin,
        stdout=subprocess.DEVNULL if quiet else None,
    )


def capture(cmd: Sequence[str], cwd: Path | None = None) -> str:
    """The standard output of a command."""
    return subprocess.run(list(cmd), check=True, text=True, capture_output=True, cwd=cwd).stdout


def write_root(path: Path, value: str) -> None:
    """Write a value to a file of /sys or /proc, with sudo unless running as root."""
    if os.geteuid() == 0:
        path.write_text(value)
    else:
        run(["sudo", "tee", str(path)], stdin=value, quiet=True)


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
    run(["sync"])
    write_root(Path("/proc/sys/vm/drop_caches"), "3")
    write_root(Path("/proc/sys/vm/compact_memory"), "1")
    write_root(HUGEPAGES_1G_DIR / "nr_hugepages", str(count))
    total, _ = hugepages()
    if total >= count:
        return True
    print(f"Only {total} of {count} huge pages could be reserved (fragmented RAM): releasing them and using "
          "transparent huge pages instead.", file=sys.stderr)
    write_root(HUGEPAGES_1G_DIR / "nr_hugepages", "0")
    return False


def release_hugepages() -> None:
    """Release the reserved 1 GiB huge pages."""
    total, free = hugepages()
    if total == 0:
        return
    if free < total:
        print(f"{total - free} of the {total} huge pages are still in use; releasing the free ones.", file=sys.stderr)
    print(f"Releasing {total} 1 GiB huge pages (sudo)")
    write_root(HUGEPAGES_1G_DIR / "nr_hugepages", "0")


def compose_config(directory: Path) -> dict:
    """The resolved Docker Compose configuration of a directory."""
    return json.loads(capture(["docker", "compose", "config", "--format", "json"], cwd=directory))


def published_ports(config: dict) -> set[str]:
    """The host ports that the services of a Compose configuration publish."""
    return {
        str(port["published"])
        for service in config.get("services", {}).values()
        for port in service.get("ports") or ()
        if port.get("published")
    }


@dataclass(frozen=True)
class Container:
    """A running container."""

    name: str
    project: str
    working_dir: str
    ports: frozenset[str]


def running_containers() -> list[Container]:
    """The running containers with their Compose project, its directory and their published host ports."""
    fmt = ('{{.Names}}\t{{.Label "com.docker.compose.project"}}\t'
           '{{.Label "com.docker.compose.project.working_dir"}}\t{{.Ports}}')
    containers = []
    for line in capture(["docker", "ps", "--format", fmt]).splitlines():
        name, project, working_dir, ports = [*line.split("\t"), "", "", ""][:4]
        containers.append(Container(name, project, working_dir, frozenset(re.findall(r":(\d+)->", ports))))
    return containers


def conflicting_containers(directory: Path, config: dict, containers: list[Container]) -> list[Container]:
    """The running containers of other configurations that would conflict with this one."""
    ports = published_ports(config)
    conflict_dirs = {str((REPO_DIR / name).resolve()) for name in setup_of(directory).conflicts}
    return [
        c for c in containers
        if c.project != config.get("name") and (c.ports & ports or c.working_dir in conflict_dirs)
    ]


def start(directory: Path, use_hugepages: bool = True, pull: bool = True, remove_orphans: bool = True) -> None:
    """Pull the images, stop the conflicting containers, reserve the huge pages if needed and start the configuration.

    The images are pulled before anything is stopped, to keep the downtime short. Images that are built locally are
    not pulled, and a failed pull (e.g. offline) leaves the local image.
    """
    config = compose_config(directory)
    if pull:
        run(["docker", "compose", "pull", "--ignore-buildable", "--ignore-pull-failures"], cwd=directory)
    conflicts = conflicting_containers(directory, config, running_containers())
    if conflicts:
        run(["docker", "stop", *(c.name for c in conflicts)])
    setup = setup_of(directory)
    env = dict(os.environ)
    if setup.hugepages_1g:
        reserved = use_hugepages and reserve_hugepages(setup.hugepages_1g)
        if setup.hugepages_env:
            env[setup.hugepages_env] = "1G" if reserved else "0"
    run(["docker", "compose", "up", "-d", *(["--remove-orphans"] if remove_orphans else [])], cwd=directory, env=env)
    print(f"Started {directory.name}; follow it with: docker compose -f {directory / 'docker-compose.yml'} logs -f")


def stop(directory: Path, keep_hugepages: bool = False) -> None:
    """Stop the configuration and release its huge pages."""
    run(["docker", "compose", "stop"], cwd=directory)
    if setup_of(directory).hugepages_1g and not keep_hugepages:
        release_hugepages()


def status(directory: Path) -> None:
    """Print the containers of the configuration, the others on its ports and the huge pages."""
    print(f"{directory.name}:", flush=True)
    run(["docker", "compose", "ps", "-a"], cwd=directory)
    others = conflicting_containers(directory, compose_config(directory), running_containers())
    if others:
        print("Running and conflicting:", ", ".join(f"{c.name} ({c.working_dir or 'no Compose project'})"
                                                     for c in others))
    setup = setup_of(directory)
    total, free = hugepages()
    if setup.hugepages_1g or total:
        print(f"1 GiB huge pages: {total} reserved, {free} free"
              + (f" (the configuration uses {setup.hugepages_1g})" if setup.hugepages_1g else ""))


def main(argv: Sequence[str] | None = None) -> None:
    """The command-line interface."""
    parser = argparse.ArgumentParser(
        prog="agx-ai", description="Start, stop and show the status of a configuration, or show system information.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="show information about this computer")
    help_dir = "the configuration directory, e.g. vllm-rtx3090-hyperqwen (default: this computer's)"
    for name, help_text in (("status", "show the status"), ("start", "start a configuration"),
                            ("stop", "stop a configuration")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("directory", nargs="?", help=help_dir)
        if name == "start":
            sub.add_argument("--no-hugepages", action="store_true", help="do not reserve 1 GiB huge pages")
            sub.add_argument("--no-pull", action="store_true", help="do not pull the latest images")
            sub.add_argument("--keep-orphans", action="store_true",
                             help="keep the containers of services that are no longer in the compose file")
        elif name == "stop":
            sub.add_argument("--keep-hugepages", action="store_true", help="do not release the 1 GiB huge pages")
    args = parser.parse_args(argv)
    if args.command == "info":
        print_info(default_directory())
        return
    directory = resolve_directory(args.directory)
    try:
        if args.command == "start":
            start(directory, use_hugepages=not args.no_hugepages, pull=not args.no_pull,
                  remove_orphans=not args.keep_orphans)
        elif args.command == "stop":
            stop(directory, keep_hugepages=args.keep_hugepages)
        else:
            status(directory)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
