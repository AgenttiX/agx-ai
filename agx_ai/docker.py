"""Run commands and query Docker: the Compose configuration of a directory and the running containers."""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess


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
