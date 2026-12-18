"""Query Docker: the Compose configuration of a directory and the running containers."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re

from agx_ai.utils import misc


def compose_config(directory: Path, env: Mapping[str, str] | None = None) -> dict:
    """The resolved Docker Compose configuration of a directory (env: e.g. COMPOSE_FILE for a variant)."""
    return json.loads(misc.capture(["docker", "compose", "config", "--format", "json"], cwd=directory, env=env))


def published_ports(config: dict) -> set[str]:
    """The host ports that the services of a Compose configuration publish."""
    return {
        str(port["published"])
        for service in config.get("services", {}).values()
        for port in service.get("ports") or ()
        if port.get("published")
    }


@dataclass(frozen=True, slots=True)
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
    for line in misc.capture(["docker", "ps", "--format", fmt]).splitlines():
        name, project, working_dir, ports = [*line.split("\t"), "", "", ""][:4]
        containers.append(Container(name, project, working_dir, frozenset(re.findall(r":(\d+)->", ports))))
    return containers
