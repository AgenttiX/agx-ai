r"""Copy a model from the Hugging Face cache, or a local checkpoint, into a Docker volume.

For Docker Desktop on Windows, which serves bind mounts of Windows folders over 9P: slow in general, and far slower for
programs that read many tensors in small pieces, such as the checkpoint converters. A volume is ext4 in the WSL 2 VM.
On Linux, bind mounts are as fast as volumes, so this is not needed there.

By default, the volume gets the layout of the Hugging Face cache, so that programs find the model by its name when the
volume is mounted in place of the cache (with ``HF_HUB_OFFLINE=1``). The files are copied in place of the links, as the
cache keeps large files in ``hub/blobs``, outside of the model's directory: a copy of only that directory has broken
links. With ``--name``, or for a local directory, the files go directly to that directory of the volume instead.

Example:
    uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B-FP8
    uv run -m agx_ai.utils.hf_volume Qwen/Qwen4-35B-A3B-FP8 hf-tmp
    docker run -v hf-tmp:/root/.cache/huggingface/hub:ro -e HF_HUB_OFFLINE=1 ...
    docker volume rm hf-tmp

    uv run -m agx_ai.utils.hf_volume google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant vllm-t550-models \
        --name gemma-4-E2B-it-qat-q4_0-unquantized-assistant
    uv run -m agx_ai.utils.hf_volume ~/.cache/vllm-models/gemma-4-E2B-it-qat-w4a16-ct-embed8-head4-ple8 vllm-t550-models
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

from agx_ai.benchmark import docker

IMAGE: str = "alpine"
# Arguments: the source below /src, the destination below /dst, the commit for refs/main (or nothing) and its file.
# Copied next to the destination first, so that an interrupted copy is not taken for a complete one.
SCRIPT: str = """set -eu
src="/src/$1"; dst="/dst/$2"
if [ -e "$dst" ]; then echo "$2 is already in the volume" >&2; exit 3; fi
rm -rf "$dst.partial"; mkdir -p "$dst.partial"
cp -rL "$src/." "$dst.partial/"
mv "$dst.partial" "$dst"
if [ -n "$3" ]; then mkdir -p "/dst/${4%/*}"; printf %s "$3" > "/dst/$4"; fi
du -sh "$dst"
"""


@dataclass(frozen=True, slots=True)
class Copy:
    """What to copy: ``source`` below ``mount`` to ``destination`` in the volume, and the commit of ``refs/main``."""

    mount: Path
    source: str
    destination: str
    commit: str = ""
    ref: str = ""


def hub_dir() -> Path:
    """The Hugging Face cache of this computer."""
    if cache := os.environ.get("HF_HUB_CACHE"):
        return Path(cache)
    home = os.environ.get("HF_HOME")
    return (Path(home) if home else Path.home() / ".cache" / "huggingface") / "hub"


def plan(model: str, name: str | None, hub: Path) -> Copy:
    """What to copy for a model: a repository on Hugging Face (``owner/name``) or a local directory."""
    directory = Path(model).expanduser()
    if directory.is_dir():
        directory = directory.resolve()
        return Copy(directory.parent, directory.name, name or directory.name)
    folder = f"models--{model.replace('/', '--')}"
    ref = hub / folder / "refs" / "main"
    if not ref.is_file():
        raise FileNotFoundError(f"{model} is neither a directory nor a model in {hub}")
    commit = ref.read_text(encoding="utf-8").strip()
    source = f"{folder}/snapshots/{commit}"
    if not (hub / source).is_dir():
        raise FileNotFoundError(f"the snapshot {commit} of {model} is not in {hub}")
    if name:
        return Copy(hub, source, name)
    return Copy(hub, source, source, commit, f"{folder}/refs/main")


def docker_command(copy: Copy, volume: str) -> list[str]:
    """The ``docker run`` command line of the copy. The whole cache is mounted, as the links point outside the model."""
    return [
        docker.ENGINE, "run", "--rm", "--memory", "2g", "-v", f"{copy.mount}:/src:ro", "-v", f"{volume}:/dst",
        IMAGE, "sh", "-c", SCRIPT, "sh", copy.source, copy.destination, copy.commit, copy.ref,
    ]


def main(argv: list[str] | None = None) -> int:
    """Copy the model and return the exit code of the copy."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="a downloaded model of Hugging Face (owner/name) or a local directory")
    parser.add_argument("volume", help="the Docker volume (created if it does not exist)")
    parser.add_argument("--name", help="copy the files to this directory of the volume, without the cache's layout")
    args = parser.parse_args(argv)
    try:
        copy = plan(args.model, args.name, hub_dir())
    except FileNotFoundError as e:
        parser.error(str(e))
    return subprocess.run(docker_command(copy, args.volume), check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
