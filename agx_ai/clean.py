"""Free up disk space on the AI servers: Docker's build cache, dangling images and the core dumps of LLM servers.

Run with ``uv run -m agx_ai.clean`` (``--dry-run`` only lists what would be removed). It removes

- the whole Docker build cache (``docker builder prune --all --force``; the images rebuild it as needed),
- dangling Docker images, i.e. untagged layers of older builds and pulls (``docker image prune --force``; tagged
  images and those of containers stay),
- the core dumps of crashed LLM servers in ``/var/lib/systemd/coredump`` (``core.llama-server.*``, ``core.VLLM*``
  for vLLM's engine and worker processes): systemd-coredump writes the whole address space, compressed, e.g. 23.5 GB
  for a llama-server with a 36 GB model. They are owned by root, so this runs ``sudo rm`` (which may ask for the
  password); the other core dumps stay,
- partial downloads of the Hugging Face cache (``*.incomplete`` blobs of interrupted ``hf download`` runs or
  llama.cpp's ``-hf``), which the next download of the same file restarts anyway.

The free space of the root filesystem is printed before and after.
"""

import argparse
from collections.abc import Callable, Sequence
import os
from pathlib import Path
import shutil
import subprocess

COREDUMP_DIR: Path = Path("/var/lib/systemd/coredump")
#: The core dumps to remove (the process name follows "core.")
COREDUMP_PATTERNS: tuple[str, ...] = ("core.llama-server.*.zst", "core.VLLM*.zst")
HF_CACHE: Path = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
DOCKER_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("docker", "builder", "prune", "--all", "--force"),
    ("docker", "image", "prune", "--force"),
)

Runner = Callable[[Sequence[str]], int]


def run(cmd: Sequence[str]) -> int:
    """Run a command with its output on the terminal; a missing program counts as a failure."""
    try:
        return subprocess.run(list(cmd), check=False).returncode
    except FileNotFoundError:
        print(f"{cmd[0]} not found")
        return 127


def coredumps(directory: Path = COREDUMP_DIR, patterns: Sequence[str] = COREDUMP_PATTERNS) -> list[Path]:
    """The core dumps of LLM servers in a directory, largest first."""
    if not directory.is_dir():
        return []
    files = {path for pattern in patterns for path in directory.glob(pattern) if path.is_file()}
    return sorted(files, key=lambda p: p.stat().st_size, reverse=True)


def incomplete_downloads(hf_cache: Path = HF_CACHE) -> list[Path]:
    """The partial downloads in a Hugging Face cache."""
    return sorted(hf_cache.glob("models--*/blobs/*.incomplete")) if hf_cache.is_dir() else []


def gib(n_bytes: float) -> str:
    """A size in GiB with one decimal."""
    return f"{n_bytes / 2**30:.1f} GiB"


def clean(
    *, docker: bool = True, dumps: bool = True, downloads: bool = True, dry_run: bool = False, runner: Runner = run,
    coredump_dir: Path = COREDUMP_DIR, hf_cache: Path = HF_CACHE,
) -> int:
    """Remove the Docker build cache, dangling images, LLM servers' core dumps and partial downloads.

    :param docker: clean Docker
    :param dumps: remove the core dumps
    :param downloads: remove the partial downloads of the Hugging Face cache
    :param dry_run: only print what would be done
    :param runner: runs a command and returns its exit code
    :param coredump_dir: the directory of the core dumps
    :param hf_cache: the Hugging Face cache
    :return: 0 if every step succeeded, else 1
    """
    failed = False
    if docker:
        for cmd in DOCKER_COMMANDS:
            print("$", " ".join(cmd))
            if not dry_run and runner(cmd) != 0:
                failed = True
    if dumps:
        files = coredumps(coredump_dir)
        if not files:
            print(f"No core dumps of LLM servers in {coredump_dir}")
        else:
            total = sum(p.stat().st_size for p in files)
            for path in files:
                print(f"  {gib(path.stat().st_size):>9}  {path.name}")
            cmd = ("sudo", "rm", "-f", "--", *(str(p) for p in files))
            print(f"$ sudo rm -f -- ... ({len(files)} core dumps, {gib(total)})")
            if not dry_run and runner(cmd) != 0:
                failed = True
    if downloads:
        partial = incomplete_downloads(hf_cache)
        if partial:
            print(f"{len(partial)} partial downloads in {hf_cache} ({gib(sum(p.stat().st_size for p in partial))})")
        for path in partial:
            print(f"  {path.relative_to(hf_cache)}")
            if not dry_run:
                path.unlink(missing_ok=True)
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="only print what would be removed")
    parser.add_argument("--no-docker", action="store_true", help="leave Docker's build cache and images")
    parser.add_argument("--no-coredumps", action="store_true", help="leave the core dumps")
    parser.add_argument("--no-downloads", action="store_true", help="leave the partial Hugging Face downloads")
    args = parser.parse_args(argv)
    before = shutil.disk_usage("/").free
    print(f"Free on /: {gib(before)}")
    code = clean(
        docker=not args.no_docker, dumps=not args.no_coredumps, downloads=not args.no_downloads, dry_run=args.dry_run,
    )
    after = shutil.disk_usage("/").free
    print(f"Free on /: {gib(after)} ({gib(after - before)} freed)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
