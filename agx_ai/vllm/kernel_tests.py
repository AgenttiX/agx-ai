r"""Run the kernel tests of ``tests/vllm`` in a vLLM image, with its PyTorch, nvcc and vLLM and with the GPU.

These tests are skipped outside the images, which have no pytest, and none of the coverage plugins that
``pyproject.toml`` enables. The repository is mounted read-only, and pytest is installed for the run. The tests load the
kernels and the modules of ``agx_ai/vllm/patches`` from the repository, but vLLM itself is the image's: a change of a
``.patch`` file is tested only with a new image. Works also in Git Bash on Windows, whose path conversion breaks the
arguments of a manual ``docker run``.

The compiled kernels are kept in a Docker volume (``--cache``), by the version of PyTorch and the contents of the
sources: the first run takes ~10 min on a laptop, the next ones without changed kernels less than 1 min.

Example:
    uv run -m agx_ai.vllm.kernel_tests
    uv run -m agx_ai.vllm.kernel_tests tests/vllm/patches/test_vllm_qsa_nvfp4.py --run-slow -- -s -k prefill
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import subprocess
import sys

from agx_ai.benchmark import docker
from agx_ai.benchmark.vllm.test_server import split_argv
from agx_ai.utils.hostname import REPO_DIR

CACHE: str = "agx-kernel-tests"
IMAGE: str = "ghcr.io/agenttix/agx-ai/vllm:v0.35"
TESTS: str = "tests/vllm/patches"
# "$@" are the arguments of pytest. Debian's and Ubuntu's Python needs --break-system-packages, and images whose Python
# is a virtual environment of uv may have no pip.
SCRIPT: str = ("{ python3 -m pip install -q --root-user-action=ignore --break-system-packages pytest "
               "|| uv pip install -q pytest; } "
               '&& torch=$(python3 -c "import torch; print(torch.__version__)") '
               '&& export TORCH_EXTENSIONS_DIR="$AGX_KERNEL_CACHE/$torch" '
               '&& exec python3 -m pytest -p no:cacheprovider -o addopts= "$@"')


def docker_command(image: str, memory: str, gpus: str, cache: str, pytest_args: Sequence[str]) -> list[str]:
    """The ``docker run`` command line of the tests."""
    gpu_args = [] if gpus == "none" else ["--gpus", gpus]
    return [
        docker.ENGINE, "run", "--rm", *gpu_args, "--memory", memory, "--ipc", "host",
        "-v", f"{REPO_DIR}:/repo:ro", "-w", "/repo", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{cache}:/cache", "-e", "AGX_KERNEL_CACHE=/cache",
        "--entrypoint", "/bin/sh", image, "-c", SCRIPT, "sh", *pytest_args,
    ]


def main(argv: list[str] | None = None) -> int:
    """Run the tests and return the exit code of pytest."""
    own_argv, pytest_args = split_argv(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     usage="%(prog)s [options] [tests ...] [-- pytest args]")
    parser.add_argument("tests", nargs="*", default=[TESTS],
                        help=f"files or directories relative to the repository, with / (default {TESTS})")
    parser.add_argument("--image", default=IMAGE, help="the vLLM image (default %(default)s)")
    parser.add_argument("--memory", default="9g", help="RAM limit of the container (default %(default)s)")
    parser.add_argument("--gpus", default="all", help='the --gpus of docker run, or "none" (default %(default)s)')
    parser.add_argument("--cache", default=CACHE, help="Docker volume of the compiled kernels (default %(default)s)")
    parser.add_argument("--run-slow", action="store_true", help="run also the slow tests, such as the timings")
    args = parser.parse_args(own_argv)
    slow = ["--run-slow"] if args.run_slow else []
    cmd = docker_command(args.image, args.memory, args.gpus, args.cache, [*args.tests, *slow, *pytest_args])
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
