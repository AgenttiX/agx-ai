#!/usr/bin/env python3
"""``vllm serve`` that compiles the kernels of a new configuration in a process of its own first.

At the first start of a configuration, Triton's autotuner tries hundreds of kernels. Whenever one needs more scratch
memory than all before it, ROCm allocates a new block, and the driver frees the old one only when the process exits
(~1 GB for Qwen3.8-27B), so that the model does not fit anymore (README.md). Therefore, the first start runs the server
twice: once until it is ready (or fails), which fills the compile caches, and then again with the compiled kernels.

A marker in the cache directory for the configuration file, the arguments and the image skips this at later starts.
Usage: ``vllm-serve-warm --config FILE [arguments of vllm serve]``. The first server gets the same arguments except for
the host, the port and the API key: it listens only inside the container, without a key.
"""

import argparse
import contextlib
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

BUILD_ID: Path = Path("/usr/local/share/agx-build-id")
CACHE: Path = Path(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm")).expanduser()
PORT = 8999
TIMEOUT_S = 3600


def marker_path(config: Path, args: list[str]) -> Path:
    """The marker of a configuration that has been compiled with this image."""
    key = hashlib.sha256()
    for part in (BUILD_ID.read_bytes() if BUILD_ID.exists() else b"", config.read_bytes(), "\0".join(args).encode()):
        key.update(hashlib.sha256(part).digest())
    return CACHE / "agx-warm" / key.hexdigest()[:24]


def stop(process: subprocess.Popen[bytes]) -> None:
    """Stop the server with its engine processes."""
    for sig, wait_s in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(process.pid, sig)
            process.wait(wait_s)
        except ProcessLookupError:
            break
        except subprocess.TimeoutExpired:
            continue
    # The engine process may outlive the API server for a moment.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)


def is_ready() -> bool:
    """Whether the first server answers."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def warm_up(config: Path, args: list[str]) -> bool:
    """Run the server until it is ready. Returns False if it failed."""
    command = ["vllm", "serve", "--config", str(config), *args, "--host", "127.0.0.1", "--port", str(PORT)]
    process = subprocess.Popen(command, start_new_session=True)

    def terminate(signum: int, _frame: object) -> None:
        stop(process)
        sys.exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, terminate)
    end = time.monotonic() + TIMEOUT_S
    ready = False
    while not ready and process.poll() is None and time.monotonic() < end:
        time.sleep(2)
        ready = is_ready()
    stop(process)
    return ready


def main() -> None:
    """Compile the kernels if needed and replace this process by the server."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--api-key", action="append", default=[])
    parser.add_argument("--host")
    parser.add_argument("--port")
    known, args = parser.parse_known_args()
    marker = marker_path(known.config, args)
    if not marker.exists():
        print("vllm-serve-warm: first start of this configuration, compiling its kernels", flush=True)
        ready = warm_up(known.config, args)
        # A failure after the compilation (out of memory) is expected, any other one will happen again below.
        print(f"vllm-serve-warm: {'done' if ready else 'the first server failed'}, starting the server", flush=True)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    os.execvp("vllm", ["vllm", "serve", *sys.argv[1:]])


if __name__ == "__main__":
    main()
