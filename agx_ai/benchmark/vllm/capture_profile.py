r"""Capture a torch profiler trace of a vLLM server's decode steps.

Warm-up requests, then ``POST /start_profile``, one chat request, ``POST /stop_profile``.

The server needs ``profiler-config: {"profiler": "torch", "torch_profiler_dir": "/prof"}`` (or ``--profiler-config``;
``"torch_profiler_with_stack": false, "ignore_frontend": true, "max_iterations": 80`` keep the traces at ~13 MB) and a
mount for ``/prof`` on a disk with space; each GPU's worker writes its own ``*.pt.trace.json.gz`` there, which
``profile_kernels`` summarizes. The request's text is fixed and thinking is off, so that runs are comparable.

Example:
    uv run -m agx_ai.benchmark.vllm.capture_profile --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import urllib.request

from agx_ai.benchmark import guard
from agx_ai.benchmark.bench_http import connect, read_env_key

PROMPT: str = ("Explain in detail how a hash map handles collisions, with an example in Python and the cost of each "
               "operation.")


def post(url: str, path: str, api_key: str | None, timeout: float) -> None:
    """POST an empty body (the profiler's endpoints answer without JSON)."""
    req = urllib.request.Request(url.rstrip("/") + path, data=b"", method="POST")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()


def main() -> None:
    """Warm up, then profile one chat request."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:9931")
    parser.add_argument("--env-file", help="read the key from LLAMA_API_KEY=... in this file")
    parser.add_argument("--tokens", type=int, default=200, help="tokens of the profiled request")
    parser.add_argument("--warmup", type=int, default=2, help="requests before the profiled one")
    parser.add_argument("--timeout", type=float, default=600)
    guard.add_arguments(parser)
    args = parser.parse_args()
    guard.start(args)

    api_key = read_env_key(Path(args.env_file)) if args.env_file else None
    server = connect(args.url, api_key, args.timeout)
    model = server.models()[0]["id"]
    for _ in range(args.warmup):
        server.chat(model, PROMPT, args.tokens, thinking=False)
    post(args.url, "/start_profile", api_key, args.timeout)
    start = time.monotonic()
    result = server.chat(model, PROMPT, args.tokens, thinking=False)
    elapsed = time.monotonic() - start
    post(args.url, "/stop_profile", api_key, args.timeout)
    print(f"profiled one request in {elapsed:.1f} s: {result.get('usage')}")


if __name__ == "__main__":
    main()
