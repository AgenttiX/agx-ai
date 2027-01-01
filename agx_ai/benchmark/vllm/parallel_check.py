r"""Whether a vLLM server answers right while it computes several requests at once.

Some clients send prompts of random lengths for some time, each with a number hidden in Python source and a question
about it. The answers are short, so that the prompts of several requests often share a step, also with the decode steps
of others. Custom kernels can confuse the requests there: in Mistral 5 Nano (``vllm-rtx3090-mistral5``), tests with
long prompts passed, as each of them filled its steps alone, and this test broke the server for good within 5-40 s.

Stops at the first wrong answer, and then asks once more without other requests, which tells a wrong answer from a
damaged server. Exit code 1 if an answer was wrong. Needs only the Python standard library.

Example:
    uv run -m agx_ai.benchmark.vllm.parallel_check --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
from pathlib import Path
import random
import sys
import sysconfig
import threading
import time
from typing import NamedTuple
import urllib.error

from agx_ai.benchmark import guard
from agx_ai.benchmark.bench_http import VllmServer, connect, read_env_key

#: The lengths of the prompts in characters (~3.5 per token)
LENGTHS: tuple[int, ...] = (300, 1500, 3000, 6000, 10000, 16000)


class Result(NamedTuple):
    """What the clients got."""

    answers: int
    #: The first wrong answer or the error, and when it came (in seconds), or None
    wrong: tuple[float, str] | None


def source_text() -> str:
    """The source of the client's asyncio package."""
    files = sorted((Path(sysconfig.get_paths()["stdlib"]) / "asyncio").glob("*.py"))
    return "\n".join(f.read_text(encoding="utf-8") for f in files)


def make_prompt(rng: random.Random, text: str, length: int) -> tuple[str, str]:
    """A prompt with a part of the text of this length, and the number that the answer has to contain."""
    start = rng.randrange(max(1, len(text) - length))
    part = text[start:start + length]
    project, number, cut = rng.randrange(1000), str(rng.randrange(10000, 100000)), rng.randrange(len(part))
    return (f"{part[:cut]}\n# The secret number of project {project} is {number}.\n{part[cut:]}\n\n"
            f"What is the secret number of project {project}?"), number


def run_clients(ask: Callable[[str], str], clients: int, seconds: float, seed: int = 0) -> Result:
    """Send prompts with ask() from several threads until the time is over or an answer is wrong."""
    text, start = source_text(), time.perf_counter()
    lock = threading.Lock()
    answers = 0
    wrong: list[tuple[float, str]] = []

    def client(i: int) -> None:
        nonlocal answers
        rng = random.Random(f"{seed} {i}")
        while time.perf_counter() - start < seconds and not wrong:
            prompt, number = make_prompt(rng, text, rng.choice(LENGTHS))
            try:
                answer = ask(prompt)
            except (OSError, urllib.error.URLError) as e:  # e.g. the server has died
                answer = f"error: {e}"
            with lock:
                answers += 1
                if number not in answer:
                    wrong.append((time.perf_counter() - start, answer))

    threads = [threading.Thread(target=client, args=(i,)) for i in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return Result(answers, wrong[0] if wrong else None)


def main() -> int:
    """Run the clients and print the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:9935", help="vLLM base URL (default %(default)s)")
    parser.add_argument("--api-key", help="API key, if the server was started with one")
    parser.add_argument("--env-file", type=Path, help="read the key from LLAMA_API_KEY=... in this file")
    parser.add_argument("--model", help="model id (default: the first one of /v1/models)")
    parser.add_argument("--clients", type=int, default=4, help="requests at once (default %(default)s)")
    parser.add_argument("--seconds", type=float, default=120.0, help="duration (default %(default)s)")
    parser.add_argument("--max-tokens", type=int, default=600,
                        help="tokens per answer, incl. the reasoning; a cut-off answer is wrong (default %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="of the prompts (default %(default)s)")
    parser.add_argument("--timeout", type=float, default=600.0, help="HTTP timeout per request in seconds")
    guard.add_arguments(parser)
    args = parser.parse_args()
    guard.start(args)
    api_key = args.api_key or (read_env_key(args.env_file) if args.env_file else None) or os.environ.get(
        "LLAMA_API_KEY")
    server = connect(args.url, api_key, args.timeout)
    if not isinstance(server, VllmServer):
        raise SystemExit("This test needs a vLLM server")
    model = args.model or server.models()[0]["id"]

    def ask(prompt: str) -> str:
        return server.stream("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": args.max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})["text"]

    result = run_clients(ask, args.clients, args.seconds, args.seed)
    print(f"{args.clients} requests at once: {result.answers} answers")
    if result.wrong is None:
        print("All right")
        return 0
    print(f"Wrong after {result.wrong[0]:.0f} s: {result.wrong[1][:200]!r}")
    alone = run_clients(ask, 1, 1, args.seed + 1)
    print("A request alone is " + ("right" if alone.wrong is None else "wrong too: the server is damaged"))
    return 1


if __name__ == "__main__":
    sys.exit(main())
