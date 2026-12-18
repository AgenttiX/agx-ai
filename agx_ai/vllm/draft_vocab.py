r"""Rank the vocabulary of a model by how often its tokens occur, for drafting from a subset of it.

An MTP drafter picks each drafted token by the argmax of its logits over the whole vocabulary (248320 rows of the
lm_head for Qwen4-35B-A3B, ~0.6 ms per drafted token on an RTX 3090). The target verifies every drafted token, so
drafting from the most frequent tokens only does not change the output; a token outside the subset is just never
drafted. ``QWEN4_DRAFT_VOCAB`` of ``vllm-rtx3090-qwen4`` (``draft_vocab.py`` in its ``qwen4.patch``) reads the file
that this writes: the token ids, most frequent first, one per line (``path:N`` takes the first N).

The frequencies come from a running OpenAI-compatible vLLM server of the model, in equal parts:

- the model's own outputs (``return_token_ids``) for ``PROMPTS``: code in several languages, explanations, Finnish
  and other languages, maths, tool calls, with and without thinking (``--seeds`` runs of all prompts at temperature
  0.7),
- the source files under ``--corpus`` directories, tokenized with the server's ``/tokenize``.

Only the Python standard library is needed. Keep the benchmark's own texts (bench_http's chat prompts and the Python
standard library, which its code-context and edit tests use) out of the corpus, so that the benchmark stays a fair
test of the subset.

    uv run -m agx_ai.vllm.draft_vocab --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env \
        --corpus ~/Git/agx-ai /path/to/site-packages/vllm --out vllm-rtx3090-qwen4/draft_vocab.txt
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

from agx_ai.benchmark.bench_http import MISTRAL_TEMPLATE_ERROR, mistral_payload, read_env_key

PROMPTS = [
    "Write a Python asyncio web crawler with rate limiting and retries.",
    "Implement a red-black tree in Rust with insert and delete, with tests.",
    "Write a TypeScript React component for a sortable, filterable data table.",
    "Explain how the Linux page cache works, in depth.",
    "Write a Go HTTP server with graceful shutdown and structured logging.",
    "Refactor this function for readability:\n\ndef f(a,b):\n  r=[]\n  for i in range(len(a)):\n"
    "    if a[i] in b: r.append(a[i]*2)\n    else: r.append(a[i])\n  return r",
    "Write a bash script that backs up a directory with rsync, rotating 7 daily snapshots.",
    "Write SQL to find the top 3 products by revenue per month from orders and order_items tables.",
    "Write a Dockerfile and docker-compose.yml for a Django app with Postgres and Redis.",
    "Kirjoita suomeksi selitys siitä, miten neuroverkon vastavirta-algoritmi toimii.",
    "Mitä eroa on RAM-muistilla ja näytönohjaimen muistilla? Vastaa suomeksi.",
    "Kirjoita lyhyt tarina kissasta, joka oppii ohjelmoimaan.",
    "Kerro suomeksi, miten Linuxin Docker-kontit eroavat virtuaalikoneista, ja anna esimerkkejä.",
    "Laadi suomenkielinen sähköposti, jossa pyydät kokousaikaa ensi viikolle.",
    "Erkläre auf Deutsch, wie ein Transformer-Modell funktioniert.",
    "Förklara på svenska hur en hashtabell fungerar.",
    "用中文解释什么是混合专家模型（MoE）。",
    "日本語でクイックソートを説明してください。",
    "Prove that the square root of 2 is irrational, then generalize to sqrt(p) for primes p.",
    "Solve: a train leaves at 9:15 at 80 km/h, another at 10:00 at 100 km/h on the same track. When does the second "
    "catch up?",
    "Write a LaTeX document with a theorem, a proof, an aligned equation and a table.",
    "Write a C function that parses a CSV line with quoted fields, and unit tests for it.",
    "Write a CUDA kernel for a tiled matrix multiplication and explain the shared-memory tiling.",
    "Write a Triton kernel for a fused softmax and explain it.",
    "Review this code and list bugs:\n\nfunction avg(xs){ let s; for (x of xs) s+=x; return s/xs.length }",
    "Write a git commit message for a change that adds retry logic to an HTTP client.",
    "Return a JSON object describing three fictional users with nested addresses and lists of orders.",
    "Write a markdown README for a CLI tool that converts images to WebP, with install and usage sections.",
    "Write a pytest test suite for a function that validates email addresses.",
    "Explain the CAP theorem with practical examples of databases.",
    "Write a Kubernetes deployment, service and ingress for a web app with health checks.",
    "Write Python code that trains a small CNN on MNIST with PyTorch, with a training loop and evaluation.",
    "Convert this Python to idiomatic Rust:\n\nimport collections\ndef wc(text):\n"
    "    return collections.Counter(text.lower().split()).most_common(10)",
    "Write a regex that matches ISO 8601 dates and explain each part.",
    "Write an nginx config for a reverse proxy with TLS, HTTP/2 and caching of static files.",
    "Explain how speculative decoding works in LLM inference.",
    "Write a Java class implementing an LRU cache with generics and tests.",
    "Write a C++17 thread pool with a task queue and futures.",
    "Write a Makefile for a C project with src/, include/ and tests/ directories.",
    "Describe the history of the Roman Empire in 400 words.",
    "Give me a weekly vegetarian meal plan with a shopping list.",
    "Write a haiku sequence about autumn in Finland.",
    "Debug: my Python script raises 'RuntimeError: dictionary changed size during iteration'. Explain and fix.",
    "Write a GitHub Actions workflow that builds a Docker image and pushes it to GHCR on tags.",
    "Write a shell one-liner to find the 10 largest files under /var, then explain it.",
    "Write an Ansible playbook that installs and configures fail2ban.",
    "Explain the difference between processes and threads, and the GIL in Python.",
    "Write a PowerShell script that lists services that are stopped but set to start automatically.",
    "Write a Python function using numpy to compute a 2D convolution without scipy.",
    "Summarize the key ideas of the paper 'Attention Is All You Need'.",
    "Plan the steps to migrate a monolith to microservices, with risks.",
    "Write a Lua config for Neovim with LSP, treesitter and telescope.",
    "Write an OpenAPI 3 YAML spec for a todo-list REST API.",
    "Kirjoita Python-funktio, joka laskee suomalaisen henkilötunnuksen tarkistusmerkin, ja selitä se suomeksi.",
    "Selitä suomeksi, mitä kvantisointi tarkoittaa kielimalleissa ja miksi int4 nopeuttaa.",
    "Write a tool call: you have a tool read_file(path) and edit_file(path, old, new). Fix a typo 'recieve' in "
    "src/net.py. Show the calls as JSON.",
    "Write a systemd service and timer that runs a backup script nightly.",
    "Explain floating point rounding errors with examples in Python.",
    "Write a Haskell implementation of a parser combinator for arithmetic expressions.",
    "Write a Swift struct for a 2D vector with operator overloading.",
]
CORPUS_SUFFIXES = (
    ".py", ".md", ".rs", ".c", ".h", ".cpp", ".cu", ".go", ".js", ".ts", ".sh", ".yaml", ".yml", ".toml", ".json",
    ".txt", ".rst", ".html", ".css", ".java", ".tex",
)
SKIP_DIRS = {"node_modules", "__pycache__", "results"}


def post(url: str, path: str, body: dict, api_key: str | None, timeout: float = 900) -> dict:
    """POST a JSON body to the server and return the JSON answer."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        # A model with Mistral's tokenizer has no chat template: its reasoning_effort instead (bench_http)
        error = e.read().decode(errors="replace")
        if e.code == 400 and "chat_template_kwargs" in body and MISTRAL_TEMPLATE_ERROR in error:
            return post(url, path, mistral_payload(body), api_key, timeout)
        raise


def generated_ids(url: str, model: str, api_key: str | None, seed: int, max_tokens: int) -> Iterator[list[int]]:
    """The token ids that the model generates for each of ``PROMPTS`` (thinking on every other prompt)."""
    for i, prompt in enumerate(PROMPTS):
        body = {
            "model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.7, "top_p": 0.95, "seed": seed * 1000 + i, "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": (i + seed) % 2 == 0},
        }
        yield post(url, "/v1/chat/completions", body, api_key)["choices"][0].get("token_ids") or []


def corpus_files(roots: Iterable[Path], max_bytes: int = 400_000) -> Iterator[Path]:
    """The text files under ``roots`` with one of ``CORPUS_SUFFIXES``.

    Files over ``max_bytes`` (e.g. generated data), hidden directories and ``SKIP_DIRS`` are skipped.
    """
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS)
            for name in sorted(filenames):
                path = Path(dirpath) / name
                if path.suffix in CORPUS_SUFFIXES and path.is_file() and path.stat().st_size <= max_bytes:
                    yield path


def rank(generated: Counter, corpus: Counter) -> list[int]:
    """The token ids by their mean relative frequency in the two counts (equal weights).

    :return: the ids, most frequent first; ties to the lower id
    """
    score: dict[int, float] = {}
    for counts in (generated, corpus):
        total = sum(counts.values())
        for token, n in counts.items():
            score[token] = score.get(token, 0.0) + 0.5 * n / total
    return sorted(score, key=lambda t: (-score[t], t))


def write_vocab(path: Path, order: list[int], comment: str) -> None:
    """Write the ranked ids, one per line, after a ``#`` comment line."""
    path.write_text(f"# {comment}\n" + "".join(f"{t}\n" for t in order), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Collect the counts from the server and write the vocabulary file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:9931", help="vLLM server (default %(default)s)")
    parser.add_argument("--env-file", type=Path, help="read the API key from LLAMA_API_KEY=... in this file")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="served model name (default %(default)s)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2], help="one run of all prompts per seed")
    parser.add_argument("--max-tokens", type=int, default=900, help="tokens per answer (default %(default)s)")
    parser.add_argument("--corpus", type=Path, nargs="+", default=[], help="directories of source files")
    parser.add_argument("--counts", type=Path,
                        help="JSON of the counts: read if it exists (no server needed), else written after collecting")
    parser.add_argument("--limit", type=int, default=49152, help="ids to write (default %(default)s)")
    parser.add_argument("--out", type=Path, required=True, help="the vocabulary file")
    args = parser.parse_args(argv)
    api_key = (read_env_key(args.env_file) if args.env_file else None) or os.environ.get("LLAMA_API_KEY")

    if args.counts and args.counts.exists():
        saved = json.loads(args.counts.read_text(encoding="utf-8"))
        generated = Counter({int(k): v for k, v in saved["generated"].items()})
        corpus = Counter({int(k): v for k, v in saved["corpus"].items()})
        files = saved["files"]
    else:
        generated, corpus, files = collect(args, api_key)
        if args.counts:
            args.counts.write_text(json.dumps({"generated": generated, "corpus": corpus, "files": files}),
                                   encoding="utf-8")
    order = rank(generated, corpus)[: args.limit]
    write_vocab(args.out, order, f"{args.model} token ids by frequency in {sum(generated.values())} generated "
                f"tokens and {sum(corpus.values())} tokens of {files} source files, most frequent first")
    print(f"{len(order)} ids written to {args.out}", file=sys.stderr)
    return 0


def collect(args: argparse.Namespace, api_key: str | None) -> tuple[Counter, Counter, int]:
    """The counts of the generated tokens and of the corpus, and the number of corpus files."""
    if not args.corpus:
        raise SystemExit("--corpus is needed without --counts")
    generated: Counter = Counter()
    for seed in args.seeds:
        for i, ids in enumerate(generated_ids(args.url, args.model, api_key, seed, args.max_tokens)):
            generated.update(ids)
            print(f"seed {seed}, prompt {i + 1}/{len(PROMPTS)}: {len(ids)} tokens", file=sys.stderr, flush=True)
    corpus: Counter = Counter()
    files = 0
    for path in corpus_files(args.corpus):
        try:
            text = path.read_text(encoding="utf-8")
            tokens = post(args.url, "/tokenize", {"model": args.model, "prompt": text}, api_key)["tokens"]
        except (UnicodeDecodeError, OSError) as e:
            # Not UTF-8, or rejected by the server (e.g. more tokens than its context).
            print(f"skipped {path}: {e}", file=sys.stderr)
            continue
        corpus.update(tokens)
        files += 1
    return generated, corpus, files


if __name__ == "__main__":
    sys.exit(main())
