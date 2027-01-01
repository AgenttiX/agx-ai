r"""Record which experts of Mistral 5 Nano (NemoChonk) each conversation uses, and test rankings on unseen ones.

The server keeps the most used experts of each MoE block in VRAM (``rankings.json``). A ranking always looks good on the
text that it was made from, so this records the usage per conversation: rankings are then made from some conversations
and judged on the others (cross-validation).

    # A server with NEMOCHONK_USAGE=/usage/usage.npz and a writable directory mounted at /usage
    uv run -m agx_ai.benchmark.vllm.expert_usage record --env-file llama-cpp/llama-cpp.env \
        --usage ~/.cache/nemochonk-usage/usage.npz --output usage.npz
    uv run -m agx_ai.benchmark.vllm.expert_usage evaluate usage.npz --rankings rankings.json --hot 104
    uv run -m agx_ai.benchmark.vllm.expert_usage rank usage.npz --base corpus.npz --output rankings.json

The server writes its counts at the first block of each prompt, so a short request after each conversation flushes them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from agx_ai.benchmark import guard
from agx_ai.benchmark.bench_http import connect, read_env_key

TOPICS: tuple[str, ...] = (
    "a Python service that caches database queries", "the magnetic field of a superconducting coil",
    "a hiking trip in Lapland in September", "the causes of the First World War",
    "a Rust parser for a configuration language", "type 2 diabetes and exercise",
    "compound interest and mortgages", "a short story about a lighthouse keeper",
    "Kubernetes networking problems", "gravitational waves from first-order phase transitions",
    "the grammar of Finnish cases", "a board game for four players",
)
TASKS: tuple[str, ...] = (
    "Explain the topic to a beginner, with an example: {}.",
    "Write a detailed plan with numbered steps for: {}.",
    "Write code (a complete program with comments) related to: {}.",
    "Kirjoita suomeksi noin kolmen kappaleen teksti aiheesta: {}.",
    "List common mistakes and how to avoid them, as a Markdown table, about: {}.",
    "Derive or calculate something quantitative about this, step by step: {}.",
    "Write a dialogue between two experts who disagree about: {}.",
    "Return a JSON object with ten facts (fields: fact, confidence, source_type) about: {}.",
)


def conversations() -> list[str]:
    """The prompts, the tasks and topics mixed, so that any part of them has all of both."""
    return [TASKS[(i + i // len(TOPICS)) % len(TASKS)].format(TOPICS[i % len(TOPICS)])
            for i in range(len(TASKS) * len(TOPICS))]


def rank(counts: np.ndarray) -> np.ndarray:
    """The experts of each block ``[blocks, experts]``, the most used first."""
    return np.argsort(-counts, axis=1, kind="stable")


def cold_share(ranking: np.ndarray, counts: np.ndarray, hot: int) -> float:
    """The share of the uses (counts ``[blocks, experts]``) that are not of the first hot experts of each block."""
    used = np.take_along_axis(counts, ranking, axis=1)
    return float(used[:, hot:].sum() / used.sum())


def cross_validate(per: np.ndarray, base: np.ndarray | None, weight: float, hot: int, folds: int = 4) -> float:
    """The cold share of rankings made without the conversations that they are judged on.

    Args:
        per: counts ``[conversations, blocks, experts]``
        base: other counts ``[blocks, experts]`` that also count in the rankings
        weight: the weight of base: its total as a multiple of the total of the conversations
        hot: experts per block in VRAM
        folds: the number of parts that the conversations are split into
    """
    shares = []
    for f in range(folds):
        test = np.arange(len(per)) % folds == f
        counts = normalized(per[~test].sum(axis=0))
        if base is not None:
            counts = counts + weight * normalized(base)
        shares.append(cold_share(rank(counts), per[test].sum(axis=0), hot))
    return float(np.mean(shares))


def normalized(counts: np.ndarray) -> np.ndarray:
    """The share of each expert in the uses of its block."""
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)


def load_rankings(path: Path) -> np.ndarray:
    """A rankings.json as ``[blocks, experts]``."""
    data = json.loads(path.read_text())
    return np.array([data[str(b)] for b in range(len(data))])


def read_counts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The server's counts of the prompts and of the decode steps so far."""
    with np.load(path) as data:
        return data["prefill"].astype(np.int64), data["decode"].astype(np.int64)


def record(args: argparse.Namespace) -> None:
    """Run the conversations and save the counts of each one."""
    guard.start(args)
    server = connect(args.url, read_env_key(args.env_file), 600)
    model = server.models()[0]["id"]
    prompts = conversations()[:args.limit]
    server.chat(model, "Hi", 1, thinking=False)
    before = read_counts(args.usage)
    prefill, decode = [], []
    start = time.monotonic()
    for i, prompt in enumerate(prompts):
        tokens = server.chat(model, prompt, args.tokens, thinking=i % 4 == 3)["timings"]["predicted_n"]
        server.chat(model, "Hi", 1, thinking=False)
        now = read_counts(args.usage)
        prefill.append(now[0] - before[0])
        decode.append(now[1] - before[1])
        before = now
        print(f"{i + 1}/{len(prompts)}: {tokens} tokens, {time.monotonic() - start:.0f} s", flush=True)
        np.savez_compressed(args.output, prefill=np.array(prefill, dtype=np.int32),
                            decode=np.array(decode, dtype=np.int32))


def evaluate(args: argparse.Namespace) -> None:
    """Print the cold share of a ranking and of rankings made from the recorded conversations."""
    with np.load(args.counts) as data:
        per = data["decode"].astype(np.int64)
    base = read_counts(args.base)[1] if args.base else None
    for hot in args.hot:
        print(f"{hot} experts per block in VRAM: share of the decode steps' expert uses outside of it")
        if args.rankings:
            print(f"  {args.rankings}: {cold_share(load_rankings(args.rankings), per.sum(axis=0), hot):.4f}")
        print(f"  from the other conversations (cross-validated): {cross_validate(per, None, 0, hot):.4f}")
        if base is not None:
            for weight in (0.5, 1, 2, 3, 5):
                print(f"  the same with --base weighted {weight}: {cross_validate(per, base, weight, hot):.4f}")
        total = per.sum(axis=0)
        print(f"  from the same conversations (a lower bound): {cold_share(rank(total), total, hot):.4f}")


def write_ranking(args: argparse.Namespace) -> None:
    """Write a rankings.json from the recorded conversations and the base counts."""
    with np.load(args.counts) as data:
        counts = normalized(data["decode"].astype(np.int64).sum(axis=0))
    if args.base:
        counts = counts + args.weight * normalized(read_counts(args.base)[1])
    lines = (f"\"{b}\": {json.dumps(r.tolist(), separators=(",", ":"))}" for b, r in enumerate(rank(counts)))
    args.output.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def main() -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("record", help="run the conversations and save the counts of each one")
    p.add_argument("--url", default="http://localhost:9931")
    p.add_argument("--env-file", type=Path, required=True, help="file with LLAMA_API_KEY")
    p.add_argument("--usage", type=Path, required=True, help="the file that the server writes (NEMOCHONK_USAGE)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=700, help="most tokens per answer")
    p.add_argument("--limit", type=int, default=None, help="number of conversations (default: all)")
    guard.add_arguments(p)
    p.set_defaults(run=record)
    p = commands.add_parser("evaluate", help="compare rankings on conversations that they were not made from")
    p.add_argument("counts", type=Path)
    p.add_argument("--rankings", type=Path, help="the ranking in use")
    p.add_argument("--base", type=Path, help="counts of other text (prefill and decode, [blocks, experts])")
    p.add_argument("--hot", type=int, nargs="+", default=[104])
    p.set_defaults(run=evaluate)
    p = commands.add_parser("rank", help="write a rankings.json")
    p.add_argument("counts", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--weight", type=float, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(run=write_ranking)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
