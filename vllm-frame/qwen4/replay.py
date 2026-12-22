"""The replay test of the decoding steps (README.md: "the replay").

Greedy reference answers to 7 chat prompts, fed back token by token through decoding steps with vLLM's trace
replay, compared by their top-20 log-probabilities.

The server needs `--enable-trace-replay --enable-scale-out` (for /inference/v1/generate) and no speculative decoding
(requests with log-probabilities get no drafts).
    python3 replay.py ref [URL]     # make the reference (replay_reference.json; the one of 2026-12-11 is gzipped here)
    python3 replay.py LABEL [URL]   # replay it: ms per token, the mean KL divergence, changed top tokens, the NLL
    python3 replay.py LABEL [URL] --drafts DUMP  # through verification steps (below)
With --drafts, the server (n-gram speculative decoding) has FRAME_TRACE_DUMP=DUMP (a path that both see): the
drafts are the reference's next FRAME_TRACE_DRAFTS tokens, all accepted, and the server writes the log-probabilities
of every row to DUMP (agx_ai/vllm/frame/cpu_mtp.py). The drafted rows are also reported on their own.
If the server has an API key, give it in the environment variable LLAMA_API_KEY.
The reference of 2026-12-11 (old code, nothing skipped) against itself: mean KL 0.059, 5.8 % changed, NLL 0.197.
"""

import gzip
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any
import urllib.request

MODEL = "qwen/qwen4-35b-a3b"
PROMPTS = [
    "Explain how a suspension bridge carries its load, step by step.",
    "Kirjoita lyhyt tarina majakanvartijasta, joka löytää viestin pullosta.",
    "Write a Python class for an LRU cache with a time-to-live per entry, with type hints and tests.",
    "A train leaves at 14:35 and travels 240 km at 96 km/h, then waits 12 minutes and returns at 80 km/h. "
    "When is it back? Show the steps.",
    "Compare the causes of the French and the Russian revolutions in a table, then summarize.",
    "Write a bash script that finds duplicate files by hash below a directory, and explain each line.",
    "Summarize the plot of Hamlet for a teenager, with a list of the main characters.",
]
TOKENS = 300
HERE = Path(__file__).resolve().parent


def post(url: str, path: str, body: dict[str, Any]) -> Any:
    """POST a JSON body, the parsed answer."""
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("LLAMA_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url + path, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def generate(url: str, ids: list[int], trace: list[int] | None, n: int) -> tuple[list[int], list[dict[str, float]]]:
    """Greedy tokens (or the trace's) and the top-20 log-probabilities at each position."""
    sp: dict[str, Any] = {"temperature": 0, "max_tokens": n, "logprobs": 20, "ignore_eos": True}
    if trace:
        sp["trace_decode_token_ids"] = trace
    c = post(url, "/inference/v1/generate", {"model": MODEL, "token_ids": ids, "sampling_params": sp})["choices"][0]
    lp = [{str(t["token_id"]): t["logprob"] for t in e["top_logprobs"]} for e in c["logprobs"]["content"]]
    return c["token_ids"], lp


def kl(a: dict[str, float], b: dict[str, float]) -> float:
    """KL(a || b) over a's top 20 and the rest of the mass; b's missing tokens below its smallest value."""
    floor = min(b.values()) - 0.5
    rest_a = max(0.0, 1 - sum(math.exp(v) for v in a.values()))
    rest_b = max(1e-9, 1 - sum(math.exp(b.get(k, floor)) for k in a))
    d = sum(math.exp(v) * (v - b.get(k, floor)) for k, v in a.items())
    return max(0.0, d + (rest_a * math.log(rest_a / rest_b) if rest_a > 1e-6 else 0.0))


def generate_dumped(url: str, ids: list[int], trace: list[int], dump: Path) -> list[tuple[int, dict[str, float]]]:
    """The rows of the server's dump for the trace (see --drafts): the step's row and the log-probabilities."""
    dump.write_text("")
    sp = {"temperature": 0, "max_tokens": len(trace), "ignore_eos": True, "trace_decode_token_ids": trace}
    c = post(url, "/inference/v1/generate", {"model": MODEL, "token_ids": ids, "sampling_params": sp})["choices"][0]
    assert c["token_ids"] == trace
    rows: dict[int, tuple[int, dict[str, float]]] = {}
    for line in dump.read_text().splitlines():
        e = json.loads(line)
        i = e["pos"] - (len(ids) - 1)
        if 0 <= i < len(trace):
            rows[i] = (e["row"], e["lp"])
    assert sorted(rows) == list(range(len(trace))), f"{len(rows)} of {len(trace)} positions dumped"
    return [rows[i] for i in range(len(trace))]


def main() -> None:
    """Make or replay the reference."""
    args = sys.argv[1:]
    dump = None
    if "--drafts" in args:
        k = args.index("--drafts")
        dump = Path(args[k + 1])
        del args[k : k + 2]
    label = args[0]
    url = args[1] if len(args) > 1 else "http://127.0.0.1:9941"
    path = HERE / "replay_reference.json"
    if label == "ref":
        out = []
        for p in PROMPTS:
            ids = post(url, "/tokenize", {"model": MODEL, "messages": [{"role": "user", "content": p}],
                                          "add_generation_prompt": True,
                                          "chat_template_kwargs": {"enable_thinking": False}})["tokens"]
            tokens, _ = generate(url, ids, None, TOKENS)
            out.append({"prompt": ids, "tokens": tokens})
        for o in out:
            _, o["lp"] = generate(url, o["prompt"], o["tokens"], TOKENS)
        path.write_text(json.dumps(out))
        print(f"saved {path}")
        return
    ref = json.loads(path.read_text() if path.exists() else gzip.decompress(
        (HERE / "replay_reference.json.gz").read_bytes()).decode())
    elapsed, kls, changed, nll, ref_nll = 0.0, [], 0, [], []
    drafted: list[float] = []
    for o in ref:
        generate(url, o["prompt"], o["tokens"][:1], 1)  # warm-up
        t0 = time.time()
        if dump is None:
            tokens, lp = generate(url, o["prompt"], o["tokens"], TOKENS)
            assert tokens == o["tokens"]
            step_rows = [0] * len(lp)
        else:
            step_rows, lp = map(list, zip(*generate_dumped(url, o["prompt"], o["tokens"], dump), strict=True))
        elapsed += time.time() - t0
        for i, (a, b) in enumerate(zip(o["lp"], lp, strict=True)):
            kls.append(kl(a, b))
            if step_rows[i]:
                drafted.append(kls[-1])
            changed += max(a, key=a.__getitem__) != max(b, key=b.__getitem__)
            tok = str(o["tokens"][i])
            nll.append(-b.get(tok, min(b.values()) - 0.5))
            ref_nll.append(-a.get(tok, -20))
    s = sorted(kls)
    print(f"QUAL {label}: {1000 * elapsed / len(kls):.1f} ms/token incl. prompts, positions {len(kls)}, "
          f"mean KL {statistics.mean(kls):.4f}, median {s[len(s) // 2]:.1e}, p99 {s[int(0.99 * len(s))]:.3f}, "
          f"top token changed {changed} ({100 * changed / len(kls):.1f} %), "
          f"NLL of the reference text {statistics.mean(nll):.4f} (reference {statistics.mean(ref_nll):.4f})")
    if drafted:
        print(f"  rows after drafted tokens: {len(drafted)}, mean KL {statistics.mean(drafted):.4f}; "
              f"the first rows of the steps: {len(kls) - len(drafted)}, "
              f"mean KL {(sum(kls) - sum(drafted)) / max(1, len(kls) - len(drafted)):.4f}")


if __name__ == "__main__":
    main()
