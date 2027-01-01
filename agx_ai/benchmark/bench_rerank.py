r"""Measure the speed of a reranker server (vLLM's ``/rerank``): the time to rerank the candidates of a question.

A retrieval pipeline reranks the top k chunks of the embedding search for each question (e.g. 20 chunks of ~600
tokens, see ``embedding_retrieval_eval.py rerank``). This sends such requests without a corpus: each question gets
``--docs`` documents of about ``--doc-tokens`` tokens (with the words per token of the server's ``/tokenize``), cut
from the Markdown files of this repository (different documents for every question, so that the prefix cache is not
hit; a random ``cache_salt`` is sent too), and reports the time per question and the throughput in prompt tokens per
second (the query, the documents and the template, as counted by the server's ``usage``). ``--concurrency`` sends that
many questions at once, as several users or agents would. ``--image-size`` adds an image to each document, and
``--embed`` sends the documents to an embedding server instead, one by one.

Examples:
    uv run -m agx_ai.benchmark.bench_rerank --url http://localhost:9934 --env-file llama-cpp/llama-cpp.env \
        --questions 8 --docs 20 --doc-tokens 600 --label "Qwen3-VL-Reranker-2B CPU"
    uv run -m agx_ai.benchmark.bench_rerank --url http://localhost:9934 --env-file llama-cpp/llama-cpp.env \
        --concurrency 4

The results are appended to ``results/<hostname>-embedding.jsonl``, with those of ``embedding_retrieval_eval.py``.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
from pathlib import Path
import statistics
import time
from typing import Any
import uuid

from agx_ai.benchmark import RESULTS_DIR, guard
from agx_ai.benchmark.bench_http import host_name, read_env_key, synthetic_png
from agx_ai.benchmark.embedding_retrieval_eval import get_model, post

REPO = Path(__file__).resolve().parents[2]
QUERIES = [
    "How do I start the embedding server?",
    "Which settings make vLLM faster on the CPU?",
    "What limits the context size on a small GPU?",
    "How is the reranker's score computed from the logits?",
]


def corpus_words(root: Path = REPO, limit: int = 400_000) -> list[str]:
    """The words of the README files of the repository, in a fixed order (deterministic documents)."""
    words: list[str] = []
    for path in sorted(root.glob("*/README.md")):
        words.extend(path.read_text(encoding="utf-8").split())
        if len(words) >= limit:
            break
    return words


def make_documents(words: list[str], n: int, n_words: int, offset: int) -> list[str]:
    """``n`` documents of ``n_words`` consecutive words each, starting at word ``offset`` (wrapping around)."""
    if not words:
        raise ValueError("no words for the documents")
    docs = []
    for i in range(n):
        start = (offset + i * n_words) % len(words)
        chunk = (words[start:] + words[:start])[:n_words] if start + n_words > len(words) \
            else words[start:start + n_words]
        docs.append(" ".join(chunk))
    return docs


def words_per_token(url: str, api_key: str | None, model: str, words: list[str], sample: int = 4000) -> float:
    """The words per token of the documents' text with the server's tokenizer (vLLM's ``/tokenize``)."""
    text = " ".join(words[:sample])
    tokens = post(url, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False}, api_key)["tokens"]
    return min(sample, len(words)) / max(1, len(tokens))


def image_content(text: str, size: tuple[int, int], seed: int) -> list[dict[str, Any]]:
    """The content parts of a document with a synthetic PNG image and a text."""
    url = "data:image/png;base64," + base64.b64encode(synthetic_png(*size, seed=seed)).decode()
    return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]


def embed_once(url: str, api_key: str | None, model: str, docs: list[Any]) -> tuple[float, int]:
    """Embed ``docs`` (texts or content parts) one by one; returns the wall time and the prompt tokens."""
    tokens = 0
    start = time.perf_counter()
    for doc in docs:
        resp = post(url, "/v1/embeddings", {
            "model": model, "messages": [{"role": "user", "content": doc}], "cache_salt": uuid.uuid4().hex}, api_key)
        tokens += int((resp.get("usage") or {}).get("total_tokens") or 0)
    return time.perf_counter() - start, tokens


def rerank_once(url: str, api_key: str | None, model: str, query: str, docs: list[Any]) -> tuple[float, int]:
    """Rerank ``docs`` for ``query``; returns the wall time and the prompt tokens reported by the server."""
    payload = {"model": model, "query": query, "documents": docs, "cache_salt": uuid.uuid4().hex}
    start = time.perf_counter()
    resp = post(url, "/rerank", payload, api_key)
    wall = time.perf_counter() - start
    if len(resp["results"]) != len(docs):
        raise RuntimeError(f"expected {len(docs)} results, got {len(resp['results'])}")
    return wall, int((resp.get("usage") or {}).get("total_tokens") or 0)


def run(args: argparse.Namespace, api_key: str | None) -> dict[str, Any]:
    """Send the questions and summarize the timings."""
    model = args.model or get_model(args.url, api_key)
    words = corpus_words()
    n_words = max(1, round(args.doc_tokens * words_per_token(args.url, api_key, model, words)))
    jobs: list[tuple[str, list[Any]]] = [
        (QUERIES[i % len(QUERIES)], make_documents(words, args.docs, n_words, (i + 1) * 7919 * n_words))
        for i in range(args.warmup + args.questions)]
    if args.image_size:
        width, height = (int(v) for v in args.image_size.lower().split("x"))
        # vLLM's /rerank takes the content parts in an object, /v1/embeddings in a message
        for i, (_, docs) in enumerate(jobs):
            for j, doc in enumerate(docs):
                parts = image_content(doc, (width, height), i * args.docs + j)
                docs[j] = parts if args.embed else {"content": parts}

    def once(job: tuple[str, list[Any]]) -> tuple[float, int]:
        if args.embed:
            return embed_once(args.url, api_key, model, job[1])
        return rerank_once(args.url, api_key, model, *job)

    for job in jobs[:args.warmup]:
        once(job)
    start = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        timings = list(pool.map(once, jobs[args.warmup:]))
    wall = time.perf_counter() - start
    walls = [t for t, _ in timings]
    tokens = sum(n for _, n in timings)
    return {
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": host_name(name=args.hostname),
        "test": "embed" if args.embed else "rerank",
        "label": args.label,
        "url": args.url,
        "model": model,
        "questions": args.questions,
        "docs": args.docs,
        "doc_tokens": args.doc_tokens,
        "image_size": args.image_size,
        "concurrency": args.concurrency,
        "prompt_tokens": tokens,
        "s_per_question_median": round(statistics.median(walls), 2),
        "s_per_question_max": round(max(walls), 2),
        "wall_s": round(wall, 1),
        "tokens_per_s": round(tokens / wall, 1),
    }


def main() -> None:
    """Parse the arguments, run the benchmark and append the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="reranker server base URL")
    parser.add_argument("--api-key", help="API key, if the server was started with one")
    parser.add_argument("--env-file", type=Path, help="read the key from LLAMA_API_KEY=... in this file")
    parser.add_argument("--model", help="model id (default: the first model of the server)")
    parser.add_argument("--questions", type=int, default=8, help="questions to time (default %(default)s)")
    parser.add_argument("--docs", type=int, default=20, help="documents per question (default %(default)s)")
    parser.add_argument("--doc-tokens", type=int, default=600,
                        help="approximate tokens per document (default %(default)s)")
    parser.add_argument("--image-size", metavar="WIDTHxHEIGHT",
                        help="also put a synthetic image of this size in each document (for multimodal models)")
    parser.add_argument("--embed", action="store_true",
                        help="embed the documents one by one (/v1/embeddings) instead of reranking them")
    parser.add_argument("--concurrency", type=int, default=1, help="questions at once (default %(default)s)")
    parser.add_argument("--warmup", type=int, default=1, help="untimed questions first (default %(default)s)")
    parser.add_argument("--label", default="", help="free-text label stored with the result")
    parser.add_argument("--hostname", help="hostname for the results file (default from agx_ai.utils.hostname)")
    parser.add_argument("--output", type=Path,
                        help="JSON lines file to append to (default results/<host>-embedding.jsonl)")
    guard.add_arguments(parser)
    args = parser.parse_args()
    guard.start(args)
    api_key = args.api_key or (read_env_key(args.env_file) if args.env_file else None)
    result = run(args, api_key)
    output = args.output or RESULTS_DIR / f"{result['host']}-embedding.jsonl"
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"| {result['label']} | {result['docs']} x ~{result['doc_tokens']} tokens, concurrency "
          f"{result['concurrency']} | {result['s_per_question_median']} s per question (max "
          f"{result['s_per_question_max']}) | {result['tokens_per_s']} t/s |")


if __name__ == "__main__":
    main()
