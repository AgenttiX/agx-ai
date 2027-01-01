r"""Compare the retrieval quality of embedding models on a document corpus, e.g. the chunks of a PaperQA2 index.

PaperQA2 embeds the chunks of the papers and the question, and gives the ``evidence_k`` (default 10) chunks that are
most similar to the question to the LLM for summarizing. If the right chunk is not among them, the LLM never sees it.
This script measures how often that happens for a given embedding model, on the actual corpus:

1. ``questions``: a random sample of the chunks is given to an LLM, which writes one specific question that the chunk
   answers (or skips the chunk, e.g. a reference list or a title page). This is done once; the questions are stored
   in a JSON lines file and reused for every embedding model.
2. ``eval``: all chunks and all questions are embedded with the model of an embedding server, and the chunks are
   ranked by cosine similarity to each question. The result is the recall at 1, 5 and 10 (how often the chunk that
   the question was written from is among the top k) and the mean reciprocal rank (MRR). The questions are embedded
   as they are, without an instruction prefix, as PaperQA2 does, unless a prompt is given: ``--query-prefix`` and
   ``--doc-prefix`` for text models (e.g. Qwen3-Embedding's ``Instruct: ...\nQuery:``), ``--chat`` for models that
   take a conversation with an instruction as the system message (Qwen3-VL-Embedding), sent as ``messages`` so that
   the server applies the model's own chat template.
3. ``rerank``: a reranker server reorders the top ``--rerank-k`` chunks of an ``eval`` run (``--candidates-out``)
   for each question, as a second stage would. The recall is that of the reranked list (chunks below the top k keep
   their order), and the time is that of the reranking.
4. ``compare``: the paired difference of two runs with ``--candidates-out`` on the same
   questions, with a bootstrap confidence interval: the standard error of R@k with a few hundred questions is 2-3
   points, more than most differences between models, but the questions that both get right do not vary.

The input chunks are a JSON lines file with a ``text`` field per line. For a PaperQA2 index, they can be exported from
the pickled documents in ``<index>/docs/`` (see ``vllm-rtx-a4000/README.md``).

Examples:
    uv run -m agx_ai.benchmark.embedding_retrieval_eval questions --chunks chunks.jsonl --out questions.jsonl --n 200 \
        --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env
    uv run -m agx_ai.benchmark.embedding_retrieval_eval eval --chunks chunks.jsonl --questions questions.jsonl \
        --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --label "Qwen3-Embedding-8B FP8" \
        --candidates-out emb8b.json
    uv run -m agx_ai.benchmark.embedding_retrieval_eval rerank --chunks chunks.jsonl --questions questions.jsonl \
        --candidates emb8b.json --url http://localhost:9934 --env-file llama-cpp/llama-cpp.env --rerank-k 20 \
        --label "Qwen3-Embedding-8B FP8 + Qwen3-Reranker-4B" --candidates-out rerank.json
    uv run -m agx_ai.benchmark.embedding_retrieval_eval compare emb8b.json rerank.json

The results of ``eval`` and ``rerank`` are appended to ``results/<hostname>-embedding.jsonl``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
from pathlib import Path
import random
import sys
import time
from typing import Any
import urllib.request

import numpy as np

from agx_ai.benchmark import RESULTS_DIR, guard
from agx_ai.benchmark.bench_http import host_name, read_env_key

QUESTION_PROMPT = """Below is an excerpt of a document (e.g. a paper, documentation or source code). Write one \
specific question that this excerpt answers, as someone would ask it when searching a library of such documents on the \
topic. The question must be answerable from this excerpt alone, must not refer to "the excerpt", "the paper", \
"the code" or "the authors", and should name the concepts involved instead of quoting long phrases. If the excerpt \
is only a reference list, a title page, author affiliations, acknowledgements or otherwise has no substantive content, \
answer only SKIP.

Excerpt:
{text}

Answer with the question only."""


def post(url: str, path: str, payload: dict[str, Any], api_key: str | None, timeout: float = 600) -> dict[str, Any]:
    """POST a JSON request and return the JSON response."""
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def get_model(url: str, api_key: str | None) -> str:
    """The id of the first model of a server."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())["data"][0]["id"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON lines file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def clean_question(text: str) -> str:
    """The question without Markdown headings (e.g. Qwen4's "# Question") and surrounding quotes."""
    lines = [line.strip() for line in text.splitlines()]
    return " ".join(line for line in lines if line and not line.startswith("#")).strip().strip('"')


def make_questions(args: argparse.Namespace, api_key: str | None) -> None:
    """Write one question per sampled chunk with an LLM."""
    chunks = load_jsonl(args.chunks)
    model = args.model or get_model(args.url, api_key)
    indices = random.Random(args.seed).sample(range(len(chunks)), min(args.n, len(chunks)))

    def ask(i: int) -> dict[str, Any] | None:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": QUESTION_PROMPT.format(text=chunks[i]["text"])}],
            "max_tokens": 200,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        text = clean_question(post(args.url, "/v1/chat/completions", payload, api_key)["choices"][0]["message"]
                              ["content"] or "")
        if not text or "SKIP" in text or "?" not in text:
            return None
        return {"chunk": i, "question": text}

    with ThreadPoolExecutor(args.concurrency) as pool:
        results = [r for r in pool.map(ask, indices) if r]
    with args.out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(results)} questions from {len(indices)} chunks ({model}) -> {args.out}")


def embed(url: str, model: str, texts: list[str], api_key: str | None, batch: int, concurrency: int,
          prefix: str = "", instruction: str | None = None) -> np.ndarray:
    """Embed texts and return the L2-normalized embeddings as rows.

    The texts are sent in batches with ``prefix`` prepended, or, with an ``instruction``, one conversation per request
    (the instruction as the system message, the text as the user message, the chat template of the server's model
    with the generation prompt and the tokenizer's special tokens, as Qwen3-VL-Embedding's reference implementation
    tokenizes it).
    """
    if instruction is not None:
        def run_chat(text: str) -> list[list[float]]:
            messages = [{"role": "system", "content": [{"type": "text", "text": instruction}]},
                        {"role": "user", "content": [{"type": "text", "text": text}]}]
            payload = {"model": model, "messages": messages, "encoding_format": "float",
                       "add_generation_prompt": True, "add_special_tokens": True}
            return [post(url, "/v1/embeddings", payload, api_key)["data"][0]["embedding"]]

        with ThreadPoolExecutor(concurrency) as pool:
            vectors = [v for vs in pool.map(run_chat, texts) for v in vs]
    else:
        batches = [[prefix + t for t in texts[i : i + batch]] for i in range(0, len(texts), batch)]

        def run(b: list[str]) -> list[list[float]]:
            data = post(url, "/v1/embeddings", {"model": model, "input": b, "encoding_format": "float"}, api_key)
            return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]

        with ThreadPoolExecutor(concurrency) as pool:
            vectors = [v for vs in pool.map(run, batches) for v in vs]
    out = np.asarray(vectors, dtype=np.float32)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def metrics(ranks: np.ndarray) -> dict[str, float]:
    """Recall at 1, 5 and 10 and the mean reciprocal rank from the 0-based ranks of the source chunks."""
    return {
        "recall_at_1": round(float((ranks < 1).mean()), 3),
        "recall_at_5": round(float((ranks < 5).mean()), 3),
        "recall_at_10": round(float((ranks < 10).mean()), 3),
        "mrr": round(float((1 / (ranks + 1)).mean()), 3),
    }


def write_candidates(path: Path, questions: list[dict[str, Any]], ranks: np.ndarray, top: np.ndarray) -> None:
    """Store the rank of each question's source chunk and its top chunks, for ``rerank`` and ``compare``."""
    rows = [{"chunk": int(q["chunk"]), "rank": int(r), "top": [int(c) for c in t]}
            for q, r, t in zip(questions, ranks, top, strict=True)]
    path.write_text(json.dumps(rows) + "\n", encoding="utf-8")


def save_result(args: argparse.Namespace, result: dict[str, Any]) -> None:
    """Append a result to the results file."""
    output = args.output or RESULTS_DIR / f"{result['host']}-embedding.jsonl"
    with output.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def evaluate(args: argparse.Namespace, api_key: str | None) -> None:
    """Embed the chunks and the questions and measure how well the source chunks are retrieved."""
    chunks = load_jsonl(args.chunks)
    questions = load_jsonl(args.questions)
    model = args.model or get_model(args.url, api_key)
    start = time.perf_counter()
    chunk_vecs = embed(args.url, model, [c["text"] for c in chunks], api_key, args.batch, args.concurrency,
                       args.doc_prefix, args.doc_instruction if args.chat else None)
    chunk_s = time.perf_counter() - start
    query_vecs = embed(args.url, model, [q["question"] for q in questions], api_key, args.batch, args.concurrency,
                       args.query_prefix, args.query_instruction if args.chat else None)
    if args.dims:
        # Matryoshka truncation, re-normalized
        chunk_vecs = chunk_vecs[:, : args.dims] / np.linalg.norm(chunk_vecs[:, : args.dims], axis=1, keepdims=True)
        query_vecs = query_vecs[:, : args.dims] / np.linalg.norm(query_vecs[:, : args.dims], axis=1, keepdims=True)
    sims = query_vecs @ chunk_vecs.T
    target = np.array([q["chunk"] for q in questions])
    # Rank of the source chunk: the number of chunks that are more similar than it (0 = first)
    ranks = (sims > sims[np.arange(len(questions)), target][:, None]).sum(axis=1)
    result = {
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": host_name(name=args.hostname),
        "label": args.label,
        "url": args.url,
        "model": model,
        "dimension": int(chunk_vecs.shape[1]),
        "chunks": len(chunks),
        "questions": len(questions),
        **metrics(ranks),
        "chunk_embedding_s": round(chunk_s, 1),
        "query_prefix": args.query_prefix,
        "doc_prefix": args.doc_prefix,
        **({"query_instruction": args.query_instruction, "doc_instruction": args.doc_instruction} if args.chat else {}),
    }
    save_result(args, result)
    if args.candidates_out:
        write_candidates(args.candidates_out, questions, ranks, np.argsort(-sims, axis=1, kind="stable")[:, :100])
    print(f"| {args.label or model} | {result['recall_at_1']} | {result['recall_at_5']} | {result['recall_at_10']} "
          f"| {result['mrr']} | {result['dimension']} | {chunk_s:.0f} s |")


def rerank(args: argparse.Namespace, api_key: str | None) -> None:
    """Rerank the top chunks of an embedding run with a reranker server (vLLM's ``/rerank``)."""
    chunks = load_jsonl(args.chunks)
    questions = load_jsonl(args.questions)
    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    if [c["chunk"] for c in candidates] != [q["chunk"] for q in questions]:
        raise SystemExit(f"{args.candidates} is not from {args.questions}")
    model = args.model or get_model(args.url, api_key)
    k = args.rerank_k

    def run(i: int) -> list[int]:
        top = candidates[i]["top"][:k]
        payload: dict[str, Any] = {"model": model, "query": questions[i]["question"],
                                   "documents": [chunks[c]["text"] for c in top]}
        if args.instruction:
            payload["instruction"] = args.instruction
        results = post(args.url, "/rerank", payload, api_key)["results"]
        order = sorted(results, key=lambda r: -r["relevance_score"])
        return [top[r["index"]] for r in order] + candidates[i]["top"][k:]

    start = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        reranked = list(pool.map(run, range(len(questions))))
    rerank_s = time.perf_counter() - start
    ranks = []
    for c, order in zip(candidates, reranked, strict=True):
        # A source chunk below the stored list keeps the rank that the embedding gave it.
        ranks.append(order.index(c["chunk"]) if c["chunk"] in order else c["rank"])
    ranks_arr = np.array(ranks)
    result = {
        "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": host_name(name=args.hostname),
        "label": args.label,
        "url": args.url,
        "reranker": model,
        "rerank_k": k,
        "chunks": len(chunks),
        "questions": len(questions),
        "embedding": metrics(np.array([c["rank"] for c in candidates])),
        **metrics(ranks_arr),
        "rerank_s": round(rerank_s, 1),
    }
    save_result(args, result)
    if args.candidates_out:
        write_candidates(args.candidates_out, questions, ranks_arr, np.array([r[:100] for r in reranked]))
    print(f"| {args.label or model} | {result['recall_at_1']} | {result['recall_at_5']} | {result['recall_at_10']} "
          f"| {result['mrr']} | top {k} | {rerank_s:.0f} s |")


def compare(args: argparse.Namespace) -> None:
    """Print the paired differences (b - a) of R@1, R@5, R@10 and MRR with 95 % bootstrap intervals."""
    a = np.array([c["rank"] for c in json.loads(args.a.read_text(encoding="utf-8"))])
    b = np.array([c["rank"] for c in json.loads(args.b.read_text(encoding="utf-8"))])
    if a.shape != b.shape:
        raise SystemExit("the runs have different numbers of questions")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), size=(args.bootstrap, len(a)))
    print("| Metric | A | B | B - A | 95 % interval | B better / worse |")
    print("|---|---|---|---|---|---|")
    for name, f in (("R@1", lambda r: r < 1), ("R@5", lambda r: r < 5), ("R@10", lambda r: r < 10),
                    ("MRR", lambda r: 1 / (r + 1))):
        fa, fb = f(a).astype(float), f(b).astype(float)
        d = fb - fa
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        print(f"| {name} | {fa.mean():.3f} | {fb.mean():.3f} | {d.mean():+.3f} | {lo:+.3f} to {hi:+.3f} "
              f"| {int((d > 0).sum())} / {int((d < 0).sum())} |")


def main() -> None:
    """Parse the arguments and run the command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("questions", "eval", "rerank"):
        p = sub.add_parser(name)
        p.add_argument("--chunks", type=Path, required=True, help="JSON lines file with a 'text' field per chunk")
        p.add_argument("--url", required=True,
                       help="server base URL (LLM for questions, embedding model for eval, reranker for rerank)")
        p.add_argument("--api-key", help="API key, if the server was started with one")
        p.add_argument("--env-file", type=Path, help="read the key from LLAMA_API_KEY=... in this file")
        p.add_argument("--model", help="model id (default: the first model of the server)")
        p.add_argument("--concurrency", type=int, default=4, help="concurrent requests (default %(default)s)")
        guard.add_arguments(p)
    q = sub.choices["questions"]
    q.add_argument("--out", type=Path, required=True, help="JSON lines file for the questions")
    q.add_argument("--n", type=int, default=200, help="chunks to sample (default %(default)s)")
    q.add_argument("--seed", type=int, default=1, help="random seed of the sample (default %(default)s)")
    for name in ("eval", "rerank"):
        p = sub.choices[name]
        p.add_argument("--questions", type=Path, required=True, help="JSON lines file written by 'questions'")
        p.add_argument("--label", default="", help="free-text label stored with the result")
        p.add_argument("--hostname", help="hostname for the results file (default from agx_ai.info.hostname)")
        p.add_argument("--output", type=Path,
                       help="JSON lines file to append to (default results/<host>-embedding.jsonl)")
        p.add_argument("--candidates-out", type=Path,
                       help="JSON file for the rank of each source chunk and the top 100 chunks (rerank, compare)")
    e = sub.choices["eval"]
    e.add_argument("--batch", type=int, default=8, help="texts per embedding request (default %(default)s)")
    e.add_argument("--dims", type=int, help="truncate the embeddings to this dimension (Matryoshka models)")
    e.add_argument("--query-prefix", default="", help="text before each question (e.g. 'Instruct: ...\\nQuery:')")
    e.add_argument("--doc-prefix", default="", help="text before each chunk (e.g. 'title: none | text: ')")
    e.add_argument("--chat", action="store_true",
                   help="send each text as a conversation with an instruction as the system message")
    e.add_argument("--query-instruction", default="Retrieve text relevant to the user's query.",
                   help="system message of the questions with --chat (default: %(default)r)")
    e.add_argument("--doc-instruction", default="Represent the user's input.",
                   help="system message of the chunks with --chat (default: %(default)r)")
    r = sub.choices["rerank"]
    r.add_argument("--candidates", type=Path, required=True, help="the --candidates-out file of an eval run")
    r.add_argument("--rerank-k", type=int, default=20, help="chunks to rerank per question (default %(default)s)")
    r.add_argument("--instruction", help="the reranker's instruction, if the server takes one")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path, help="--candidates-out file of run A")
    c.add_argument("b", type=Path, help="--candidates-out file of run B")
    c.add_argument("--bootstrap", type=int, default=10000, help="bootstrap samples (default %(default)s)")
    args = parser.parse_args()
    if args.command == "compare":
        compare(args)
        return
    guard.start(args)
    api_key = args.api_key or (read_env_key(args.env_file) if args.env_file else None)
    if args.command == "questions":
        make_questions(args, api_key)
    elif args.command == "eval":
        evaluate(args, api_key)
    else:
        rerank(args, api_key)


if __name__ == "__main__":
    sys.exit(main())
