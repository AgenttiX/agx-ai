r"""Compare the embeddings of a server with those of a reference server, text by text.

A fast embedding server can still be wrong: vLLM v0.32.0 and v0.33.0 gave EmbeddingGemma 2 a causal attention mask on
the CPU (cosine similarity 0.77-0.93 with sentence-transformers, ../../vllm-zen2-embeddinggemma2/README.md), and a
quantized or FP16 checkpoint changes the vectors slightly. This embeds a fixed set of texts of 5 to ~3000 tokens (short
queries, several languages, code, and long documents beyond a 512-token sliding window) with both servers and prints
the cosine similarity of each pair. The reference can be a live server or a file saved with ``--save``.

Examples:
    # The CPU server of vllm-zen2-embeddinggemma2 (matches sentence-transformers) as the reference
    uv run -m agx_ai.benchmark.embedding_compare --url http://localhost:9933 --save ref-embeddinggemma2.json \
        --env-file llama-cpp/llama-cpp.env
    uv run -m agx_ai.benchmark.embedding_compare --url http://localhost:9933 --reference ref-embeddinggemma2.json \
        --env-file llama-cpp/llama-cpp.env
    # A reference with sentence-transformers in FP32 on the CPU (the "embedding" extra), without a server: the texts
    # without the model's prompts, as the server gets them
    uv run --extra embedding -m agx_ai.benchmark.embedding_compare --sentence-transformers google/embeddinggemma-2 \
        --save ref-embeddinggemma2.json
"""

import argparse
import importlib
import json
import math
import os
import pathlib
import urllib.request

from agx_ai.benchmark import guard

REPO = pathlib.Path(__file__).resolve().parents[2]


def texts() -> list[str]:
    """The texts to embed: short and long, prose, code and several languages."""
    readme = (REPO / "agx_ai" / "benchmark" / "README.md").read_text(encoding="utf-8")
    code = (REPO / "agx_ai" / "benchmark" / "embedding_retrieval_eval.py").read_text(encoding="utf-8")
    return [
        "What is the capital of Finland?",
        "Mikä on Suomen pääkaupunki?",
        "Helsinki is the capital and most populous city of Finland, on the shore of the Gulf of Finland.",
        "Die Hauptstadt Finnlands ist Helsinki, die am Finnischen Meerbusen liegt.",
        "東京は日本の首都であり、世界最大の都市圏の一つです。",
        "def cosine(a, b):\n    return sum(x * y for x, y in zip(a, b)) / (norm(a) * norm(b))",
        "The mitochondrion is the powerhouse of the cell. " * 12,
        readme[:2000],
        readme[:6000],
        code[:12000],
    ]


def embed(url: str, api_key: str | None, model: str | None, inputs: list[str]) -> tuple[str, list[list[float]]]:
    """The embeddings of the inputs, one request per text (so that no batching differences enter)."""
    if model is None:
        req = urllib.request.Request(f"{url}/v1/models")
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=60) as resp:
            model = json.load(resp)["data"][0]["id"]
    vectors = []
    for text in inputs:
        body = json.dumps({"model": model, "input": [text]}).encode()
        req = urllib.request.Request(f"{url}/v1/embeddings", data=body, headers={"Content-Type": "application/json"})
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=600) as resp:
            vectors.append(json.load(resp)["data"][0]["embedding"])
    assert model is not None
    return model, vectors


def embed_sentence_transformers(model: str, inputs: list[str]) -> list[list[float]]:
    """The embeddings of sentence-transformers in FP32 on the CPU, one text at a time, without the model's prompts.

    Needs the ``embedding`` extra (``uv run --extra embedding``) and the model in the Hugging Face cache.
    """
    st = importlib.import_module("sentence_transformers")
    encoder = st.SentenceTransformer(model, device="cpu", model_kwargs={"dtype": "float32"})
    return [encoder.encode([text], prompt="", normalize_embeddings=True)[0].tolist() for text in inputs]


def cosine(a: list[float], b: list[float]) -> float:
    """The cosine similarity of two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def read_api_key(env_file: str | None) -> str | None:
    """LLAMA_API_KEY from the environment or from an env file, without printing it."""
    if env_file:
        for line in pathlib.Path(env_file).read_text(encoding="utf-8").splitlines():
            if line.startswith("LLAMA_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    return os.environ.get("LLAMA_API_KEY")


def main() -> None:
    """Embed the texts and save them or compare them with the reference."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="The server to test")
    source.add_argument(
        "--sentence-transformers", metavar="MODEL",
        help="Embed with sentence-transformers in FP32 on the CPU instead of a server (the embedding extra)",
    )
    parser.add_argument("--model", help="The model id (default: the first of /v1/models)")
    parser.add_argument("--env-file", help="A file with LLAMA_API_KEY (default: the environment variable)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", help="Save the embeddings to this JSON file (as a reference)")
    group.add_argument("--reference", help="A JSON file saved with --save to compare with")
    group.add_argument("--reference-url", help="A live reference server (with the same API key)")
    guard.add_arguments(parser)
    args = parser.parse_args()
    guard.start(args)

    api_key = read_api_key(args.env_file)
    inputs = texts()
    if args.sentence_transformers:
        model, vectors = args.sentence_transformers, embed_sentence_transformers(args.sentence_transformers, inputs)
    else:
        model, vectors = embed(args.url, api_key, args.model, inputs)
    if args.save:
        pathlib.Path(args.save).write_text(json.dumps({"model": model, "texts": inputs, "embeddings": vectors}))
        print(f"Saved {len(vectors)} embeddings of {model} ({len(vectors[0])} dimensions) to {args.save}")
        return
    if args.reference:
        ref = json.loads(pathlib.Path(args.reference).read_text(encoding="utf-8"))
        if ref["texts"] != inputs:
            raise SystemExit("The texts of the reference differ from those of this version of the script")
        ref_vectors = ref["embeddings"]
    else:
        _, ref_vectors = embed(args.reference_url, api_key, args.model, inputs)
    sims = [cosine(a, b) for a, b in zip(vectors, ref_vectors, strict=True)]
    for text, sim in zip(inputs, sims, strict=True):
        print(f"{sim:.6f}  {len(text):6d} chars  {text[:60]!r}")
    print(f"min {min(sims):.6f}, mean {sum(sims) / len(sims):.6f}")


if __name__ == "__main__":
    main()
