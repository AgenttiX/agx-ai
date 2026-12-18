r"""Check the servers of this configuration against transformers in FP32 on the CPU.

``query`` (on the host, with the servers running) sends conversations (texts of 30 to ~3000 tokens and an image, with
the instructions of the model card and ``"add_special_tokens": true``) to the embedding server, and stores their token
ids (from ``/tokenize``) and embeddings, and the reranker's scores for a query and four documents, in a JSON file.

``reference`` (in the vLLM CPU image, which has transformers) computes the same with
``Qwen3VLForConditionalGeneration`` in FP32: the last hidden state of the last token of the server's own token ids,
normalized (the image through the processor of the checkpoint), and for the reranker the sigmoid of
logit("yes") - logit("no") of the last token of the model card's prompt. It prints the cosine similarity of each
embedding and both scores.

Examples:
    uv run vllm-zen2-epyc-qwen3-embedding/check_reference.py query /tmp/server.json --env-file llama-cpp/llama-cpp.env
    docker run --rm --memory 24g -e HF_HUB_OFFLINE=1 -v /home/mika/.cache/huggingface/hub:/root/.cache/huggingface/hub \
        -v $PWD/vllm-zen2-epyc-qwen3-embedding:/s:ro -v /tmp:/data --entrypoint python3 \
        vllm/vllm-openai-cpu:v0.35.0-x86_64 -I /s/check_reference.py reference /data/server.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any
import urllib.request

EMBEDDING_MODEL = "Qwen/Qwen3-VL-Embedding-2B"
RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-2B"
QUERY_INSTRUCTION = "Retrieve text relevant to the user's query."
DOC_INSTRUCTION = "Represent the user's input."
RERANK_INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."
RERANK_QUERY = "What is the capital of Finland?"
REPO = Path(__file__).resolve().parents[1]


def post(url: str, body: dict[str, Any], api_key: str | None) -> dict[str, Any]:
    """POST a JSON request and return the JSON response."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def test_image() -> bytes:
    """A deterministic 800x600 PNG: stripes, a disc and a caption."""
    from PIL import Image, ImageDraw  # noqa: PLC0415 (only needed here)

    img = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(img)
    for x in range(0, 800, 40):
        draw.rectangle((x, 0, x + 20, 600), fill=(x % 255, 100, 200 - x % 200))
    draw.ellipse((200, 150, 600, 450), fill=(250, 200, 0))
    draw.text((300, 280), "Helsinki 2026", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def rerank_prompt(query: str, doc: str) -> str:
    """The reranker's prompt of the model card (as qwen3-vl-reranker.jinja renders it)."""
    return ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
            'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
            f"<Instruct>: {RERANK_INSTRUCTION}<Query>:{query}\n<Document>:{doc}<|im_end|>\n<|im_start|>assistant\n")


def query(args: argparse.Namespace) -> None:
    """Query the servers and store the token ids, embeddings and scores."""
    api_key = args.api_key
    if args.env_file:
        for line in args.env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("LLAMA_API_KEY="):
                api_key = line.split("=", 1)[1].strip().strip("'\"")
    readme = (REPO / "agx_ai" / "benchmark" / "README.md").read_text(encoding="utf-8")
    texts: list[tuple[str, str | None]] = [
        (QUERY_INSTRUCTION, "What is the capital of Finland?"),
        (QUERY_INSTRUCTION, "Mikä on Suomen pääkaupunki?"),
        (DOC_INSTRUCTION,
         "Helsinki is the capital and most populous city of Finland, on the shore of the Gulf of Finland."),
        (DOC_INSTRUCTION, "東京は日本の首都であり、世界最大の都市圏の一つです。"),
        (DOC_INSTRUCTION, "def cosine(a, b):\n    return sum(x * y for x, y in zip(a, b)) / (norm(a) * norm(b))"),
        (DOC_INSTRUCTION, readme[:2000]),
        (DOC_INSTRUCTION, readme[:12000]),
        (DOC_INSTRUCTION, None),  # the image
    ]
    png = test_image()
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    result: dict[str, Any] = {"items": [], "png": base64.b64encode(png).decode()}
    for instruction, text in texts:
        content = [{"type": "text", "text": text}] if text is not None else [
            {"type": "image_url", "image_url": {"url": url}}]
        body = {"model": EMBEDDING_MODEL, "add_generation_prompt": True, "add_special_tokens": True, "messages": [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content}]}
        ids = post(args.embedding_url + "/tokenize", body, api_key)["tokens"]
        vec = post(args.embedding_url + "/v1/embeddings", body, api_key)["data"][0]["embedding"]
        result["items"].append({"instruction": instruction, "text": text, "ids": ids, "embedding": vec})
    docs = ["Helsinki is the capital of Finland.", "Finland has many lakes.", "Stockholm is the capital of Sweden.",
            readme[:3000]]
    resp = post(args.reranker_url + "/rerank", {"model": RERANKER_MODEL, "query": RERANK_QUERY, "documents": docs},
                api_key)
    scores = [r["relevance_score"] for r in sorted(resp["results"], key=lambda r: r["index"])]
    result["rerank"] = {"query": RERANK_QUERY, "docs": docs, "scores": scores}
    args.file.write_text(json.dumps(result), encoding="utf-8")
    print("tokens:", [len(i["ids"]) for i in result["items"]], "rerank scores:", [round(s, 6) for s in scores])


def reference(args: argparse.Namespace) -> None:
    """Compute the embeddings and scores with transformers in FP32 and compare them with the stored ones."""
    from PIL import Image  # noqa: PLC0415
    import torch  # noqa: PLC0415 (in the vLLM image only)
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: PLC0415

    torch.set_num_threads(args.threads)
    data = json.loads(args.file.read_text(encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(EMBEDDING_MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(EMBEDDING_MODEL, dtype=torch.float32).eval()

    def pool(**inputs: Any) -> Any:
        with torch.no_grad():
            hidden = model.model(**inputs).last_hidden_state[0, -1]  # noqa: F821 (deleted only after the last call)
        return torch.nn.functional.normalize(hidden, dim=0)

    print("| Input | Tokens | Cosine similarity |")
    for item in data["items"]:
        if item["text"] is not None:
            ref = pool(input_ids=torch.tensor([item["ids"]]))
            label = item["text"][:40].replace("\n", " ")
        else:
            img = Image.open(io.BytesIO(base64.b64decode(data["png"]))).convert("RGB")
            messages = [{"role": "system", "content": [{"type": "text", "text": item["instruction"]}]},
                        {"role": "user", "content": [{"type": "image"}]}]
            prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[prompt], images=[img], return_tensors="pt", images_kwargs={"max_pixels": 1310720})
            eot = proc.tokenizer.convert_tokens_to_ids("<|endoftext|>")
            if inputs["input_ids"][0, -1] != eot:  # the server appends <|endoftext|> (add_special_tokens)
                inputs["input_ids"] = torch.cat([inputs["input_ids"], torch.tensor([[eot]])], dim=1)
                inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.tensor([[1]])], dim=1)
            same = inputs["input_ids"][0].tolist() == item["ids"]
            ref = pool(**inputs)
            label = f"image (token ids {'the same as' if same else 'DIFFERENT from'} the server's)"
        cos = float(ref @ torch.tensor(item["embedding"]))
        print(f"| {label} | {len(item['ids'])} | {cos:.6f} |")
    del model

    rmodel = Qwen3VLForConditionalGeneration.from_pretrained(RERANKER_MODEL, dtype=torch.float32).eval()
    tok = AutoProcessor.from_pretrained(RERANKER_MODEL).tokenizer
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    rr = data["rerank"]
    print(f"\n| Reranker: {rr['query']!r} | Server | transformers |")
    for doc, score in zip(rr["docs"], rr["scores"], strict=True):
        ids = tok(rerank_prompt(rr["query"], doc), return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = rmodel(input_ids=ids).logits[0, -1]
        ref_score = torch.sigmoid(logits[yes] - logits[no]).item()
        print(f"| {doc[:40]!r} | {score:.6f} | {ref_score:.6f} |")


def main() -> None:
    """Parse the arguments and run the command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("query", help="query the servers (on the host)")
    q.add_argument("file", type=Path, help="JSON file to write")
    q.add_argument("--embedding-url", default="http://127.0.0.1:9934")
    q.add_argument("--reranker-url", default="http://127.0.0.1:9935")
    q.add_argument("--api-key")
    q.add_argument("--env-file", type=Path, help="read the key from LLAMA_API_KEY=... in this file")
    r = sub.add_parser("reference", help="compare with transformers (in the vLLM CPU image)")
    r.add_argument("file", type=Path, help="JSON file written by 'query'")
    r.add_argument("--threads", type=int, default=16, help="PyTorch threads (default %(default)s)")
    args = parser.parse_args()
    if args.command == "query":
        query(args)
    else:
        reference(args)


if __name__ == "__main__":
    main()
