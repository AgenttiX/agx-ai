r"""Benchmark of how much the images and videos of one request delay the text requests of another.

A server that runs its vision encoder inside the engine's step answers nothing else meanwhile, even if the encoder is
on another device. The tests, each with new media (no cache is hit):

- ``text``: a short text request alone
- ``media``: a request with media alone
- ``text_during_media``: the text request, sent ``--delay`` seconds after a request with media
- ``media_during_text``: a request with media, sent while a longer answer is generated; ``text_max_gap_s`` is the
  longest pause in that answer, and ``text_tokens_per_s`` its speed (with one request at a time, the request with
  media waits for the end of the answer)

Works with any server with a streamed ``/v1/chat/completions`` endpoint. The videos have to be files that the server
has not seen since its start, one per use: ``agx_ai/vllm/make_test_video.py`` makes them (give three per ``--repeat``).

Examples:
    uv run -m agx_ai.benchmark.media_overlap --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env \\
        --label "vision on the Radeon VII"
"""

import argparse
import base64
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import struct
import threading
import time
from typing import Any
import zlib

from agx_ai.benchmark import guard
from agx_ai.benchmark.bench_http import host_name, read_env_key
from agx_ai.benchmark.chat_stream import ChatClient, nonce

RESULTS_DIR: Path = Path(__file__).resolve().parents[2] / "benchmark" / "results"
SHORT = "Write one sentence about the sea."
LONG = "Write a detailed explanation of how a steam engine works."
DESCRIBE = "Describe it in one sentence."
Content = list[dict[str, Any]]


def noise_png(width: int, height: int) -> bytes:
    """A new RGB image of random pixels, as PNG (uncompressed, so that it takes no time to make)."""
    raw = b"".join(b"\0" + os.urandom(3 * width) for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 0))
            + chunk(b"IEND", b""))


def image_contents(size: tuple[int, int], count: int) -> Iterator[Content]:
    """Message contents with ``count`` new images each."""
    while True:
        images: Content = [
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64," + base64.b64encode(noise_png(*size)).decode()}}
            for _ in range(count)
        ]
        yield [*images, {"type": "text", "text": DESCRIBE}]


def video_contents(paths: list[Path]) -> Iterator[Content]:
    """Message contents with one video each."""
    for path in paths:
        url = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
        yield [{"type": "video_url", "video_url": {"url": url}}, {"type": "text", "text": DESCRIBE}]


def run_tests(client: ChatClient, contents: Iterator[Content], delay: float, long_tokens: int) -> dict[str, float]:
    """One round of the tests."""
    with ThreadPoolExecutor(2) as pool:
        text = client.stream(nonce() + SHORT, 32)
        media = client.stream(next(contents), 32)
        content = next(contents)
        media_future = pool.submit(client.stream, content, 32)
        time.sleep(delay)
        text_during = client.stream(nonce() + SHORT, 32)
        media_first = media_future.result()
        content = next(contents)
        started = threading.Event()
        text_future = pool.submit(client.stream, nonce() + LONG, long_tokens, started.set)
        started.wait(client.timeout)
        media_during = client.stream(content, 32)
        text_long = text_future.result()
    return {
        "text_ttft_s": text["ttft_s"],
        "media_ttft_s": media["ttft_s"],
        "text_during_media_ttft_s": text_during["ttft_s"],
        "media_before_text_ttft_s": media_first["ttft_s"],
        "text_max_gap_s": text_long["max_gap_s"],
        "text_tokens_per_s": text_long["tokens_per_s"],
        "text_total_s": text_long["total_s"],
        "media_during_text_ttft_s": media_during["ttft_s"],
    }


def main(argv: list[str] | None = None) -> None:
    """Command-line interface."""
    doc = (__doc__ or "").split("\n\n", maxsplit=1)[0]
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("--url", default="http://localhost:9931", help="server base URL (default %(default)s)")
    parser.add_argument("--env-file", type=Path, help="file with LLAMA_API_KEY=... for the API key")
    parser.add_argument("--model", help="model id (default: the server's chat model)")
    parser.add_argument("--image-size", default="1280x960", help="width x height (default %(default)s)")
    parser.add_argument("--images", type=int, default=1, help="images per request (default %(default)s)")
    parser.add_argument("--video", type=Path, nargs="+", help="videos instead of images, three per repeat")
    parser.add_argument("--delay", type=float, default=0.3,
                        help="seconds between the request with media and the text request (default %(default)s)")
    parser.add_argument("--long-tokens", type=int, default=768,
                        help="tokens of the longer answer (default %(default)s)")
    parser.add_argument("--repeat", type=int, default=3, help="rounds (default %(default)s)")
    parser.add_argument("--label", default="", help="description of the configuration")
    parser.add_argument("--output", type=Path, help="JSON Lines file (default: benchmark/results/<host>-media.jsonl)")
    guard.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.video and len(args.video) < 3 * args.repeat:
        parser.error("--video needs three files per repeat")
    guard.start(args)

    client = ChatClient(args.url, read_env_key(args.env_file) if args.env_file else None, args.model, thinking=False)
    client.model = client.model or client.default_model()
    width, height = (int(v) for v in args.image_size.lower().split("x"))
    contents = video_contents(args.video) if args.video else image_contents((width, height), args.images)
    runs = [run_tests(client, contents, args.delay, args.long_tokens) for _ in range(args.repeat)]
    medians = {key: round(statistics.median(r[key] for r in runs), 3) for key in runs[0]}
    for key, value in medians.items():
        print(f"{key:26} {value:8.3f}  ({', '.join(f'{r[key]:.3f}' for r in runs)})")
    result = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "label": args.label, "model": client.model,
        "media": "video" if args.video else f"{args.images} x {args.image_size}", "delay_s": args.delay,
        "median": medians, "runs": [{k: round(v, 3) for k, v in r.items()} for r in runs],
    }
    output = args.output or RESULTS_DIR / f"{host_name()}-media.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as fh:
        fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
