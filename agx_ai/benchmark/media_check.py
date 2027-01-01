r"""Check that a chat server reads images and videos correctly, with the time of each request and the peak VRAM.

Each test asks for something that cannot be guessed: random numbers drawn in images, and the colour and the direction
of a moving square in a video. The media are new in every run (no cache is hit, except in ``repeat``), and all of them
are made before the first request. The tests, run in the given order:

- ``image``: a 1280x960 image with a number and two coloured shapes
- ``repeat``: the previous ``image`` request again (cached)
- ``images=N``: N images with a number each, which have to be listed in order
- ``video`` / ``video1080``: a 20-s 640x360 or a 30-s 1920x1080 video
- ``full=TOKENS,N``: about TOKENS tokens of text, N images and a 1080p video in one prompt, asking for the number in the
  last image and for the video
- ``mixed=N,TOKENS``: at the same time N text requests of about TOKENS tokens, 16 images, a 1080p video and an image

Wrong answers at a long context can be the model's recall instead of the vision encoder's fault: repeat the run with
the same ``--seed`` and less text, or with another encoder. Exit code 1 if a request failed or an answer was wrong.
Needs Pillow, NumPy and ffmpeg.

If the server runs on the same computer, make the media before starting it (``--save``, then ``--load``). Next to a
server that loads a large model, the RAM is fragmented and the processes that make the videos wait for memory.
systemd-oomd kills the terminals of a user whose processes wait for more than half of 20 s (README.md):

    uv run -m agx_ai.benchmark.media_check --save benchmark/scratch/media.json \\
        image repeat video video1080 images=16 full=185000,64 mixed=5,30000
    docker compose up -d  # and wait until the server is healthy
    uv run -m agx_ai.benchmark.media_check --load benchmark/scratch/media.json --url http://localhost:9931 \\
        --env-file llama-cpp/llama-cpp.env
"""

import argparse
import base64
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from agx_ai.benchmark import guard
from agx_ai.benchmark.bench_http import GpuSampler, read_env_key
from agx_ai.benchmark.chat_stream import ChatClient
from agx_ai.vllm.make_test_video import make_video

WORDS = ["lake", "stone", "river", "bridge", "forest", "window", "garden", "letter", "music", "paper", "silver",
         "winter"]
VIDEO_QUESTION = ("What colour is the moving square, and does it move to the left or to the right? "
                  "Answer 'COLOUR, DIRECTION'.")
TESTS = ("image", "repeat", "images", "video", "video1080", "full", "mixed")


@dataclass
class Request:
    """A prompt with the strings that its answer has to have."""

    name: str
    content: list[dict[str, Any]]
    expected: list[str]
    max_tokens: int = 100
    #: The expected strings are the numbers of the answer, in order.
    ordered: bool = False

    def correct(self, answer: str) -> bool:
        """Whether the answer is right."""
        if self.ordered:
            return "".join(c if c.isdigit() else " " for c in answer).split() == self.expected
        return all(text in answer.lower() for text in self.expected)


def text_part(text: str) -> dict[str, Any]:
    """A text part of a message."""
    return {"type": "text", "text": text}


class Maker:
    """Makes the requests from a random generator."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng: random.Random = random.Random(seed)

    def number(self) -> str:
        """A random number of four digits."""
        return str(self.rng.randrange(1000, 10000))

    def filler(self, words: int) -> str:
        """Random words of about one token each."""
        return " ".join(self.rng.choices(WORDS, k=words))

    def image(self, text: str, shapes: tuple[str, str] | None = None) -> dict[str, Any]:
        """A new 1280x960 image with a text, and optionally a circle and a rectangle in the given colours."""
        image = Image.new("RGB", (1280, 960), "white")
        draw = ImageDraw.Draw(image)
        if shapes:
            draw.ellipse((100, 100, 400, 400), fill=shapes[0])
            draw.rectangle((800, 100, 1200, 350), fill=shapes[1])
        draw.text((300, 500), text, fill="black", font=ImageFont.load_default(160))
        for _ in range(200):  # so that two images with the same text differ
            draw.point((self.rng.randrange(1280), self.rng.randrange(960)), fill="gray")
        data = io.BytesIO()
        image.save(data, "PNG")
        return {"type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()}}

    def video(self, size: tuple[int, int], seconds: int) -> tuple[dict[str, Any], list[str]]:
        """A new video, with the colour and the direction of its square."""
        color, direction = self.rng.choice(["red", "green", "blue", "black"]), self.rng.choice(["left", "right"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.mp4"
            # The length varies, as the server's cache knows the frames of an equal video.
            make_video(path, color, direction, size, seconds + self.rng.randrange(4))
            url = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
        return {"type": "video_url", "video_url": {"url": url}}, [color, direction]

    def image_request(self) -> Request:
        """The ``image`` test."""
        number = self.number()
        circle, rectangle = self.rng.sample(["red", "green", "blue", "orange"], 2)
        question = "Which number is written, and which colours are the circle and the rectangle?"
        return Request("image", [self.image(number, (circle, rectangle)), text_part(question)],
                       [number, circle, rectangle])

    def images_request(self, count: int) -> Request:
        """The ``images`` test."""
        numbers = [self.number() for _ in range(count)]
        question = "List the number in each image, in order, separated by spaces, nothing else."
        return Request(f"images={count}", [*map(self.image, numbers), text_part(question)], numbers,
                       max_tokens=24 * count + 64, ordered=True)

    def video_request(self, name: str) -> Request:
        """The ``video`` and ``video1080`` tests."""
        video, expected = self.video((1920, 1080), 30) if name == "video1080" else self.video((640, 360), 20)
        return Request(name, [video, text_part(VIDEO_QUESTION)], expected)

    def full_request(self, words: int, count: int) -> Request:
        """The ``full`` test."""
        numbers = [self.number() for _ in range(count)]
        video, expected = self.video((1920, 1080), 30)
        question = "First write the number in the last image. Then: " + VIDEO_QUESTION
        content = [text_part(self.filler(words)), *map(self.image, numbers), video, text_part(question)]
        return Request(f"full={words},{count}", content, [*numbers[-1:], *expected])

    def requests(self, test: str, previous: Request | None) -> list[Request]:
        """The requests of a test, which are sent at the same time."""
        name, _, argument = test.partition("=")
        numbers = [int(n) for n in argument.split(",")] if argument else []
        if name == "repeat":
            if previous is None:
                raise ValueError("repeat needs an image test before it")
            return [Request("repeat", previous.content, previous.expected)]
        if name == "mixed":
            count, words = numbers
            question = "\nWrite one sentence about the sea."
            texts = [Request(f"text {i + 1}", [text_part(self.filler(words) + question)], ["sea"])
                     for i in range(count)]
            return [*texts, self.images_request(16), self.video_request("video1080"), self.image_request()]
        simple: dict[str, Callable[..., Request]] = {
            "image": self.image_request, "images": self.images_request, "full": self.full_request,
            "video": lambda: self.video_request("video"), "video1080": lambda: self.video_request("video1080"),
        }
        return [simple[name](*numbers)]


def send(client: ChatClient, request: Request) -> bool:
    """Send a request and print its result; returns whether the answer was right."""
    start = time.perf_counter()
    try:
        result = client.stream(request.content, request.max_tokens)
    except (OSError, RuntimeError) as error:
        print(f"{request.name}: FAILED after {time.perf_counter() - start:.1f} s: {error!r}", flush=True)
        return False
    ok = request.correct(result["text"])
    answer = "" if ok else f", expected {request.expected}, got {result['text'][:300]!r}"
    tokens = (result["usage"] or {}).get("prompt_tokens")
    print(f"{request.name}: {'OK' if ok else 'WRONG'}, {result['total_s']:.2f} s "
          f"(first token {result['ttft_s']:.2f} s), {tokens} prompt tokens{answer}", flush=True)
    return ok


def make_batches(tests: list[str], seed: int | None) -> list[list[Request]]:
    """The requests of each test."""
    maker = Maker(seed)
    batches: list[list[Request]] = []
    image = None
    for test in tests:
        batches.append(maker.requests(test, image))
        if test == "image":
            image = batches[-1][0]
    return batches


def valid_test(text: str) -> str:
    """Check the name of a test."""
    if text.partition("=")[0] not in TESTS:
        raise argparse.ArgumentTypeError(f"unknown test {text!r}, choose from {', '.join(TESTS)}")
    return text


def main(argv: list[str] | None = None) -> int:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", nargs="*", type=valid_test, help="the tests, see above")
    parser.add_argument("--url", default="http://localhost:9931", help="server base URL (default %(default)s)")
    parser.add_argument("--env-file", type=Path, help="file with LLAMA_API_KEY=... for the API key")
    parser.add_argument("--model", help="model id (default: the server's chat model)")
    parser.add_argument("--seed", type=int, help="for the same media and texts as in another run")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds per request (default %(default)s)")
    parser.add_argument("--save", type=Path, help="write the requests to this JSON file instead of sending them")
    parser.add_argument("--load", type=Path, help="send the requests of this file (made with --save)")
    guard.add_arguments(parser)
    args = parser.parse_args(argv)
    if bool(args.tests) == bool(args.load) or (args.save and args.load):
        parser.error("give either tests or --load")

    if args.load:
        batches = [[Request(**request) for request in batch] for batch in json.loads(args.load.read_text())]
    else:
        batches = make_batches(args.tests, args.seed)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps([[asdict(request) for request in batch] for batch in batches]))
        print(f"Wrote {args.save} with {len(batches)} tests")
        return 0

    guard.start(args)
    client = ChatClient(args.url, read_env_key(args.env_file) if args.env_file else None, args.model, thinking=False,
                        timeout=args.timeout)
    client.model = client.model or client.default_model()
    good = True
    for batch in batches:
        with GpuSampler(interval=0.1) as sampler, ThreadPoolExecutor(len(batch)) as pool:
            good = all(list(pool.map(lambda request: send(client, request), batch))) and good
        if sampler.available:
            print(f"  peak VRAM: {sampler.peak} MiB", flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
