"""Tests of agx_ai.benchmark.media_overlap with a fake server."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import struct
import zlib

import pytest

from agx_ai.benchmark import media_overlap
from tests.fake_server import FakeServer


def test_noise_png() -> None:
    png = media_overlap.noise_png(8, 4)
    assert png.startswith(b"\x89PNG")
    assert struct.unpack(">II", png[16:24]) == (8, 4)
    length = struct.unpack(">I", png[33:37])[0]
    assert len(zlib.decompress(png[41:41 + length])) == 4 * (1 + 3 * 8)
    assert media_overlap.noise_png(8, 4) != png


def test_main(tmp_path: Path) -> None:
    output = tmp_path / "media.jsonl"
    args = ["--delay", "0", "--output", str(output), "--label", "test"]
    with FakeServer("vllm") as server:
        media_overlap.main(["--url", server.url, "--image-size", "32x16", "--images", "2", "--repeat", "1", *args])
        videos = [tmp_path / f"{i}.mp4" for i in range(3)]
        for video in videos:
            video.write_bytes(video.name.encode())
        media_overlap.main(["--url", server.url, "--repeat", "1", "--video", *map(str, videos), *args])
        with pytest.raises(SystemExit):
            media_overlap.main(["--url", server.url, "--repeat", "2", "--video", *map(str, videos), *args])
        contents = [body["messages"][0]["content"] for _, path, body in server.requests
                    if path == "/v1/chat/completions"]
    images, video = [json.loads(line) for line in output.read_text().splitlines()]
    assert images["media"] == "2 x 32x16"
    assert video["media"] == "video"
    assert images["median"].keys() == images["runs"][0].keys() >= {"media_ttft_s", "text_during_media_ttft_s"}
    media = [c for c in contents if isinstance(c, list)]
    urls = [part["image_url"]["url"] for c in media[:3] for part in c if part["type"] == "image_url"]
    assert len(set(urls)) == 6
    sent = [base64.b64decode(part["video_url"]["url"].split(",")[1]) for c in media[3:] for part in c
            if part["type"] == "video_url"]
    assert sorted(sent) == [b"0.mp4", b"1.mp4", b"2.mp4"]
