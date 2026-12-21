"""Tests of agx_ai.benchmark.media_check with a fake server."""

from __future__ import annotations

from pathlib import Path

import pytest

from agx_ai.benchmark import media_check
from agx_ai.benchmark.media_check import Maker, Request
from tests.fake_server import FakeServer


def test_correct() -> None:
    numbers = Request("images=2", [], ["1234", "5678"], ordered=True)
    assert numbers.correct("1234, 5678")
    assert not numbers.correct("5678 1234")
    assert not numbers.correct("1234")
    video = Request("video", [], ["red", "left"])
    assert video.correct("RED, LEFT")
    assert not video.correct("RED, RIGHT")


def test_maker() -> None:
    first, again, other = (Maker(seed).images_request(2) for seed in (1, 1, 2))
    assert first == again
    assert first != other
    assert first.content[0] != first.content[1]
    image = Maker(1).image_request()
    assert Maker(2).requests("repeat", image)[0].content is image.content
    with pytest.raises(ValueError, match="repeat"):
        Maker().requests("repeat", None)


def test_mixed(monkeypatch: pytest.MonkeyPatch) -> None:
    def make_video(path: Path, *_args: object) -> None:
        path.write_bytes(b"video")

    monkeypatch.setattr(media_check, "make_video", make_video)
    assert [r.name for r in Maker(1).requests("mixed=2,10", None)] == [
        "text 1", "text 2", "images=16", "video1080", "image"]
    full = Maker(1).requests("full=10,3", None)[0]
    assert [part["type"] for part in full.content] == ["text", *["image_url"] * 3, "video_url", "text"]
    assert len(full.expected) == 3


def test_main_wrong_answer(capsys: pytest.CaptureFixture[str]) -> None:
    with FakeServer("vllm") as server:
        assert media_check.main(["--url", server.url, "image", "repeat"]) == 1
    assert "image: WRONG" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        media_check.main(["unknown"])


def test_save_and_load(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "media.json"
    assert media_check.main(["--save", str(path), "--seed", "1", "images=2", "image"]) == 0
    with FakeServer("vllm") as server:
        media_check.main(["--url", server.url, "--load", str(path)])
        sent = [body["messages"][0]["content"] for _, url, body in server.requests if url == "/v1/chat/completions"]
    maker = Maker(1)
    assert sent == [maker.images_request(2).content, maker.image_request().content]
    assert "images=2: WRONG" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        media_check.main(["--load", str(path), "image"])
