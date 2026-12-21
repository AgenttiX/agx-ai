"""Tests for agx_ai.vllm.make_test_video."""

from pathlib import Path
import shutil

import pytest

from agx_ai.vllm import make_test_video as mtv


def test_square_x() -> None:
    """The square moves from edge to edge in the given direction."""
    assert [mtv.square_x(i, 3, 100, 20, "right") for i in range(3)] == [0, 40, 80]
    assert [mtv.square_x(i, 3, 100, 20, "left") for i in range(3)] == [80, 40, 0]


def test_check_frame() -> None:
    """A drawn frame passes, and a blank one, another colour or another position does not."""
    red = mtv.COLORS["red"]
    image = mtv.frame(160, 80, 40, 20, red)
    mtv.check_frame(image, 40, 20, red)
    with pytest.raises(ValueError, match="square"):
        mtv.check_frame(image, 40, 20, mtv.COLORS["blue"])
    with pytest.raises(ValueError, match="square"):
        mtv.check_frame(image, 100, 20, red)
    with pytest.raises(ValueError, match="square"):
        mtv.check_frame(mtv.frame(160, 80, 40, 20, (255, 255, 255)), 40, 20, red)


def test_parse_size() -> None:
    """The size must be even."""
    assert mtv.parse_size("1920x1080") == (1920, 1080)
    with pytest.raises(ValueError, match="size"):
        mtv.parse_size("641x360")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_make_video(tmp_path: Path) -> None:
    """A short video is written and passes its own check."""
    path = tmp_path / "blue.mp4"
    mtv.make_video(path, "blue", "left", (160, 96), seconds=1, fps=10)
    assert path.stat().st_size > 0
