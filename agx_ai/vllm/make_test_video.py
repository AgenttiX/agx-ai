"""Generate a test video for the video input of a model: a coloured square that moves over a white background.

The colour and the direction are chosen freely, so that a model which does not see the video cannot guess them: ask it
for both, with at least two videos that differ in both. Every video is decoded again and checked, as a blank video
(e.g. from an ffmpeg filter that silently draws nothing) gives confident but wrong answers, which look like a fault of
the model or of the video loader. Needs ffmpeg. The videos are not committed (.gitignore).

Examples::

    uv run -m agx_ai.vllm.make_test_video red.mp4 --color red --direction right
    uv run -m agx_ai.vllm.make_test_video green.mp4 --color green --size 1920x1080 --seconds 30
"""

import argparse
from pathlib import Path
import subprocess

import numpy as np

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0), "green": (0, 160, 0), "blue": (0, 0, 255), "black": (0, 0, 0),
}
DIRECTIONS: tuple[str, ...] = ("left", "right")


def square_x(index: int, frames: int, width: int, side: int, direction: str) -> int:
    """The left edge of the square in a frame: from one edge of the video to the other."""
    x = (width - side) * index // max(frames - 1, 1)
    return x if direction == "right" else width - side - x


def frame(width: int, height: int, x: int, side: int, color: tuple[int, int, int]) -> np.ndarray:
    """One RGB frame with the square at x, in the middle of the height."""
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    top = (height - side) // 2
    image[top:top + side, x:x + side] = color
    return image


def check_frame(image: np.ndarray, x: int, side: int, color: tuple[int, int, int], tolerance: int = 40) -> None:
    """Raise a ValueError if the decoded frame does not have the square in its colour at x on a white background."""
    height, width = image.shape[:2]
    center = image[height // 2, x + side // 2].astype(int)
    if np.abs(center - np.array(color)).max() > tolerance:
        raise ValueError(f"the square at x = {x} has the colour {center.tolist()} instead of {list(color)}")
    corner = image[height // 20, width // 20].astype(int)
    if np.abs(corner - 255).max() > tolerance:
        raise ValueError(f"the background has the colour {corner.tolist()} instead of white")


def make_video(
    path: Path, color: str, direction: str, size: tuple[int, int] = (640, 360), seconds: int = 20, fps: int = 30,
) -> None:
    """Write the video with ffmpeg (H.264), and check its first and last frames."""
    width, height = size
    side = height // 4
    frames = seconds * fps
    rgb = COLORS[color]
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
    with subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", *raw, "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
         "-threads", "4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE,
    ) as process:
        assert process.stdin is not None
        # One buffer for all frames, in which only the square is redrawn. A new array per frame (6 MB for 1080p, and as
        # much for its bytes) makes the kernel look for huge pages every time, and with fragmented RAM, e.g. next to a
        # server with a large model, the process then waits for memory so much that systemd-oomd may kill its terminal.
        image = frame(width, height, 0, side, (255, 255, 255))
        top = (height - side) // 2
        for i in range(frames):
            x = square_x(i, frames, width, side, direction)
            image[top:top + side, x:x + side] = rgb
            process.stdin.write(image.data)
            image[top:top + side, x:x + side] = 255
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {process.returncode}")
    for i in (0, frames - 1):
        data = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{i})", "-frames:v", "1", *raw, "-"],
            check=True, stdout=subprocess.PIPE,
        ).stdout
        image = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
        check_frame(image, square_x(i, frames, width, side, direction), side, rgb)


def parse_size(text: str) -> tuple[int, int]:
    """Parse WIDTHxHEIGHT; both must be even for yuv420p."""
    width, height = (int(v) for v in text.split("x"))
    if width % 2 or height % 2 or width < height // 2 or height < 16:
        raise ValueError(f"unsupported video size {text}")
    return width, height


def main() -> None:
    """Parse the arguments and write the video."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="the video file to write, e.g. red.mp4")
    parser.add_argument("--color", choices=sorted(COLORS), default="red", help="default %(default)s")
    parser.add_argument("--direction", choices=DIRECTIONS, default="right", help="default %(default)s")
    parser.add_argument("--size", type=parse_size, default=(640, 360), help="WIDTHxHEIGHT (default 640x360)")
    parser.add_argument("--seconds", type=int, default=20, help="default %(default)s")
    parser.add_argument("--fps", type=int, default=30, help="default %(default)s")
    args = parser.parse_args()
    make_video(args.output, args.color, args.direction, args.size, args.seconds, args.fps)
    print(f"Wrote {args.output}: a {args.color} square moving to the {args.direction}")


if __name__ == "__main__":
    main()
