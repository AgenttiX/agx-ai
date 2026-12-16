"""Tests of the frame batches of agx_ai.vllm.hyperqwen.streamed_vision (the rest needs a GPU)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from agx_ai.vllm.hyperqwen.streamed_vision import frame_batches


def test_frame_batches() -> None:
    # A video of 5 frames of 6 patches in batches of 2 frames
    assert frame_batches([[5, 2, 3]], 12) == [(0, 12, [[2, 2, 3]]), (12, 24, [[2, 2, 3]]), (24, 30, [[1, 2, 3]])]
    # Small images together, two of the same size not merged into one item
    assert frame_batches([[1, 2, 2], [1, 2, 2], [2, 2, 4]], 16) == [
        (0, 16, [[1, 2, 2], [1, 2, 2], [1, 2, 4]]), (16, 24, [[1, 2, 4]])]
    # A frame larger than the limit is a batch of its own
    assert frame_batches([[2, 4, 4]], 8) == [(0, 16, [[1, 4, 4]]), (16, 32, [[1, 4, 4]])]
