"""Tests of the frame batches of agx_ai.vllm.hyperqwen.streamed_vision (the rest needs a GPU)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from agx_ai.vllm.hyperqwen.streamed_vision import SLICE, SlicedLookup, frame_batches, rotate_in_place


def test_frame_batches() -> None:
    # A video of 5 frames of 6 patches in batches of 2 frames
    assert frame_batches([[5, 2, 3]], 12) == [(0, 12, [[2, 2, 3]]), (12, 24, [[2, 2, 3]]), (24, 30, [[1, 2, 3]])]
    # Small images together, two of the same size not merged into one item
    assert frame_batches([[1, 2, 2], [1, 2, 2], [2, 2, 4]], 16) == [
        (0, 16, [[1, 2, 2], [1, 2, 2], [1, 2, 4]]), (16, 24, [[1, 2, 4]])]
    # A frame larger than the limit is a batch of its own
    assert frame_batches([[2, 4, 4]], 8) == [(0, 16, [[1, 4, 4]]), (16, 32, [[1, 4, 4]])]


def test_rotate_in_place() -> None:
    # More patches than a slice, the last slice partial; against the formula of transformers on all patches at once
    patches, heads, dim = SLICE + 3, 2, 8
    q, k = torch.randn(patches, heads, dim), torch.randn(patches, heads, dim)
    angles = torch.randn(patches, dim // 2).repeat(1, 2)
    cos, sin = angles.cos(), angles.sin()

    def rotate(x: torch.Tensor) -> torch.Tensor:
        half = torch.cat((-x[..., dim // 2:], x[..., : dim // 2]), dim=-1)
        return x * cos.unsqueeze(-2) + half * sin.unsqueeze(-2)

    expected = rotate(q), rotate(k)
    result = rotate_in_place(q, k, cos, sin)
    assert result[0] is q
    assert result[1] is k
    for a, b in zip(result, expected, strict=True):
        assert torch.allclose(a, b)


def test_sliced_lookup() -> None:
    table = torch.randn(16, 4)
    indices, weights = torch.randint(16, (SLICE + 3, 4)), torch.rand(SLICE + 3, 4)
    result = (SlicedLookup(table, indices) * weights[:, :, None]).sum(1)
    assert torch.allclose(result, (table[indices] * weights[:, :, None]).sum(1))
