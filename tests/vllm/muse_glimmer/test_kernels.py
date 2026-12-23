"""Tests of the parts of the kernels of Muse Glimmer 1.5 that need no GPU."""

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
pytest.importorskip("triton")

from agx_ai.vllm.muse_glimmer import attn_q4, fq4_kernels  # noqa: E402


def test_repack() -> None:
    """Each byte of the kernels' layout has the columns j and j + 64 of a chunk of 128."""
    packed = torch.randint(0, 256, (3, 256), dtype=torch.uint8)
    codes = torch.stack([packed & 15, packed >> 4], -1).reshape(3, 512)
    scale, offset = torch.rand(3, 2), torch.rand(3, 2)
    qw, ws, wo = fq4_kernels.repack(packed, scale, offset)
    assert int(qw[1, 64 + 5]) == int(codes[1, 128 + 5]) | int(codes[1, 128 + 64 + 5]) << 4
    assert torch.equal(ws, scale.t())
    assert torch.equal(wo, offset.t())


def test_dequantize() -> None:
    packed = torch.randint(0, 256, (2, 256), dtype=torch.uint8)
    scale, offset = torch.rand(2, 2).half(), -torch.rand(2, 2).half()
    w = fq4_kernels.dequantize(packed, scale, offset)
    expected = ((int(packed[1, 200]) & 15) + offset[1, 1].float()) * scale[1, 1].float()
    assert w[1, 400] == expected.to(torch.bfloat16)


@pytest.mark.parametrize(("sequences", "max_query", "block_tokens", "expected"), [
    (1, 1, 1, 328), (1, 8, 8, 41), (1, 16, 8, 20), (4, 8, 8, 10), (1, 2048, 8, 1),
])
def test_segments(sequences: int, max_query: int, block_tokens: int, expected: int) -> None:
    """The blocks of a step of few tokens fill the GPU once, without a few blocks left over for a second round."""
    parts = attn_q4.segments(sequences, max_query, block_tokens)
    assert parts == expected
    blocks = parts * sequences * attn_q4.KV_HEADS * -(-max_query // block_tokens)
    assert parts == 1 or blocks * block_tokens <= attn_q4.WARPS
