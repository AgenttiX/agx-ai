"""Tests of the parts of the kernels of Muse Glimmer 1.5 that need no GPU."""

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
pytest.importorskip("triton")

from agx_ai.vllm.muse_glimmer import attn_q4, fq4_kernels, gemm_q4  # noqa: E402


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


def test_pack() -> None:
    """The fragments of the matrix products, as ``kernels/gemm_q4.cu`` describes them."""
    outputs, groups = 48, 3
    packed = torch.randint(0, 256, (outputs, groups * 128), dtype=torch.uint8)
    codes = torch.stack([packed & 15, packed >> 4], -1).reshape(outputs, -1)
    scale, offset = torch.rand(outputs, groups).half() * 0.01, -8 + torch.rand(outputs, groups).half()
    w, scales, shift = gemm_q4.pack(packed, scale, offset)
    # Tile 2, group 1, chunk 3, lane 22 (g = 5, t = 2), its second 32 columns and 8 outputs, byte 1 of the word
    tile, group, chunk, g, t, step, half, byte = 2, 1, 3, 5, 2, 1, 1, 1
    value = int(w.reshape(3, groups, 4, 32, 4, 4)[tile, group, chunk, 4 * g + t, 2 * step + half, byte])
    row, column = 16 * tile + 8 * half + g, 256 * group + 64 * chunk + 32 * step + 4 * t + byte

    def signed(nibble: int) -> int:
        return nibble - 16 if nibble >= 8 else nibble

    assert signed(value & 15) == int(codes[row, column]) - 8
    assert signed(value >> 4) == int(codes[row, column + 16]) - 8
    output = 16 * tile + 8 * half + 2 * t + 1
    assert scales.reshape(3, groups, 4, 4)[tile, group, t, 2 * half + 1] == scale[output, group]
    assert shift.shape == (outputs, 16)
    assert float(shift[40, 2]) == pytest.approx(4096 * float(scale[40, 2]) * (float(offset[40, 2]) + 8), rel=1e-3)
    assert not shift[:, groups:].any()


def test_pack_shape() -> None:
    with pytest.raises(ValueError, match="multiple"):
        gemm_q4.pack(torch.zeros(8, 128, dtype=torch.uint8), torch.zeros(8, 1), torch.zeros(8, 1))


@pytest.mark.parametrize(("sequences", "max_query", "block_tokens", "expected"), [
    (1, 1, 1, 328), (1, 8, 8, 41), (1, 16, 8, 20), (4, 8, 8, 10), (1, 2048, 8, 1),
])
def test_segments(sequences: int, max_query: int, block_tokens: int, expected: int) -> None:
    """The blocks of a step of few tokens fill the GPU once, without a few blocks left over for a second round."""
    parts = attn_q4.segments(sequences, max_query, block_tokens)
    assert parts == expected
    blocks = parts * sequences * attn_q4.KV_HEADS * -(-max_query // block_tokens)
    assert parts == 1 or blocks * block_tokens <= attn_q4.WARPS
