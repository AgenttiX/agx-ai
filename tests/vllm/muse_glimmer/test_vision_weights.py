"""Tests of unpacking the quantized vision tower of Muse Glimmer 1.5."""

from collections.abc import Iterator
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from agx_ai.vllm.muse_glimmer import vision_weights  # noqa: E402

LAYER = "model.vision_tower.layers.0"


def _int4(rows: int, cols: int) -> dict[str, torch.Tensor]:
    return {
        "weight_packed": torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8),
        "weight_scale": torch.rand(rows, cols // 32).half(),
        "weight_min": -torch.rand(rows, cols // 32).half(),
    }


def test_dequantize_int4() -> None:
    parts = _int4(3, 64)
    w = vision_weights.dequantize(parts)
    assert w.shape == (3, 64)
    # The column 37 is odd, so it is the high nibble of the byte 18, and in the second group.
    code = int(parts["weight_packed"][2, 18]) >> 4
    expected = code * parts["weight_scale"][2, 1].float() + parts["weight_min"][2, 1].float()
    assert w[2, 37] == expected.to(torch.bfloat16)


def test_dequantize_int8() -> None:
    parts = {"weight": torch.randint(-127, 128, (2, 64), dtype=torch.int8), "weight_scale": torch.rand(2, 2).half()}
    w = vision_weights.dequantize(parts)
    assert w[1, 40] == (parts["weight"][1, 40].float() * parts["weight_scale"][1, 1].float()).to(torch.bfloat16)


@pytest.mark.parametrize("reverse", [False, True])
def test_unpack(reverse: bool) -> None:
    """The parts can come in any order, and the other tensors are passed on."""
    proj, fc2 = _int4(2, 32), {"weight": torch.ones(2, 32, dtype=torch.int8), "weight_scale": torch.ones(2, 1).half()}
    tensors = {
        "model.language_model.layers.0.mlp.up_proj.weight_packed": torch.zeros(1, dtype=torch.uint8),
        f"{LAYER}.norm1.weight": torch.ones(4, dtype=torch.bfloat16),
        f"{LAYER}.mlp.fc2.bias": torch.ones(2, dtype=torch.bfloat16),
        **{f"{LAYER}.attn.proj.{k}": v for k, v in proj.items()},
        **{f"{LAYER}.mlp.fc2.{k}": v for k, v in fc2.items()},
    }

    def stream() -> Iterator[tuple[str, torch.Tensor]]:
        yield from sorted(tensors.items(), reverse=reverse)

    out = dict(vision_weights.unpack(stream()))
    assert set(out) == {
        "model.language_model.layers.0.mlp.up_proj.weight_packed", f"{LAYER}.norm1.weight", f"{LAYER}.mlp.fc2.bias",
        f"{LAYER}.attn.proj.weight", f"{LAYER}.mlp.fc2.weight",
    }
    assert torch.equal(out[f"{LAYER}.attn.proj.weight"], vision_weights.dequantize(proj))
    assert torch.equal(out[f"{LAYER}.mlp.fc2.weight"], torch.ones(2, 32, dtype=torch.bfloat16))


def test_unpack_incomplete() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        list(vision_weights.unpack([(f"{LAYER}.attn.proj.weight_min", torch.ones(1, 1))]))
