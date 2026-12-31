"""Tests of agx_ai/vllm/quantize/qwen4_hc_gptq.py: GPTQ, the checkpoint's format and the swap of its tensors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")
pytest.importorskip("compressed_tensors")  # in the vLLM image

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from agx_ai.vllm.quantize import qwen4_hc_gptq as hc
from agx_ai.vllm.repack.gemma4_qat import packed, quant_sym

LAYER = "model.language_model.layers.7.attn_hyper_connection."


def correlated(rows: int, columns: int) -> torch.Tensor:
    """Inputs with correlated columns, as those of real projections."""
    return torch.randn(rows, columns // 4) @ torch.randn(columns // 4, columns) + 0.1 * torch.randn(rows, columns)


def test_module_name() -> None:
    """The keys of the recordings give the names in the checkpoint."""
    assert hc.module_name("07.attn") == LAYER
    assert hc.module_name("mixer") == "model.language_model.hyper_connection_mixer."
    assert hc.NAMES.search(LAYER + "block_inject_weight.weight")
    assert not hc.NAMES.search("mtp.hyper_connection_mixer.input_mix_weight_up.weight")


def test_gptq() -> None:
    """GPTQ has a smaller output error than rounding to the nearest on other inputs of the same distribution."""
    torch.manual_seed(0)
    x = correlated(2048, 256)
    w = torch.randn(24, 256)
    q, s = hc.gptq(w, hc.second_moment(hc.batches(x[:1536], rows=500)))
    assert q.min() >= -8
    assert q.max() <= 7
    nearest = hc.dequantize(*quant_sym(w, 4, "mse"))
    want = x[1536:] @ w.T
    errors = [float((x[1536:] @ v.T - want).norm() / want.norm()) for v in (nearest, hc.dequantize(q, s))]
    assert errors[1] < 0.7 * errors[0], errors


def test_quantize_and_apply(tmp_path: Path) -> None:
    """quantize()'s output replaces the converter's tensors, load_weights() reads it, and the backup restores them."""
    torch.manual_seed(1)
    weights = {
        LAYER + "input_mix_weight_down.weight": torch.randn(32, 128),
        LAYER + "block_inject_weight.weight": torch.randn(4, 128),
        LAYER + "input_mix_weight_up.weight": torch.randn(128, 32),
    }
    save_file({k: v.to(torch.bfloat16) for k, v in weights.items()}, tmp_path / "bf16.safetensors")
    (tmp_path / "record").mkdir()
    correlated(1500, 128).numpy().astype(np.float16).tofile(tmp_path / "record" / "07.attn.bin")
    hc.quantize(tmp_path / "bf16.safetensors", tmp_path / "record", tmp_path / "new.safetensors")
    new = load_file(tmp_path / "new.safetensors")

    # The checkpoint of the converter: rounded to the nearest, in two shards, with another tensor
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    old: dict[str, torch.Tensor] = {}
    for k, v in weights.items():
        tensors = packed(k.removesuffix(".weight"), *quant_sym(v, 4, "mse"), 4)
        old.update({n: t.contiguous() for n, t in tensors.items()})
    assert old.keys() == new.keys()
    shards = {
        "a.safetensors": {k: v for k, v in old.items() if "_up" in k},
        "b.safetensors": {k: v for k, v in old.items() if "_up" not in k} | {"other": torch.arange(5)},
    }
    for name, tensors in shards.items():
        save_file(tensors, checkpoint / name)
    index = {"weight_map": {k: name for name, tensors in shards.items() for k in tensors}}
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(index))

    def check(want: dict[str, torch.Tensor]) -> None:
        got = load_file(checkpoint / "a.safetensors") | load_file(checkpoint / "b.safetensors")
        assert torch.equal(got.pop("other"), torch.arange(5))
        assert got.keys() == want.keys()
        assert all(torch.equal(got[k], want[k]) for k in want)

    assert hc.apply(checkpoint, tmp_path / "new.safetensors", tmp_path / "old.safetensors") == len(new)
    check(new)
    with pytest.raises(FileExistsError):
        hc.apply(checkpoint, tmp_path / "new.safetensors", tmp_path / "old.safetensors")
    hc.apply(checkpoint, tmp_path / "old.safetensors", None)
    check(old)

    for path, limit in (("bf16.safetensors", 1e-2), ("new.safetensors", 0.2)):
        loaded = hc.load_weights(tmp_path / path)
        assert loaded[LAYER + "down"].shape == (36, 128)
        want = weights[LAYER + "input_mix_weight_up.weight"]
        assert float((loaded[LAYER + "up"].float() - want).norm() / want.norm()) < limit

    save_file({LAYER + "input_mix_weight_up.weight_scale": torch.zeros(3)}, tmp_path / "wrong.safetensors")
    with pytest.raises(ValueError, match="in the checkpoint"):
        hc.apply(checkpoint, tmp_path / "wrong.safetensors", None)
