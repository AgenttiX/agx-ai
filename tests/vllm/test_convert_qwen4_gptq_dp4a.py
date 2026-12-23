"""Tests of the options of agx_ai/vllm/convert_qwen4_gptq_dp4a.py for the T550's checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")
pytest.importorskip("huggingface_hub")
pytest.importorskip("compressed_tensors")  # in the vLLM image

from safetensors.torch import load_file, save_file
import torch

from agx_ai.vllm import convert_qwen4_gptq_dp4a as convert

TABLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."


def test_link_ple_table(tmp_path: Path) -> None:
    """The files with only the table are linked, and of the others only the table's tensors are taken."""
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    shards = {
        "a.safetensors": {TABLE + "shard_0.weight": torch.arange(6), TABLE + "weight_scale": torch.ones(1)},
        "b.safetensors": {TABLE + "shard_1.weight": torch.arange(4), "model.other.weight": torch.zeros(3)},
        "c.safetensors": {"lm_head.weight": torch.zeros(2)},
    }
    for name, tensors in shards.items():
        save_file(tensors, source / name)
    index = {"weight_map": {k: name for name, tensors in shards.items() for k in tensors}}
    (source / "model.safetensors.index.json").write_text(json.dumps(index))

    names = convert.link_ple_table(source, out)
    assert names == ["ple-00001.safetensors", "ple-00002.safetensors"]
    assert (out / names[0]).samefile(source / "a.safetensors")
    got = load_file(out / names[1])
    assert list(got) == [TABLE + "shard_1.weight"]
    assert torch.equal(got[TABLE + "shard_1.weight"], torch.arange(4))


def test_write_config_keep(tmp_path: Path) -> None:
    """Modules of --keep stay in the ignore list, the others that the converter quantizes leave it."""
    weights = {"group_size": 128, "actorder": "static"}
    kept = "model.language_model.layers.3.self_attn.indexer.index_qk_proj"
    mixed = "model.language_model.hyper_connection_mixer.input_mix_weight_up"
    config = {
        "text_config": {}, "vision_config": {},
        "quantization_config": {"config_groups": {"group_0": {"weights": weights}}, "ignore": [kept, mixed, "gate"]},
    }
    source = tmp_path / "source.json"
    source.write_text(json.dumps(config))
    convert.write_config(tmp_path, source, keep=re.compile("indexer"), ple_dtype="float8_e4m3fn")
    result = json.loads((tmp_path / "config.json").read_text())
    assert result["quantization_config"]["ignore"] == [kept, "gate"]
    assert result["text_config"]["ple_embedding_dtype"] == "float8_e4m3fn"
    convert.write_config(tmp_path, source)
    assert json.loads((tmp_path / "config.json").read_text())["quantization_config"]["ignore"] == ["gate"]
