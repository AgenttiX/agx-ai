"""Tests of the host side of the token embedding read from the checkpoint (agx_ai/vllm/intel/disk_embedding.py).

The gather on the GPU is tested in the image by vllm-intel/kernels/test_disk_embedding.py.
"""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
import struct
import sys
import types

import numpy as np
import pytest

from tests.vllm.intel.test_vllm_intel import _StubModule

pytest.importorskip("torch")

VOCAB: int = 37
DIM: int = 64
EMBEDDING: str = "model.language_model.embed_tokens.weight"


@pytest.fixture
def emb(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The module disk_embedding, imported with stubs of the vLLM modules that it uses, its state reset."""
    for name in ("vllm", "vllm.config", "vllm.logger"):
        monkeypatch.setitem(sys.modules, name, _StubModule(name))
    sys.modules["vllm.logger"].init_logger = logging.getLogger  # type: ignore[attr-defined]
    sys.modules["vllm.config"].get_current_vllm_config_or_none = lambda: None  # type: ignore[attr-defined]
    for name in ("agx_ai.vllm.intel.ocl", "agx_ai.vllm.intel.disk_embedding"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("agx_ai.vllm.intel.disk_embedding")


def _write_checkpoint(directory: Path) -> np.ndarray:
    """A checkpoint of two files, the embedding (BF16 as uint16) after another tensor in the second; returns it."""
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 1 << 16, (VOCAB, DIM), dtype=np.uint16)
    other = rng.integers(0, 1 << 16, (3, 5), dtype=np.uint16)
    header: dict[str, object] = {
        "__metadata__": {"format": "pt"},
        "model.layers.0.mlp.weight": {"dtype": "BF16", "shape": [3, 5], "data_offsets": [0, other.nbytes]},
        EMBEDDING: {"dtype": "BF16", "shape": [VOCAB, DIM], "data_offsets": [other.nbytes, other.nbytes + rows.nbytes]},
    }
    raw = json.dumps(header).encode()
    with (directory / "model-2.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(other.tobytes())
        f.write(rows.tobytes())
    (directory / "model-1.safetensors").write_bytes(b"")
    index = {"weight_map": {"lm_head.weight": "model-1.safetensors", "model.layers.0.mlp.weight": "model-2.safetensors",
                            EMBEDDING: "model-2.safetensors"}}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return rows


def test_enabled_and_skip(emb: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """additional-config's embedding_on_ssd turns it on, and then only the language model's embedding is skipped."""
    assert not emb.skip_weight(EMBEDDING)
    config = types.SimpleNamespace(additional_config={"embedding_on_ssd": True},
                                   model_config=types.SimpleNamespace(model="/m"))
    monkeypatch.setattr(emb, "get_current_vllm_config_or_none", lambda: config)
    assert emb.enabled()
    assert emb._State.model == "/m"  # noqa: SLF001
    for name in (EMBEDDING, "model.embed_tokens.weight", "embed_tokens.weight"):
        assert emb.skip_weight(name), name
    for name in ("model.visual.embed_tokens.weight", "mtp.embed_tokens.weight", "lm_head.weight",
                 "model.language_model.embed_tokens.weight_scale", "model.layers.0.ple.ngram_embedding.weight"):
        assert not emb.skip_weight(name), name


def test_disabled(emb: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the key, nothing changes."""
    config = types.SimpleNamespace(additional_config={"expert_cache_gib": 8},
                                   model_config=types.SimpleNamespace(model="/m"))
    monkeypatch.setattr(emb, "get_current_vllm_config_or_none", lambda: config)
    assert not emb.enabled()
    assert not emb.skip_weight(EMBEDDING)


def test_rows(emb: types.ModuleType, tmp_path: Path) -> None:
    """The rows from the file reads and from the module's memory map equal those written."""
    rows = _write_checkpoint(tmp_path)
    ids = np.array([0, 5, VOCAB - 1, 5])
    got = emb.checkpoint_rows(str(tmp_path), ids)
    assert np.array_equal(got.view(np.uint16), rows[ids])
    module = emb.DiskTokenEmbedding(VOCAB, DIM)
    assert module.num_embeddings == VOCAB
    assert module.row_bytes == DIM * 2
    assert tuple(module.weight.shape) == (0, DIM)
    mapped = module._rows.view(np.uint16).reshape(VOCAB, DIM)  # noqa: SLF001
    assert np.array_equal(mapped, rows)
    assert module._base == module._rows.ctypes.data  # noqa: SLF001


def test_wrong_shape(emb: types.ModuleType, tmp_path: Path) -> None:
    """A model whose embedding is narrower or shorter than the checkpoint's is refused."""
    _write_checkpoint(tmp_path)
    emb.checkpoint_rows(str(tmp_path), np.zeros(1, dtype=np.int64))
    with pytest.raises(ValueError, match="shape"):
        emb.DiskTokenEmbedding(VOCAB, DIM * 2)
    with pytest.raises(ValueError, match="shape"):
        emb.DiskTokenEmbedding(VOCAB + 1, DIM)
