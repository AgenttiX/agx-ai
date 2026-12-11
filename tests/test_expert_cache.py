"""Tests of the cache of MoE experts on the SSD (agx_ai/vllm/intel/expert_cache.py, vllm-intel/expert_cache.cpp)."""

from __future__ import annotations

from collections.abc import Iterator
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import types
from typing import Any

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("expert_cache", _ROOT / "agx_ai" / "vllm" / "intel" / "expert_cache.py")
assert _SPEC is not None
assert _SPEC.loader is not None
expert_cache: types.ModuleType = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(expert_cache)

LAYERS: int = 3
EXPERTS: int = 8
HIDDEN: int = 256
INTER: int = 128
GROUP: int = 128
SLOTS: int = 26
SHAPES: dict[str, tuple[int, int]] = {"gate": (INTER, HIDDEN), "up": (INTER, HIDDEN), "down": (HIDDEN, INTER)}


@pytest.fixture(scope="module", autouse=True)
def _library(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Build the reader with the command in its header."""
    if shutil.which("g++") is None or platform.machine() != "x86_64":
        pytest.skip("needs g++ on x86-64")
    out = tmp_path_factory.mktemp("lib") / "libexpert_cache.so"
    subprocess.run(["g++", "-O2", "-mavx2", "-mf16c", "-shared", "-fPIC", "-pthread", "-o", str(out),
                    str(_ROOT / "vllm-intel" / "expert_cache.cpp")], check=True)
    expert_cache.__dict__["LIBRARY"] = str(out)


def _checkpoint(path: Path, layers: int) -> dict[tuple[int, int, str, str], np.ndarray]:
    """A checkpoint of layers - 1 layers and an MTP layer in three files, the last expert split between two of them."""
    rng = np.random.default_rng(0)
    tensors: dict[tuple[int, int, str, str], np.ndarray] = {}
    files: list[list[tuple[str, np.ndarray]]] = [[("model.norm.weight", np.zeros(7, np.uint16))], [], []]
    for kind in ("packed", "scale"):
        for layer in range(layers):
            for expert in range(EXPERTS):
                for proj in ("down", "gate", "up"):
                    n, k = SHAPES[proj]
                    if kind == "packed":
                        value = rng.integers(-(2**31), 2**31, (n, k // 8)).astype(np.int32)
                    else:
                        value = (rng.random((n, k // GROUP), np.float32).view(np.uint32) >> 16).astype(np.uint16)
                    tensors[layer, expert, proj, kind] = value
                    mtp = layer == layers - 1
                    prefix = "mtp.layers.0" if mtp else f"model.language_model.layers.{layer}"
                    last = (layer, expert, proj) == (layers - 2, EXPERTS - 1, "up")
                    files[1 if mtp else 2 if last else 0].append(
                        (f"{prefix}.mlp.experts.{expert}.{proj}_proj.weight_{kind}", value))
    weight_map: dict[str, str] = {}
    for i, content in enumerate(files):
        header: dict[str, dict[str, object]] = {}
        offset = 0
        for name, value in content:
            dtype = "I32" if value.dtype == np.int32 else "BF16"
            header[name] = {"dtype": dtype, "shape": list(value.shape), "data_offsets": [offset, offset + value.nbytes]}
            offset += value.nbytes
            weight_map[name] = f"{i}.safetensors"
        text = json.dumps(header).encode()
        (path / f"{i}.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(
            value.tobytes() for _, value in content))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return tensors


class _Cache:
    """A cache with its arrays and the checkpoint's tensors."""

    def __init__(self, path: Path, slots: int = SLOTS, layers: int = LAYERS) -> None:
        self.tensors: dict[tuple[int, int, str, str], np.ndarray] = _checkpoint(path, layers)
        self.w13: np.ndarray = np.zeros((slots, 2 * INTER, HIDDEN // 8), np.int32)
        self.w2: np.ndarray = np.zeros((slots, HIDDEN, INTER // 8), np.int32)
        self.s13: np.ndarray = np.zeros((slots, 2 * INTER, HIDDEN // GROUP), np.float16)
        self.s2: np.ndarray = np.zeros((slots, HIDDEN, INTER // GROUP), np.float16)
        files = expert_cache.ExpertFiles(path, layers - 1)
        self.cache: Any = expert_cache.ExpertCache(files, self.w13, self.w2, self.s13, self.s2, threads=3)

    def check(self, layer: int, experts: list[int], *, cold: bool = False, ahead: np.ndarray | None = None) -> None:
        """Serve a routing (each expert twice, and padding) and compare the slots' contents with the checkpoint."""
        routing = np.array([*experts, -1, *experts], np.int32)
        slots = self.cache.serve(layer, routing, cold=cold, ahead=ahead)
        assert slots[len(experts)] == 0
        assert (slots[len(experts) + 1 :] == slots[: len(experts)]).all()
        table = dict(zip(experts, slots.tolist(), strict=False))
        assert len({int(table[e]) for e in experts}) == len(experts)
        for e in experts:
            for proj, weight, scale, rows in (("gate", self.w13, self.s13, slice(0, INTER)),
                                              ("up", self.w13, self.s13, slice(INTER, None)),
                                              ("down", self.w2, self.s2, slice(None))):
                np.testing.assert_array_equal(weight[table[e]][rows], self.tensors[layer, e, proj, "packed"])
                want = (self.tensors[layer, e, proj, "scale"].astype(np.uint32) << 16).view(np.float32)
                np.testing.assert_array_equal(scale[table[e]][rows], want.astype(np.float16))


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[_Cache]:
    """A cache of SLOTS of the LAYERS * EXPERTS experts."""
    c = _Cache(tmp_path)
    yield c
    c.cache.close()


def test_all_experts(cache: _Cache) -> None:
    """Every expert is read correctly, also the one in two files (one read more) and those of the MTP drafter."""
    assert len(cache.cache.files.spans) == 2 * LAYERS * EXPERTS + 1
    for layer in range(LAYERS):
        cache.check(layer, list(range(EXPERTS)), cold=True)


def test_random_use(tmp_path: Path) -> None:
    """Random steps with and without reading ahead: always the right weights, with many evictions."""
    c = _Cache(tmp_path, slots=3 * EXPERTS)
    rng = np.random.default_rng(1)
    for step in range(2000):
        layer, cold = step % LAYERS, bool(step % 50 < 10)
        ahead = np.arange(EXPERTS, dtype=np.int32) if step % 3 and layer + 1 < LAYERS else None
        c.check(layer, sorted(rng.choice(EXPERTS, rng.integers(1, EXPERTS + 1), replace=False).tolist()), cold=cold,
                ahead=ahead)
    used, missed, read_ahead, _ = c.cache.stats()
    assert used > missed > 0
    assert read_ahead > 0
    assert c.cache.stats()[:3] == (0, 0, 0)
    c.cache.close()


def test_eviction(tmp_path: Path) -> None:
    """Prompts replace the experts of prompts, and generated tokens the least recently used ones."""
    c = _Cache(tmp_path, slots=3 * EXPERTS, layers=6)
    for layer in (0, 1):
        c.check(layer, [0, 1, 2])
    for _ in range(3):
        for layer in range(6):
            c.check(layer, [4, 5, 6, 7], cold=True)
    assert (c.cache.slot_of()[:2, :3] >= 0).all()
    # The generated tokens use expert 0 of layer 0 again and then new ones: 5 + 19 experts fill the cache.
    c.check(0, [0])
    for layer in (2, 3, 4):
        c.check(layer, list(range(6)))
    assert (c.cache.slot_of()[:2, :3] >= 0).all()
    # Two more: experts 1 and 2 of layer 0 are the least recently used ones.
    c.check(5, [0, 1])
    table = c.cache.slot_of()
    assert table[0, 0] >= 0
    assert (table[0, 1:3] < 0).all()
    assert (table[1, :3] >= 0).all()
    c.cache.close()


def test_too_small(tmp_path: Path) -> None:
    """A cache needs room for three layers."""
    with pytest.raises(ValueError, match="smaller than three layers"):
        _Cache(tmp_path, slots=3 * EXPERTS - 1)


def test_read_error(cache: _Cache) -> None:
    """A failed read is reported instead of computing with wrong weights."""
    for name in ("0.safetensors", "1.safetensors", "2.safetensors"):
        with (cache.cache.files.model / name).open("r+b") as f:
            f.truncate(4096)
    with pytest.raises(OSError, match="reading the experts"):
        cache.check(1, [5])


def test_weight_names() -> None:
    """Only the tensors that the cache reads are skipped by vLLM's loader."""
    prefix = "model.language_model.layers.3.mlp"
    assert expert_cache.is_expert_weight(f"{prefix}.experts.12.gate_proj.weight_packed")
    assert expert_cache.is_expert_weight("mtp.layers.0.mlp.experts.255.down_proj.weight_scale")
    assert not expert_cache.is_expert_weight(f"{prefix}.experts.12.gate_proj.weight_shape")
    assert not expert_cache.is_expert_weight(f"{prefix}.shared_expert.gate_proj.weight_packed")
