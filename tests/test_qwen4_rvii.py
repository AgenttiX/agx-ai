"""Tests of agx_ai/vllm/qwen4_rvii/q4r_prepare.py (the expert layout of the Radeon VII worker of Qwen4-35B-A3B)."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pytest

from agx_ai.vllm.qwen4_rvii import q4r_prepare as qp

H: int = qp.HIDDEN
INTER: int = qp.INTER


def write_checkpoint(path: Path, tensors: dict[str, np.ndarray]) -> dict[str, str]:
    """A safetensors file with the given tensors (uint16 arrays are stored as BF16); returns its weight map."""
    header: dict[str, dict] = {}
    data = b""
    for name, a in tensors.items():
        dtype = {np.dtype(np.int32): "I32", np.dtype(np.uint16): "BF16"}[a.dtype]
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + a.nbytes]}
        data += a.tobytes()
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)
    return dict.fromkeys(tensors, path.name)


def bf16(a: np.ndarray) -> np.ndarray:
    """FP32 to BF16 (truncated) as uint16."""
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


@pytest.fixture
def expert(tmp_path: Path) -> tuple[bytes, dict[str, np.ndarray]]:
    """Expert 3 of layer 1 with random weights, packed."""
    rng = np.random.default_rng(0)
    t: dict[str, np.ndarray] = {}
    shapes = {"gate": (INTER, H), "up": (INTER, H), "down": (H, INTER)}
    for m, (n, k) in shapes.items():
        t[f"{m}_packed"] = rng.integers(-(2**31), 2**31, (n, k // 8), dtype=np.int64).astype(np.int32)
        t[f"{m}_scale"] = bf16(rng.uniform(1e-3, 1e-1, (n, k // 128)))
    names = {qp.PREFIX.format(1, 3, m, f"weight_{s}"): t[f"{m}_{s}"] for m in shapes for s in ("packed", "scale")}
    qp._shards.clear()  # noqa: SLF001 (a fresh mmap of this test's file)
    wm = write_checkpoint(tmp_path / "model.safetensors", names)
    return qp.pack_expert(tmp_path, wm, 1, 3), t


def i32(b: bytes, off: int) -> int:
    """The int32 at a byte offset."""
    return struct.unpack_from("<i", b, off)[0]


def f16(b: bytes, off: int) -> float:
    """The FP16 at a byte offset."""
    return float(np.frombuffer(b, np.float16, 1, off)[0])


def scale(t: dict[str, np.ndarray], m: str, n: int, g: int) -> float:
    """The BF16 scale of a projection as a float."""
    return float((t[f"{m}_scale"][n, g].astype(np.uint32) << 16).view(np.float32))


def test_layout(expert: tuple[bytes, dict[str, np.ndarray]]) -> None:
    """Each packed int32 and scale is where qwen4_rvii_worker.hip reads it (see its header comment)."""
    b, t = expert
    assert len(b) == qp.EXPERT_BYTES == 1622016
    rng = np.random.default_rng(1)
    for _ in range(200):
        # gate/up: [cb][g][s][lane] x {gate r, up r, gate r+1, up r+1}, r = 16 g + 2 s
        cb, g, s, lane, h = (int(rng.integers(n)) for n in (qp.CBI, qp.NGU, 8, 64, 2))
        c, r = 64 * cb + lane, 16 * g + 2 * s + h
        base = (((cb * qp.NGU + g) * 8 + s) * 64 + lane) * 16 + h * 8
        assert i32(b, base) == t["gate_packed"][c, r]
        assert i32(b, base + 4) == t["up_packed"][c, r]
        so = qp.GU_W + ((cb * qp.NGU + g) * 64 + lane) * 4
        assert f16(b, so) == pytest.approx(scale(t, "gate", c, g), rel=1e-3)
        assert f16(b, so + 2) == pytest.approx(scale(t, "up", c, g), rel=1e-3)
        # down: [cb][g][s][lane] x rows r..r+3, r = 16 g + 4 s
        cb, g, s, lane, h = (int(rng.integers(n)) for n in (qp.CBH, qp.NGD, 4, 64, 4))
        c, r = 64 * cb + lane, 16 * g + 4 * s + h
        base = qp.GU_W + qp.GU_S + (((cb * qp.NGD + g) * 4 + s) * 64 + lane) * 16
        assert i32(b, base + 4 * h) == t["down_packed"][c, r]
        so = qp.GU_W + qp.GU_S + qp.DN_W + ((cb * qp.NGD + g) * 64 + lane) * 2
        assert f16(b, so) == pytest.approx(scale(t, "down", c, g), rel=1e-3)


def test_layers_and_cache_dir(tmp_path: Path) -> None:
    """Layer specifications and the cache directory named after them."""
    assert qp.parse_layers("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]
    assert qp.cache_dir(tmp_path, [0, 1, 2, 3, 8, 10, 11]).name == "layers-0-3_8_10-11"
    assert qp.cache_dir(tmp_path, list(range(40))).name == "layers-0-39"
    with pytest.raises(ValueError, match="invalid layers"):
        qp.parse_layers("38-40")
