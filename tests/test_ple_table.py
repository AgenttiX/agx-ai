"""Tests of the reader of Qwen4's PLE n-gram table (agx_ai/vllm/intel/ple_table.py): direct I/O vs. memory map."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import struct
import types

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "ple_table", Path(__file__).parents[1] / "agx_ai" / "vllm" / "intel" / "ple_table.py")
assert _SPEC is not None
assert _SPEC.loader is not None
ple_table: types.ModuleType = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ple_table)

DIM = 128
SHARD_ROWS = [37, 50, 13]


def _write_table(path: Path, header_pad: int) -> np.ndarray:
    """A safetensors file with three shards of the PLE table of layer 1 and another tensor first; returns all rows."""
    rng = np.random.default_rng(0)
    other = rng.integers(0, 1 << 16, (5, DIM), dtype=np.uint16)
    shards = [rng.integers(0, 1 << 16, (n, DIM), dtype=np.uint16) for n in SHARD_ROWS]
    header: dict[str, object] = {"__metadata__": {"pad": "x" * header_pad}}
    offset = 0
    for name, a in [("model.other.weight", other)] + [
            (f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight", s) for i, s in enumerate(shards)]:
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [offset, offset + a.nbytes]}
        offset += a.nbytes
    raw = json.dumps(header).encode()
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for a in [other, *shards]:
            f.write(a.tobytes())
    return np.concatenate([other, *shards])


def _direct_io(directory: Path) -> bool:
    """Whether the file system of directory supports O_DIRECT (tmpfs does not)."""
    probe = directory / "probe"
    probe.write_bytes(b"\0" * 4096)
    try:
        os.close(os.open(probe, os.O_RDONLY | os.O_DIRECT))
    except OSError:
        return False
    finally:
        probe.unlink()
    return True


@pytest.mark.parametrize("header_pad", [0, 3, 200])
def test_mmap_and_direct(tmp_path: Path, header_pad: int) -> None:
    """Both modes give the rows of the file, with the shard offsets, the cache, duplicates and unaligned rows."""
    directory = tmp_path
    if not _direct_io(directory):
        # Directory of the tests (on the disk) instead of a tmpfs.
        directory = Path(__file__).parent / f".ple_table_{os.getpid()}"
        directory.mkdir(exist_ok=True)
    path = directory / f"table_{header_pad}.safetensors"
    try:
        rows = _write_table(path, header_pad)
        mapped = ple_table.TableFile(path, 1, DIM, mode="mmap")
        assert mapped.mode == "mmap"
        assert mapped.dtype == "BF16"
        assert mapped.num_rows == len(rows)
        assert mapped.first.tolist() == [5, 5 + SHARD_ROWS[0], 5 + SHARD_ROWS[0] + SHARD_ROWS[1]]
        direct = ple_table.TableFile(path, 1, DIM, mode="direct", cache_mib=1, threads=3, serial_rows=4)
        rng = np.random.default_rng(1)
        for n in (1, 4, 16, 64, 300):
            want = rng.integers(0, len(rows), n)
            want[: n // 3] = want[0]  # duplicates
            np.testing.assert_array_equal(mapped.read(want), rows[want])
            np.testing.assert_array_equal(direct.read(want), rows[want])
            np.testing.assert_array_equal(direct.read(want), rows[want])  # from the cache, if direct
        if direct.mode == "direct":
            assert direct.misses == 0
    finally:
        path.unlink(missing_ok=True)
        if directory != tmp_path:
            directory.rmdir()


def test_no_layer(tmp_path: Path) -> None:
    """A file without the layer's table is an error."""
    path = tmp_path / "table.safetensors"
    _write_table(path, 0)
    with pytest.raises(ValueError, match="no PLE table of layer 2"):
        ple_table.TableFile(path, 2, DIM, mode="mmap")
