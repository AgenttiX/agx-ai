"""Tests of rvii_replay.py and rvii_prepare.py in agx_ai/vllm/nemochonk (Mistral 5 Nano's expert worker)."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from agx_ai.vllm.nemochonk import rvii_bench, rvii_prepare, rvii_replay


def test_offsets() -> None:
    """The offsets have the alignments of experts/rvii.h."""
    off = rvii_bench.offsets()
    assert off["slot_of"] == 32
    for name in ("req_number", "x", "resp_number", "y"):
        assert off[name] % 64 == 0
    assert off["job"] == off["tokens"] + 8
    assert off["x"] >= off["job"] + rvii_bench.MAX_JOBS * ctypes.sizeof(rvii_bench.Job)


def test_slots() -> None:
    """The slots of a request's jobs are read and replaced, and nothing else changes."""
    jobs = [(7, 1, 0, 0, 0, 0, .5, 0, 0, 0), (9, 2, 0, 1, 0, 0, .25, .75, 0, 0)]
    request = struct.pack("<ii", 2, len(jobs)) + b"".join(struct.pack("<ii4i4f", *job) for job in jobs)
    assert rvii_replay.job_slots(request) == [7, 9]
    changed = rvii_replay.with_slots(request, [3, 4])
    assert rvii_replay.job_slots(changed) == [3, 4]
    assert rvii_replay.with_slots(changed, [7, 9]) == request


def test_split() -> None:
    """Each request has one row of y per token."""
    requests = [(struct.pack("<ii", tokens, 1), b"") for tokens in (2, 1, 3)]
    parts = rvii_replay.split(np.arange(6 * rvii_bench.LATENT), requests)
    assert [len(p) // rvii_bench.LATENT for p in parts] == [2, 1, 3]
    assert parts[1][0] == 2 * rvii_bench.LATENT


def test_summary() -> None:
    """The fitted line and the groups by the number of jobs."""
    jobs = np.array([1, 2, 4, 10])
    times = 30.0 + 4 * jobs
    assert rvii_replay.fit(jobs, times) == pytest.approx((30, 4))
    text = rvii_replay.summary(jobs, times)
    assert "30 + 4.00 us per job" in text
    assert "1: 34, 2: 38, 3-4: 46, 8-12: 70" in text


def test_index_lines(tmp_path: Path) -> None:
    """The offsets of an expert's tensors count from the start of the shard."""
    names = [f"layers.5.experts.{e}.{part}" for e in (0, 1)
             for part in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")]
    header = json.dumps({n: {"dtype": "U8", "shape": [4], "data_offsets": [4 * i, 4 * i + 4]}
                         for i, n in enumerate(names)}).encode()
    (tmp_path / "a.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(range(32)))
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(names, "a.safetensors")}))
    (tmp_path / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "ME"}))
    line, = rvii_prepare.index_lines(tmp_path, [(0, 1)])
    block, expert, path, *offsets = line.split()
    assert (block, expert) == ("0", "1")
    data = Path(path).read_bytes()
    assert [data[int(o)] for o in offsets] == [16, 20, 24, 28]
