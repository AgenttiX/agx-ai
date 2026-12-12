"""Tests of agx_ai.benchmark.vllm.profile_kernels."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from agx_ai.benchmark.vllm import profile_kernels as pk


def _trace(path: Path) -> Path:
    """A trace of 2 steps, each with 2 marker kernels and one GEMV, plus a CPU event."""
    events: list[dict[str, Any]] = [{"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 100}]
    t = 0
    for _ in range(2):
        for _ in range(2):
            events.append({"ph": "X", "cat": "kernel", "name": "void gdn_rec<64>(float*)", "ts": t, "dur": 10,
                           "args": {"stream": 7, "grid": [32, 1, 1]}})
            t += 12
        events.append({"ph": "X", "cat": "kernel", "name": "gemv_kernel<4, 2, 1>(int4 const*)", "ts": t, "dur": 30,
                       "args": {"stream": 7, "grid": [128, 1, 1]}})
        t += 40
    out = path / "trace.pt.trace.json.gz"
    with gzip.open(out, "wt") as f:
        json.dump({"traceEvents": events}, f)
    return out


def test_load_and_summarize(tmp_path: Path) -> None:
    """GPU events only, the steps counted by the marker, time per step by name and grid."""
    events = pk.load_events(_trace(tmp_path))
    assert len(events) == 6
    steps = pk.count_steps(events, "gdn_rec", 2)
    assert steps == 2
    rows = pk.summarize(events, steps)
    assert rows[0] == ("gemv_kernel<>()", (128, 1, 1), 30.0, 1.0)
    assert rows[1] == ("gdn_rec<>()", (32, 1, 1), 20.0, 2.0)


def test_step_window(tmp_path: Path) -> None:
    """A step runs from its first marker to the first marker of the next step."""
    events = pk.load_events(_trace(tmp_path))
    window = pk.step_window(events, "gdn_rec", 2, 0)
    assert [pk.short_name(e.name) for e in window] == ["gdn_rec<>()", "gdn_rec<>()", "gemv_kernel<>()"]
    with pytest.raises(ValueError, match="only 2 steps"):
        pk.step_window(events, "gdn_rec", 2, 1)


def test_missing_marker(tmp_path: Path) -> None:
    """A marker that matches nothing is an error."""
    events = pk.load_events(_trace(tmp_path))
    with pytest.raises(ValueError, match="no kernel"):
        pk.count_steps(events, "nothing", 1)


def test_short_name() -> None:
    """Template arguments and parameters are elided, long names cut."""
    assert pk.short_name("void foo<int, 4>(float*, int)") == "foo<>()"
    assert len(pk.short_name("x" * 200, width=10)) == 10
