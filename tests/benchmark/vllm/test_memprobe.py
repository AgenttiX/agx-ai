"""Tests of the report of agx_ai.benchmark.vllm.memprobe."""

from agx_ai.benchmark.vllm.memprobe import MIB, peak, site, summary


def _block(size: int, state: str, filename: str = "", line: int = 0) -> dict:
    frames = [{"filename": "/x/torch/cuda/memory.py", "line": 1, "name": "alloc"}]
    if filename:
        frames.append({"filename": f"/v/site-packages/{filename}", "line": line, "name": "f"})
    return {"size": size, "state": state, "frames": frames}


def test_summary() -> None:
    """Segments with their inactive gaps, and live allocations grouped by their first frame outside PyTorch."""
    snapshot = {"segments": [
        {"total_size": 20 * MIB, "allocated_size": 12 * MIB, "stream": 0, "blocks": [
            _block(8 * MIB, "active_allocated", "a.py", 3), _block(4 * MIB, "active_allocated", "a.py", 3),
            _block(8 * MIB, "inactive"),
        ]},
        {"total_size": 2 * MIB, "allocated_size": 2 * MIB, "stream": 7, "blocks": [
            _block(2 * MIB, "active_allocated", "b.py", 5),
        ]},
    ]}
    lines = summary(snapshot, top=1)
    assert lines[0] == "2 segments: reserved 22.0 MiB, allocated 14.0 MiB, inactive 8.0 MiB"
    assert "20.0 MiB on stream 0: allocated 12.0, inactive 8.0 in 1 gaps (largest 8.0)" in lines[1]
    assert lines[4].split() == ["12.0", "2", "a.py:3:f"]
    assert lines[5].split()[0] == "2.0"
    assert site({"frames": []}) == "?"


def _event(action: str, addr: int, mib: int, filename: str) -> dict:
    return {"action": action, "addr": addr, **_block(mib * MIB, "", filename, 1)}


def test_peak() -> None:
    """The segments and allocations at the highest reserved memory, not those of the end."""
    trace = [
        _event("segment_alloc", 1, 20, "a.py"), _event("alloc", 1, 15, "a.py"),
        _event("segment_alloc", 2, 40, "b.py"), _event("alloc", 2, 30, "b.py"),
        _event("free_requested", 2, 30, "b.py"), _event("free_completed", 2, 30, "b.py"),
        _event("segment_free", 2, 40, "b.py"), _event("segment_alloc", 3, 10, "c.py"), _event("alloc", 3, 9, "c.py"),
    ]
    lines = peak({"segments": [], "device_traces": [trace]})
    assert lines[0] == "peak at event 2 of 9: reserved 60.0 MiB in 2 segments, allocated 45.0 MiB"
    report = "\n".join(lines)
    assert "b.py:1:f" in lines[3]
    assert "c.py" not in report
    assert "30.0     1  b.py:1:f" in report
