"""Tests of the report of agx_ai.benchmark.vllm.memprobe."""

from agx_ai.benchmark.vllm.memprobe import MIB, site, summary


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
