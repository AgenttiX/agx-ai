r"""Where the VRAM of a vLLM server goes: PyTorch's allocations with the code that made them, at the peak.

Two parts:

- **In the server** (``AGX_MEMPROBE=1``): imported into every Python process of the container through a ``.pth`` file
  (mounted, see below). In a process that initializes CUDA (the engine core), a thread starts PyTorch's allocation
  history with Python stacks, and writes ``torch.cuda.memory._snapshot()`` to ``/snap`` when the allocator runs out of
  memory (an observer of the allocator), or when the file ``/snap/trigger`` appears. To catch the peak of a request, cap
  PyTorch just below it, e.g. ``per_process_memory_fraction:0.92`` in ``PYTORCH_CUDA_ALLOC_CONF``: the snapshot then
  shows the state at the failing allocation.
- **On the host**, ``python -m agx_ai.benchmark.vllm.memprobe SNAPSHOT``: the reserved, allocated and inactive memory
  per segment (the inactive part of a segment is what the allocator holds but cannot use), and the live allocations
  grouped by the code that made them. With ``--peak``, the same at the moment of the highest reserved memory, replayed
  from the allocation history of the snapshot (e.g. a trigger after the start, to see the peak of the warm-up; it needs
  the history from the first allocation on, see ``AGX_MEMPROBE_ENTRIES``). Needs only Python's standard library.

Example (the vLLM image of vllm-t480; ``P`` is its site-packages):

    P=/opt/venv/lib/python3.12/site-packages; mkdir -p /tmp/snap /tmp/memprobe
    cp agx_ai/benchmark/vllm/memprobe.py /tmp/memprobe/agx_memprobe.py
    echo "import agx_memprobe" > /tmp/memprobe/agx_memprobe.pth
    DOCKER_ARGS="... -e AGX_MEMPROBE=1 -v /tmp/memprobe/agx_memprobe.py:$P/agx_memprobe.py:ro \
        -v /tmp/memprobe/agx_memprobe.pth:$P/agx_memprobe.pth:ro -v /tmp/snap:/snap" \
        uv run -m agx_ai.benchmark.vllm.test_server ...
    sudo python3 -m agx_ai.benchmark.vllm.memprobe /tmp/snap/oom-*.pickle   # written by root

The history costs some host time per allocation, so do not benchmark speed with it.
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import pickle
import sys
import threading
import time
from typing import Any

MIB: int = 2**20
SNAP_DIR: Path = Path(os.environ.get("AGX_MEMPROBE_DIR", "/snap"))


def _dump(tag: str) -> None:
    """Write a snapshot of the allocator to SNAP_DIR."""
    import torch  # noqa: PLC0415 - only in the server, which has it

    path = SNAP_DIR / f"{tag}-{os.getpid()}-{int(time.time())}.pickle"
    with path.open("wb") as f:
        pickle.dump(torch.cuda.memory._snapshot(), f)  # noqa: SLF001
    print(f"agx_memprobe: wrote {path}", file=sys.stderr, flush=True)


def _record() -> None:
    """Wait until this process uses CUDA, then record its allocations and dump them on an OOM or a trigger."""
    while True:
        time.sleep(1)
        torch = sys.modules.get("torch")
        # torch may still be importing in another thread (no torch.cuda yet).
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_initialized():
            break
    import torch  # noqa: PLC0415

    entries = int(os.environ.get("AGX_MEMPROBE_ENTRIES", "300000"))
    torch.cuda.memory._record_memory_history(max_entries=entries, stacks="python")  # noqa: SLF001
    dumped: list[bool] = []

    def on_oom(device: int, alloc: int, device_alloc: int, device_free: int) -> None:
        if not dumped:
            dumped.append(True)
            _dump("oom")

    torch._C._cuda_attach_out_of_memory_observer(on_oom)  # noqa: SLF001  # pyrefly: ignore[missing-attribute]
    print(f"agx_memprobe: recording in {os.getpid()}", file=sys.stderr, flush=True)
    trigger = SNAP_DIR / "trigger"
    while True:
        time.sleep(1)
        if trigger.exists():
            trigger.unlink()
            _dump("trigger")


def _start() -> None:
    threading.Thread(target=_record, name="agx_memprobe", daemon=True).start()


def site(block: dict[str, Any], depth: int = 3) -> str:
    """The code that made an allocation: its first frames outside PyTorch."""
    frames = [f for f in block.get("frames", []) if "/torch/" not in f["filename"]] or block.get("frames", [])
    names = [f"{f['filename'].split('site-packages/')[-1]}:{f['line']}:{f['name']}" for f in frames[:depth]]
    return " < ".join(names) or "?"


def summary(snapshot: dict[str, Any], top: int = 40) -> list[str]:
    """The lines of the report of a snapshot."""
    segments = snapshot["segments"]
    reserved = sum(s["total_size"] for s in segments)
    allocated = sum(s["allocated_size"] for s in segments)
    lines = [f"{len(segments)} segments: reserved {reserved / MIB:.1f} MiB, allocated {allocated / MIB:.1f} MiB, "
             f"inactive {(reserved - allocated) / MIB:.1f} MiB"]
    for s in sorted(segments, key=lambda s: -s["total_size"]):
        gaps = [b["size"] for b in s["blocks"] if b["state"] == "inactive"]
        lines.append(f"  {s['total_size'] / MIB:8.1f} MiB on stream {s['stream']}: "
                     f"allocated {s['allocated_size'] / MIB:.1f}, inactive {sum(gaps) / MIB:.1f} in {len(gaps)} gaps "
                     f"(largest {max(gaps, default=0) / MIB:.1f})")
    sizes: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for s in segments:
        for b in s["blocks"]:
            if b["state"].startswith("active"):
                key = site(b)
                sizes[key] += b["size"]
                counts[key] += 1
    lines.append("live allocations by code (MiB, count):")
    shown = sizes.most_common(top)
    lines += [f"{size / MIB:8.1f} {counts[key]:5d}  {key}" for key, size in shown]
    lines.append(f"{(sum(sizes.values()) - sum(size for _, size in shown)) / MIB:8.1f}        the rest")
    return lines


def _by_site(blocks: list[dict[str, Any]], top: int) -> list[str]:
    """The sizes of allocations or segments by the code that made them."""
    sizes: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for block in blocks:
        key = site(block)
        sizes[key] += block["size"]
        counts[key] += 1
    return [f"{size / MIB:8.1f} {counts[key]:5d}  {key}" for key, size in sizes.most_common(top)]


def peak(snapshot: dict[str, Any], top: int = 40) -> list[str]:
    """The lines of the report of the highest reserved memory in the allocation history (of the first device)."""
    events = snapshot["device_traces"][0]
    reserved = highest = 0
    end = 0
    for i, event in enumerate(events):
        if event["action"] == "segment_alloc":
            reserved += event["size"]
        elif event["action"] == "segment_free":
            reserved -= event["size"]
        if reserved > highest:
            highest, end = reserved, i
    segments: dict[int, dict[str, Any]] = {}
    blocks: dict[int, dict[str, Any]] = {}
    # The allocation that needed the last segment follows it.
    for event in events[:end + 2]:
        action, addr = event["action"], event.get("addr", 0)
        if action == "segment_alloc":
            segments[addr] = event
        elif action == "segment_free":
            segments.pop(addr, None)
        elif action == "alloc":
            blocks[addr] = event
        elif action == "free_completed":
            blocks.pop(addr, None)
    allocated = sum(b["size"] for b in blocks.values())
    return [
        f"peak at event {end} of {len(events)}: reserved {highest / MIB:.1f} MiB in {len(segments)} segments, "
        f"allocated {allocated / MIB:.1f} MiB",
        "the last segment was made by:",
        *(f"          {f['filename']}:{f['line']}:{f['name']}" for f in events[end].get("frames", [])),
        "segments by code (MiB, count):", *_by_site(list(segments.values()), top),
        "live allocations by code (MiB, count):", *_by_site(list(blocks.values()), top),
    ]


def main() -> int:
    """Print the report of a snapshot file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path, help="pickle written by the server part")
    parser.add_argument("--top", type=int, default=40, help="code sites to list (default %(default)s)")
    parser.add_argument("--peak", action="store_true",
                        help="report the highest reserved memory of the allocation history instead of the last state")
    args = parser.parse_args()
    with args.snapshot.open("rb") as f:
        snapshot = pickle.load(f)
    print("\n".join((peak if args.peak else summary)(snapshot, args.top)))
    return 0


if os.environ.get("AGX_MEMPROBE") == "1":
    _start()
    # A forked child (e.g. the engine core) inherits no threads.
    os.register_at_fork(after_in_child=_start)

if __name__ == "__main__":
    sys.exit(main())
