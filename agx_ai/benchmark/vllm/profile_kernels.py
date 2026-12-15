r"""The GPU time of a vLLM server per decode step, by kernel, from a torch profiler trace.

Start the server with ``profiler-config: {"profiler": "torch", "torch_profiler_dir": "/prof"}`` (and a mount for
``/prof``), warm it up, then ``POST /start_profile``, one request of ~100-300 tokens, ``POST /stop_profile``. The trace
(``*.pt.trace.json.gz``) has the kernels inside the CUDA graphs with their grids and streams.

The steps are counted by a marker kernel that runs a known number of times per step (``--marker`` regular expression,
``--per-step``), e.g. the recurrent kernel of the Gated DeltaNet layers (30 per step in Qwen4-35B-A3B). The profiler's
own step annotations are CPU-side and misattribute the kernels of CUDA graphs. Under the profiler, kernels run a bit
slower; use it for attribution, not for final numbers.

Examples:
    uv run -m agx_ai.benchmark.vllm.profile_kernels TRACE --marker gdn_rec --per-step 30
    uv run -m agx_ai.benchmark.vllm.profile_kernels TRACE --marker gdn_rec --per-step 30 --timeline 5
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
from typing import Any

GPU_CATEGORIES: tuple[str, ...] = ("kernel", "gpu_memcpy", "gpu_memset")


@dataclass(frozen=True, slots=True)
class GpuEvent:
    """One kernel, copy or memset on the GPU (times in µs)."""

    name: str
    ts: float
    dur: float
    stream: int
    grid: tuple[int, ...]

    @property
    def end(self) -> float:
        """The end time in µs."""
        return self.ts + self.dur


def load_events(path: Path) -> list[GpuEvent]:
    """The GPU events of a Chrome trace (``.json`` or ``.json.gz``), sorted by start time."""
    opener: Any = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    events = []
    for e in trace.get("traceEvents", []):
        if e.get("ph") != "X" or e.get("cat") not in GPU_CATEGORIES:
            continue
        args = e.get("args", {})
        events.append(GpuEvent(
            name=e.get("name", "?"),
            ts=float(e["ts"]),
            dur=float(e.get("dur", 0.0)),
            stream=int(args.get("stream", e.get("tid", 0)) or 0),
            grid=tuple(args.get("grid", ())),
        ))
    events.sort(key=lambda ev: ev.ts)
    return events


def count_steps(events: list[GpuEvent], marker: str, per_step: int) -> float:
    """The number of steps: the occurrences of the marker kernel divided by its count per step."""
    pattern = re.compile(marker)
    n = sum(1 for e in events if pattern.search(e.name))
    if n == 0:
        raise ValueError(f"no kernel matches the marker {marker!r}")
    return n / per_step


def short_name(name: str, width: int = 90) -> str:
    """A kernel name without its template arguments and parameters, cut to width."""
    depth, out = 0, []
    for ch in name:
        if ch in "<(":
            if depth == 0:
                out.append("<>" if ch == "<" else "()")
            depth += 1
        elif ch in ">)":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    s = "".join(out).replace("void ", "")
    return s if len(s) <= width else s[: width - 1] + "…"


def summarize(
    events: list[GpuEvent], steps: float, by_grid: bool = True
) -> list[tuple[str, tuple[int, ...], float, float]]:
    """(name, grid, µs per step, launches per step) per kernel, the most time first."""
    total: dict[tuple[str, tuple[int, ...]], float] = defaultdict(float)
    count: dict[tuple[str, tuple[int, ...]], int] = defaultdict(int)
    for e in events:
        key = (short_name(e.name), e.grid if by_grid else ())
        total[key] += e.dur
        count[key] += 1
    rows = [(k[0], k[1], t / steps, count[k] / steps) for k, t in total.items()]
    rows.sort(key=lambda r: -r[2])
    return rows


def step_window(events: list[GpuEvent], marker: str, per_step: int, index: int) -> list[GpuEvent]:
    """The events from the first marker of step ``index`` (0-based) to the first marker of the next one."""
    pattern = re.compile(marker)
    marks = [i for i, e in enumerate(events) if pattern.search(e.name)]
    starts = marks[::per_step]
    if index + 1 >= len(starts):
        raise ValueError(f"only {len(starts)} steps in the trace")
    return events[starts[index] : starts[index + 1]]


def main() -> None:
    """Print the kernel time per step and optionally one step's kernel sequence."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path, help="the profiler trace (.pt.trace.json.gz)")
    parser.add_argument("--marker", required=True, help="regular expression of a kernel that marks the steps")
    parser.add_argument("--per-step", type=int, default=1, help="occurrences of the marker per step")
    parser.add_argument("--top", type=int, default=40, help="kernels to list")
    parser.add_argument("--no-grid", action="store_true", help="group by name only, not by name and grid")
    parser.add_argument("--timeline", type=int, metavar="STEP",
                        help="also print the kernel sequence of this step (0-based)")
    args = parser.parse_args()

    events = load_events(args.trace)
    steps = count_steps(events, args.marker, args.per_step)
    rows = summarize(events, steps, by_grid=not args.no_grid)
    total = sum(r[2] for r in rows)
    launches = sum(r[3] for r in rows)
    print(f"{steps:.1f} steps, {total / 1000:.2f} ms of GPU time and {launches:.0f} launches per step")
    print(f"{'µs/step':>9} {'%':>5} {'n/step':>7}  kernel [grid]")
    for name, grid, us, n in rows[: args.top]:
        g = f" {list(grid)}" if grid else ""
        print(f"{us:9.1f} {100 * us / total:5.1f} {n:7.1f}  {name}{g}")
    rest = rows[args.top :]
    if rest:
        print(f"{sum(r[2] for r in rest):9.1f} {100 * sum(r[2] for r in rest) / total:5.1f} "
              f"{sum(r[3] for r in rest):7.1f}  ({len(rest)} more)")

    if args.timeline is not None:
        window = step_window(events, args.marker, args.per_step, args.timeline)
        t0 = window[0].ts
        span = window[-1].end - t0
        busy = sum(e.dur for e in window)
        print(f"\nstep {args.timeline}: {span / 1000:.2f} ms from first to last event, {busy / 1000:.2f} ms of kernels")
        print(f"{'start':>9} {'dur':>7} {'gap':>6} stream  kernel")
        prev_end = t0
        for e in window:
            print(f"{e.ts - t0:9.1f} {e.dur:7.1f} {e.ts - prev_end:6.1f} {e.stream:6d}  {short_name(e.name, 70)}")
            prev_end = max(prev_end, e.end)


if __name__ == "__main__":
    main()
