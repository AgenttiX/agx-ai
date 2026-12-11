"""Check that the GPU computes and stores correctly, for testing clock offsets (gpu-undervolt.md).

Repeats fixed calculations and compares their results bit by bit with a reference, which the first run saves and which
therefore has to be made at the default clocks. A GPU that is clocked too high for its voltage often gives wrong
numbers before it crashes. Needs PyTorch and ~1.6 GB of VRAM, so run it in the vLLM image with the server stopped.

- Arithmetic: FP32 and FP16 matrix products (cuBLAS) and chains of int32 operations.
- Memory: the rest of the VRAM is filled with a pattern, copied within the GPU and compared.
- Every ~20 s of load are followed by a pause, as the highest clocks come when a cool GPU starts to work.

The printed speeds tell whether an offset helps. An offset of the memory that makes the copies slower is too high, even
without errors.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import itertools
import json
from pathlib import Path
import sys
import time

import torch

DEVICE = "cuda"
N = 2048
LOAD_S = 20.0


def checksum(x: torch.Tensor) -> int:
    """A sum over the bits of x that changes with any single wrong value."""
    bits = x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32).flatten().to(torch.int64)
    weights = torch.arange(1, bits.numel() + 1, device=x.device, dtype=torch.int64)
    return int((bits * weights).sum())


def make_tests() -> dict[str, Callable[[], torch.Tensor]]:
    """The calculations with their fixed inputs (from the CPU's generator, which the clocks do not affect)."""
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(N, N, generator=gen).to(DEVICE)
    b = torch.randn(N, N, generator=gen).to(DEVICE)
    a16, b16 = a.half() / 16, b.half() / 16
    i = torch.randint(-(2**31), 2**31 - 1, (4 * N, N), generator=gen, dtype=torch.int32).to(DEVICE)

    def integers() -> torch.Tensor:
        x = i.clone()
        for k in range(4):
            x.mul_(1664525 + 2 * k).add_(1013904223).bitwise_xor_(x >> 13)
        return x

    return {"FP32 matmul": lambda: a @ b, "FP16 matmul": lambda: a16 @ b16, "int32": integers}


def memory_errors(buffers: list[torch.Tensor], seed: int) -> int:
    """Fill the first buffer with a pattern, copy it through the others and count the values that differ."""
    pattern = torch.arange(buffers[0].numel(), device=DEVICE, dtype=torch.int32).mul_(1664525).add_(seed)
    buffers[0].copy_(pattern)
    for source, target in itertools.pairwise(buffers):
        target.copy_(source)
    return sum(int((x != pattern).sum()) for x in buffers)


def main() -> int:
    """Run the checks for the given time and print the errors and the speeds."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=20)
    parser.add_argument("--pause", type=float, default=5, help="seconds without load after every ~20 s")
    parser.add_argument("--buffers", type=int, default=18, help="buffers of 64 MiB for the memory check")
    parser.add_argument("--reference", type=Path, required=True,
                        help="JSON file with the results at the default clocks, written if it does not exist")
    args = parser.parse_args()

    tests = make_tests()
    buffers = [torch.empty(16 << 20, dtype=torch.int32, device=DEVICE) for _ in range(args.buffers)]
    if args.reference.exists():
        reference: dict[str, int] = json.loads(args.reference.read_text())
    else:
        reference = {name: checksum(test()) for name, test in tests.items()}
        args.reference.write_text(json.dumps(reference, indent=2) + "\n")
        print(f"Saved the reference {args.reference}: this has to be a run at the default clocks")

    errors = dict.fromkeys([*tests, "memory"], 0)
    runs = dict.fromkeys(errors, 0)
    seconds = dict.fromkeys(errors, 0.0)
    end = time.monotonic() + args.minutes * 60
    while time.monotonic() < end:
        pause_at = time.monotonic() + LOAD_S
        while time.monotonic() < pause_at:
            for name, test in tests.items():
                start = time.monotonic()
                for _ in range(10):
                    errors[name] += checksum(test()) != reference[name]
                seconds[name] += time.monotonic() - start
                runs[name] += 10
            start = time.monotonic()
            errors["memory"] += memory_errors(buffers, runs["memory"])
            seconds["memory"] += time.monotonic() - start
            runs["memory"] += 1
        time.sleep(args.pause)

    for name, count in errors.items():
        print(f"{name}: {count} errors, {runs[name]} runs, {1000 * seconds[name] / runs[name]:.2f} ms per run")
    total = sum(errors.values())
    print("NO ERRORS" if total == 0 else "ERRORS: this offset is too high")
    return int(total > 0)


if __name__ == "__main__":
    sys.exit(main())
