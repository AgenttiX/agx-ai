"""Record the served model's requests to the Radeon VII's expert worker, and replay them on a worker.

The times of the worker's kernels (vllm-rtx3090-nemochonk/rvii_experts) depend on the number of jobs, the tokens per job
and the share of nonzero activations, so they are compared with real requests and their experts. Needs NumPy. Recording
only reads the segment (experts/rvii.h) while the model generates; for a replay, the worker runs with the experts of the
recording, and vLLM must be stopped or idle. The segment belongs to root, so the replay runs in the worker's
container:

    uv run python -m agx_ai.vllm.nemochonk.rvii_replay record requests.npz
    uv run python -m agx_ai.vllm.nemochonk.rvii_replay index requests.npz --checkpoint SNAPSHOT --out index.txt
    # Instead of the running worker, with the devices, mounts and ipc of docker-compose.yml, -v $PWD:/work -w /work:
    docker run -d --name rvii-test ... --entrypoint nemochonk_rvii IMAGE index.txt
    docker exec rvii-test python -m agx_ai.vllm.nemochonk.rvii_replay replay requests.npz --reference y.npy
"""

import argparse
import ctypes
import itertools
import mmap
import os
from pathlib import Path
import struct
import time

import numpy as np

from agx_ai.vllm.nemochonk.rvii_bench import BLOCKS, EXPERTS, LATENT, MAX_JOBS, MAX_TOKENS, Job, offsets
from agx_ai.vllm.nemochonk.rvii_prepare import index_lines

SEGMENT: str = "/dev/shm/nemochonk-rvii"
X_BYTES: int = MAX_TOKENS * LATENT * 4
#: The limits of the groups by the number of jobs in the results
JOB_GROUPS: tuple[int, ...] = (1, 2, 3, 5, 8, 13, 20, 28, MAX_JOBS + 1)


def job_slots(request: bytes) -> list[int]:
    """The slots of the jobs of a request (the bytes from ``tokens`` on)."""
    jobs = struct.unpack_from("<i", request, 4)[0]
    return [struct.unpack_from("<i", request, 8 + i * ctypes.sizeof(Job))[0] for i in range(jobs)]


def with_slots(request: bytes, slots: list[int]) -> bytes:
    """The request with other slots."""
    out = bytearray(request)
    for i, slot in enumerate(slots):
        struct.pack_into("<i", out, 8 + i * ctypes.sizeof(Job), slot)
    return bytes(out)


def fit(jobs: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    """The line ``a + b * jobs`` through the times."""
    b, a = np.polyfit(jobs, times, 1)
    return float(a), float(b)


def summary(jobs: np.ndarray, times: np.ndarray) -> str:
    """The times (us) of the requests by their number of jobs."""
    parts = []
    for low, high in itertools.pairwise(JOB_GROUPS):
        chosen = times[(jobs >= low) & (jobs < high)]
        if len(chosen):
            parts.append(f"{low}-{high - 1}: {chosen.mean():.0f}" if high - low > 1 else f"{low}: {chosen.mean():.0f}")
    a, b = fit(jobs, times)
    return (f"{len(jobs)} requests, {jobs.mean():.1f} jobs: mean {times.mean():.1f} us, "
            f"median {np.median(times):.1f} us, p95 {np.percentile(times, 95):.1f} us; "
            f"{a:.0f} + {b:.2f} us per job; by jobs {', '.join(parts)}")


def split(y: np.ndarray, requests: list[tuple[bytes, bytes]]) -> list[np.ndarray]:
    """The y of each request from those of all of them."""
    sizes = [struct.unpack_from("<i", request)[0] * LATENT for request, _ in requests]
    return np.split(y, np.cumsum(sizes)[:-1])


def record(out: Path, count: int, seconds: float) -> None:
    """Save some of the requests that the server sends, with the (block, expert) of each job."""
    off = offsets()
    fd = os.open(SEGMENT, os.O_RDONLY)
    shm = mmap.mmap(fd, off["_size"], prot=mmap.PROT_READ)
    rng = np.random.default_rng()
    requests, inputs, experts = [], [], []
    last = struct.unpack_from("<Q", shm, off["req_number"])[0]
    end = time.monotonic() + seconds
    while len(requests) < count and time.monotonic() < end:
        number = struct.unpack_from("<Q", shm, off["req_number"])[0]
        if number == last:
            continue
        request, x = shm[off["tokens"]:off["x"]], shm[off["x"]:off["x"] + X_BYTES]
        slot_of = np.frombuffer(shm[off["slot_of"]:off["slot_of"] + BLOCKS * EXPERTS * 4], np.int32)
        if struct.unpack_from("<Q", shm, off["req_number"])[0] == number:  # not overwritten meanwhile
            place = {int(slot): i for i, slot in enumerate(slot_of) if slot >= 0}
            slots = job_slots(request)
            if slots and all(slot in place for slot in slots):
                requests.append(np.frombuffer(request, np.uint8))
                inputs.append(np.frombuffer(x, np.float32))
                experts.append([place[slot] for slot in slots] + [-1] * (MAX_JOBS - len(slots)))
        last = number
        time.sleep(rng.uniform(.002, .02))  # other blocks each time
    np.savez(out, requests=np.array(requests), x=np.array(inputs), experts=np.array(experts, np.int32))
    print(f"{len(requests)} requests")


def replay(file: Path, reference: Path | None, repeat: int, gap_us: float, busy: bool) -> None:
    """Send the requests to the worker, print the times and compare y with that of an earlier replay."""
    data, off = np.load(file), offsets()
    fd = os.open(SEGMENT, os.O_RDWR)
    shm = mmap.mmap(fd, off["_size"])
    counter = mmap.mmap(os.open("/dev/shm/nemochonk-busy", os.O_RDWR), 8) if busy else None
    slot_of = np.frombuffer(shm[off["slot_of"]:off["slot_of"] + BLOCKS * EXPERTS * 4], np.int32)
    requests = []
    for request, x, experts in zip(data["requests"], data["x"], data["experts"], strict=True):
        slots = [int(slot_of[e]) for e in experts if e >= 0]
        if min(slots) < 0:
            raise SystemExit("The worker does not have the experts of the recording: start it with their index")
        requests.append((with_slots(request.tobytes(), slots), x.tobytes()))
    times = np.zeros((repeat, len(requests)))
    ys: list[np.ndarray] = []
    expected = split(np.load(reference), requests) if reference is not None and reference.exists() else ys
    worst = 0.0
    for run in range(-1, repeat):  # the first time without a measurement
        for i, (request, x) in enumerate(requests):
            shm[off["tokens"]:off["x"]] = request
            shm[off["x"]:off["x"] + X_BYTES] = x
            number = struct.unpack_from("<Q", shm, off["req_number"])[0] + 1
            if counter:
                struct.pack_into("<Q", counter, 0, struct.unpack_from("<Q", counter, 0)[0] + 1)
            start = time.monotonic_ns()
            struct.pack_into("<Q", shm, off["req_number"], number)
            while struct.unpack_from("<Q", shm, off["resp_number"])[0] != number:
                if time.monotonic_ns() - start > 10_000_000_000:
                    raise SystemExit("The worker does not answer")
            end = time.monotonic_ns()
            if run >= 0:
                times[run, i] = (struct.unpack_from("<Q", shm, off["done_ns"])[0] - start) / 1e3
            tokens = struct.unpack_from("<i", request)[0]
            y = np.frombuffer(shm, np.float32, tokens * LATENT, off["y"]).copy()
            if run < 0:
                ys.append(y)
            worst = max(worst, float(np.linalg.norm(y - expected[i]) / np.linalg.norm(expected[i])))
            while time.monotonic_ns() - end < gap_us * 1000:
                pass
    jobs = np.array([struct.unpack_from("<i", request, 4)[0] for request, _ in requests])
    print(summary(jobs, np.median(times, axis=0)))
    print(f"Largest relative difference of an answer from the "
          f"{'first run' if expected is ys else 'reference'}: {worst:.1e}")
    if reference is not None and not reference.exists():
        np.save(reference, np.concatenate(ys))


def main() -> None:
    """Run a command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("record", "index", "replay"))
    parser.add_argument("file", type=Path)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=Path("index.txt"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--gap-us", type=float, default=300, help="the time between two requests")
    parser.add_argument("--busy", action="store_true",
                        help="count the requests like the CPU server: the embedding pair then gives up compute units")
    args = parser.parse_args()
    if args.command == "record":
        record(args.file, args.count, args.seconds)
    elif args.command == "index":
        if args.checkpoint is None:
            parser.error("index needs --checkpoint")
        experts = np.unique(np.load(args.file)["experts"])
        lines = index_lines(args.checkpoint, [divmod(int(e), EXPERTS) for e in experts if e >= 0])
        args.out.write_text("\n".join(lines) + "\n")
        print(f"{len(lines)} experts")
    else:
        replay(args.file, args.reference, args.repeat, args.gap_us, args.busy)


if __name__ == "__main__":
    main()
