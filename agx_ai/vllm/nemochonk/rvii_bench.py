"""Test and benchmark the Radeon VII's expert worker (vllm-rtx3090-nemochonk/rvii_experts) while vLLM does not use it.

Plays the CPU server's side of experts/rvii.h: sends jobs of random experts and tokens, compares y with a float64
reference from the checkpoint, and measures the time from the request to the answer. With random inputs, half of the
neurons are nonzero, against 14-25 % in the served model: use rvii_replay.py to compare kernels. Needs NumPy:

    docker exec nemochonk-rvii-experts python /opt/nemochonk-rvii/rvii_bench.py --checkpoint SNAPSHOT
"""

import argparse
import ctypes
import mmap
import os
from pathlib import Path
import struct
import time

import numpy as np

BLOCKS: int = 29
EXPERTS: int = 512
LATENT: int = 768
MAX_TOKENS: int = 16
JOB_TOKENS: int = 4
MAX_JOBS: int = MAX_TOKENS * 10
E2M1: np.ndarray = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


class Job(ctypes.Structure):
    """A job of the protocol."""

    _fields_ = (("slot", ctypes.c_int32), ("n", ctypes.c_int32), ("token", ctypes.c_int32 * JOB_TOKENS),
                ("weight", ctypes.c_float * JOB_TOKENS))


class Segment(ctypes.Structure):
    """The segment of the protocol (experts/rvii.h)."""

    _fields_ = (("magic", ctypes.c_uint64), ("version", ctypes.c_int32), ("ready", ctypes.c_int32),
                ("heartbeat", ctypes.c_uint64), ("worker_pid", ctypes.c_int32), ("slots", ctypes.c_int32),
                ("slot_of", ctypes.c_int32 * EXPERTS * BLOCKS), ("_a", ctypes.c_byte * 0),
                ("req_number", ctypes.c_uint64), ("tokens", ctypes.c_int32), ("jobs", ctypes.c_int32),
                ("job", Job * MAX_JOBS), ("x", ctypes.c_float * LATENT * MAX_TOKENS),
                ("resp_number", ctypes.c_uint64), ("done_ns", ctypes.c_uint64),
                ("y", ctypes.c_float * LATENT * MAX_TOKENS))


def offsets() -> dict[str, int]:
    """The offsets of the fields with the C++ alignments (alignas(64) of req_number, x, resp_number and y)."""
    out, at = {}, 0
    for field in Segment._fields_:
        name, ctype = field[0], field[1]
        size = ctypes.sizeof(ctype)
        if name in ("req_number", "x", "resp_number", "y"):
            at = (at + 63) // 64 * 64
        align = min(8, ctypes.alignment(ctype)) if size else 1
        at = (at + align - 1) // align * align
        out[name] = at
        at += size
    out["_size"] = (at + 63) // 64 * 64
    return out


def dequantize(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    """MXFP4 [rows, k/2] with E8M0 scales [rows, k/32] to float64 [rows, k]."""
    v = np.stack((E2M1[w & 15], E2M1[w >> 4]), axis=-1).reshape(w.shape[0], -1)
    return v * np.repeat(np.exp2(s.astype(np.float64) - 127), 32, axis=1)


def main() -> None:
    """Run the test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=Path("/tmp/index.txt"))
    parser.add_argument("--repeat", type=int, default=200)
    args = parser.parse_args()
    off = offsets()
    fd = os.open("/dev/shm/nemochonk-rvii", os.O_RDWR)
    shm = mmap.mmap(fd, off["_size"])
    seg = np.frombuffer(shm, dtype=np.uint8)
    if struct.unpack_from("<i", shm, 12)[0] != 1:
        raise SystemExit("The worker is not ready")
    lines = [line.split() for line in args.index.read_text().splitlines()]
    rng = np.random.default_rng(0)

    def run(tokens: int, jobs: list[tuple[int, list[int], list[float]]], x: np.ndarray) -> tuple[np.ndarray, float]:
        struct.pack_into("<ii", shm, off["tokens"], tokens, len(jobs))
        for i, (slot, toks, ws) in enumerate(jobs):
            at = off["job"] + i * ctypes.sizeof(Job)
            struct.pack_into("<ii4i4f", shm, at, slot, len(toks), *(toks + [0] * (4 - len(toks))),
                             *(ws + [0.0] * (4 - len(ws))))
        x32 = x.astype(np.float32)
        seg[off["x"]:off["x"] + x32.nbytes] = x32.view(np.uint8).ravel()
        number = struct.unpack_from("<Q", shm, off["req_number"])[0] + 1
        start = time.perf_counter()
        struct.pack_into("<Q", shm, off["req_number"], number)
        while struct.unpack_from("<Q", shm, off["resp_number"])[0] != number:
            pass
        elapsed = time.perf_counter() - start
        y = np.frombuffer(shm, dtype=np.float32, count=tokens * LATENT, offset=off["y"]).reshape(tokens, LATENT)
        return y.copy(), elapsed

    # Exactness of a few experts
    files: dict[str, np.ndarray] = {}
    worst = 0.0
    for slot in rng.choice(len(lines), 4, replace=False):
        _, _, path, *o = lines[slot]
        data = files.setdefault(path, np.memmap(path, dtype=np.uint8, mode="r"))
        o = [int(v) for v in o]
        sizes = (4096 * 384, 4096 * 24, 768 * 2048, 768 * 128)
        w1, s1, w2, s2 = (data[a:a + n] for a, n in zip(o, sizes, strict=True))
        w1 = dequantize(w1.reshape(4096, 384), s1.reshape(4096, 24))
        w2 = dequantize(w2.reshape(768, 2048), s2.reshape(768, 128))
        x = rng.standard_normal((3, LATENT)) * 2
        y, _ = run(3, [(int(slot), [0, 1, 2], [0.5, 1.0, 2.0])], x)
        h = np.maximum(16 * np.tanh(x @ w1.T / 16), 0) ** 2
        ref = (h @ w2.T) * np.array([[0.5], [1.0], [2.0]])
        worst = max(worst, float(np.abs(y - ref).max() / np.abs(ref).max()))
    print(f"max |y - ref| / max |ref| = {worst:.1e}")
    for tokens, per_token in ((1, 1), (1, 10), (4, 10), (4, 3), (16, 3)):
        times = []
        flat: list[tuple[int, list[int], list[float]]] = []
        for _ in range(args.repeat):
            jobs: dict[int, list] = {}
            for t in range(tokens):
                for slot in rng.choice(len(lines), per_token, replace=False):
                    jobs.setdefault(int(slot), []).append(t)
            flat.clear()
            for slot, toks in jobs.items():
                for at in range(0, len(toks), JOB_TOKENS):
                    part = toks[at:at + JOB_TOKENS]
                    flat.append((slot, part, [1.0] * len(part)))
            _, elapsed = run(tokens, flat, rng.standard_normal((tokens, LATENT)))
            times.append(elapsed)
        print(f"{tokens} tokens x {per_token} experts ({len(flat)} jobs): median {np.median(times) * 1e6:.0f} us, "
              f"p90 {np.percentile(times, 90) * 1e6:.0f} us")


if __name__ == "__main__":
    main()
