#!/usr/bin/env python3
"""Test and benchmark client of the Radeon VII expert worker of Qwen4-35B-A3B (qwen4_rvii_worker.hip).

Plays the RTX 3090's side of the protocol (qwen4_rvii_protocol.h) with random routing and activations, checks y
against an FP64 reference from the checkpoint, and measures the latency from writing the request's seq to seeing the
response's seq. Only numpy and the standard library are needed. Do not run it while vLLM uses the worker: their seqs
would collide.
"""

import argparse
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4r_prepare as prepare  # the checkpoint reader

L: int = 40
E: int = 256
H: int = 2048
INTER: int = 512
TOPK: int = 8
MAXT: int = 8
# Offsets of qwen4_rvii_protocol.h
MAP: int = 4096
REQ: int = 65536
REQ_IDS: int = REQ + 64
REQ_W: int = REQ_IDS + 4 * MAXT * TOPK
REQ_X: int = REQ + 4096
RESP: int = REQ_X + 4 * MAXT * H
RESP_Y: int = RESP + 64
PF: int = RESP_Y + 4 * MAXT * H + 4096


def pf_offsets(pf_maxt: int) -> dict[str, int]:
    """The prefill offsets for the worker's Q4R_PF_MAXT."""
    ids = PF + 4096
    w = ids + 4 * pf_maxt * TOPK
    x = w + 4 * pf_maxt * TOPK
    resp = x + 2 * pf_maxt * H
    return {"ids": ids, "w": w, "x": x, "resp": resp, "y": resp + 4096, "end": resp + 4096 + 2 * pf_maxt * H}


class Expert:
    """An expert's dequantized weights (FP64), for the reference."""

    def __init__(self, model_dir: Path, wm: dict[str, str], layer: int, e: int) -> None:
        def deq(m: str) -> np.ndarray:
            qw, sc = prepare.gptq(model_dir, wm, layer, e, m)  # [K/8, N], [K/128, N]
            u = (qw[:, None, :] >> (4 * np.arange(8, dtype=np.int32))[None, :, None]) & 15
            u = u.reshape(-1, qw.shape[1]).astype(np.float64) - 8  # [K, N]
            return u * np.repeat(sc.astype(np.float64), 128, axis=0)

        self.gate: np.ndarray = deq("gate")
        self.up: np.ndarray = deq("up")
        self.down: np.ndarray = deq("down")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """The expert's output for x (FP64)."""
        g, u = x @ self.gate, x @ self.up
        return (g / (1 + np.exp(-g)) * u) @ self.down


class Client:
    """The RTX 3090's side of the protocol."""

    def __init__(self) -> None:
        fd = os.open("/dev/shm/qwen4-rvii", os.O_RDWR)
        self.mm: mmap.mmap = mmap.mmap(fd, 0)
        os.close(fd)
        magic, version, ready = struct.unpack_from("<QII", self.mm, 0)
        if magic != 0x4949565234345751 or version != 2 or not ready:
            sys.exit(f"bench: the worker is not ready (magic {magic:#x}, version {version}, ready {ready})")
        self.pf_maxt: int = struct.unpack_from("<I", self.mm, 40)[0]
        self.pf: dict[str, int] = pf_offsets(self.pf_maxt)
        self.map: np.ndarray = np.frombuffer(self.mm, np.int16, L * E, MAP).reshape(L, E)
        self.seq: int = max(struct.unpack_from("<q", self.mm, REQ)[0], struct.unpack_from("<q", self.mm, PF)[0])

    def request(
        self, layer: int, ids: np.ndarray, w: np.ndarray, x: np.ndarray, prefill: bool
    ) -> tuple[np.ndarray, float]:
        """Sends a request and waits for y; returns y and the latency in seconds."""
        T = x.shape[0]
        self.seq += 1
        if prefill:
            base, o = PF, self.pf
            self.mm[o["ids"] : o["ids"] + 4 * T * TOPK] = ids.astype(np.int32).tobytes()
            self.mm[o["w"] : o["w"] + 4 * T * TOPK] = w.astype(np.float32).tobytes()
            xb = (x.astype(np.float32).view(np.uint32) + 0x8000 >> 16).astype(np.uint16)  # to BF16
            self.mm[o["x"] : o["x"] + xb.nbytes] = xb.tobytes()
            resp, yoff = o["resp"], o["y"]
        else:
            base, resp, yoff = REQ, RESP, RESP_Y
            self.mm[REQ_IDS : REQ_IDS + 4 * T * TOPK] = ids.astype(np.int32).tobytes()
            self.mm[REQ_W : REQ_W + 4 * T * TOPK] = w.astype(np.float32).tobytes()
            self.mm[REQ_X : REQ_X + 4 * T * H] = x.astype(np.float32).tobytes()
        struct.pack_into("<ii", self.mm, base + 8, T, layer)
        t0 = time.perf_counter()
        struct.pack_into("<q", self.mm, base, self.seq)
        while struct.unpack_from("<q", self.mm, resp)[0] != self.seq:
            if time.perf_counter() - t0 > 10:
                sys.exit("bench: no response in 10 s")
        dt = time.perf_counter() - t0
        if prefill:
            yb = np.frombuffer(self.mm, np.uint16, T * H, yoff).astype(np.uint32) << 16
            return yb.view(np.float32).reshape(T, H).copy(), dt
        return np.frombuffer(self.mm, np.float32, T * H, yoff).reshape(T, H).copy(), dt


def main() -> None:
    """Checks and times decode and prefill requests."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, default=os.environ.get("Q4R_MODEL_DIR") or None)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 3, 4, 8], help="decode request sizes")
    p.add_argument("--requests", type=int, default=500, help="decode requests per size (timing)")
    p.add_argument("--prefill", type=int, nargs="*", default=[1152], help="prefill request sizes")
    p.add_argument(
        "--gap-us", type=float, default=0, help="idle time between decode requests (vLLM: ~300 us per layer)"
    )
    p.add_argument("--check-experts", type=int, default=24, help="experts of the reference (random routing among them)")
    a = p.parse_args()
    c = Client()
    layers = [layer for layer in range(L) if (c.map[layer] >= 0).all()]
    print(f"bench: the worker holds the experts of layers {layers}, prefill up to {c.pf_maxt} tokens")
    model_dir = a.model_dir or prepare.find_model_dir()
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    rng = np.random.default_rng(0)
    layer = layers[-1]
    pool = rng.choice(E, a.check_experts, replace=False)
    ref = {int(e): Expert(model_dir, wm, layer, int(e)) for e in pool}

    def routing(T: int, experts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.stack([rng.choice(experts, TOPK, replace=False) for _ in range(T)])
        w = rng.random((T, TOPK)).astype(np.float32)
        return ids, w / w.sum(1, keepdims=True)

    def check(T: int, prefill: bool) -> tuple[float, float]:
        ids, w = routing(T, pool)
        x = rng.standard_normal((T, H)).astype(np.float32)
        if prefill:  # the BF16 x that the worker gets
            x = ((x.view(np.uint32) + 0x8000 >> 16) << 16).view(np.float32)
        y, _ = c.request(layer, ids, w, x, prefill)
        yr = np.zeros((T, H))
        for t in range(T):
            for k in range(TOPK):
                yr[t] += w[t, k] * ref[int(ids[t, k])](x[t].astype(np.float64))
        return float(np.abs(y - yr).max() / np.abs(yr).max()), float(np.sqrt(((y - yr) ** 2).mean() / (yr**2).mean()))

    for T in a.tokens:
        err = max(check(T, False)[0] for _ in range(3))
        lat = []
        for _ in range(a.requests):
            ids, w = routing(T, np.arange(E))
            x = rng.standard_normal((T, H))
            t_end = time.perf_counter() + a.gap_us * 1e-6
            while time.perf_counter() < t_end:
                pass
            lat.append(c.request(rng.choice(layers), ids, w, x, False)[1])
        lat_us = np.array(lat) * 1e6
        print(f"decode T {T}: error {err:.1e}, latency p50 {np.percentile(lat_us, 50):.0f} us, "
              f"p90 {np.percentile(lat_us, 90):.0f}, p99 {np.percentile(lat_us, 99):.0f}")
    for T in a.prefill:
        err, rms = check(min(T, 64), True)
        lat = []
        for _ in range(5):
            ids, w = routing(T, np.arange(E))
            lat.append(c.request(rng.choice(layers), ids, w, rng.standard_normal((T, H)), True)[1])
        print(f"prefill T {T}: error {err:.1e}, RMS {rms:.1e} (64 tokens), latency {np.median(lat) * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
