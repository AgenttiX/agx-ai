#!/usr/bin/env python3
"""Packs the routed experts of some layers of Qwen4-35B-A3B for the Radeon VII expert worker.

The experts of the checkpoint (processreap/Qwen4-35B-A3B-W4A16, compressed-tensors int4) in the layout of
qwen4_rvii_worker.hip, in a cache directory OUT/layers-{the layers}/:
  experts.bin  the experts in the layout of qwen4_rvii_worker.hip (EXPERT_BYTES each, in slot order)
  slots.bin    int32 (layer, expert) per slot
  meta.json    written last: the cache is complete when it exists
Only numpy and the standard library are needed: the safetensors shards are read through mmap (the page cache).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import mmap
import os
from pathlib import Path
import sys
import time

import numpy as np

N_LAYERS: int = 40
N_EXPERTS: int = 256
HIDDEN: int = 2048
INTER: int = 512
NGU: int = HIDDEN // 128
CBI: int = INTER // 64
CBH: int = HIDDEN // 64
NGD: int = INTER // 128
# The sections of an expert (see qwen4_rvii_worker.hip): gate/up weights and scales, down weights and scales
GU_W: int = CBI * NGU * 8 * 64 * 16
GU_S: int = CBI * NGU * 64 * 4
DN_W: int = CBH * NGD * 4 * 64 * 16
DN_S: int = CBH * NGD * 64 * 2
EXPERT_BYTES: int = GU_W + GU_S + DN_W + DN_S
REPO: str = "processreap/Qwen4-35B-A3B-W4A16"
PREFIX: str = "model.language_model.layers.{}.mlp.experts.{}.{}_proj.{}"
DTYPES: dict[str, type] = {"I32": np.int32, "BF16": np.uint16}

_shards: dict[str, tuple[mmap.mmap, dict, int]] = {}


def tensor(model_dir: Path, weight_map: dict[str, str], name: str) -> np.ndarray:
    """A tensor of the checkpoint as a numpy view of the shard's mmap (BF16 as uint16)."""
    fn = weight_map[name]
    if fn not in _shards:
        with (model_dir / fn).open("rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n = int.from_bytes(mm[:8], "little")
        _shards[fn] = (mm, json.loads(mm[8 : 8 + n]), 8 + n)
    mm, header, base = _shards[fn]
    t = header[name]
    b, e = t["data_offsets"]
    dtype = np.dtype(DTYPES[t["dtype"]])
    return np.frombuffer(mm, dtype, (e - b) // dtype.itemsize, base + b).reshape(t["shape"])


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    """BF16 (as uint16) to FP32."""
    return (a.astype(np.uint32) << 16).view(np.float32)


def gptq(model_dir: Path, weight_map: dict[str, str], layer: int, e: int, m: str) -> tuple[np.ndarray, np.ndarray]:
    """A projection in the GPTQ layout of the Flash-Next worker.

    qweight int32 [K/8, N] (nibble j of [r][n] is row k = 8 r + j), scales fp16 [K/128, N]. compressed-tensors stores
    the transposes (weight_packed [N, K/8] with the same nibbles, u = q + 8, and weight_scale [N, K/128] in BF16).
    """
    qw = tensor(model_dir, weight_map, PREFIX.format(layer, e, m, "weight_packed")).T
    sc = bf16_to_f32(tensor(model_dir, weight_map, PREFIX.format(layer, e, m, "weight_scale")).T)
    if not np.all(np.isfinite(sc)) or np.abs(sc).max() > 65504 or np.abs(sc[sc != 0]).min() < 6.2e-5:
        raise ValueError(f"layer {layer} expert {e} {m}_proj: scales outside the normal range of FP16")
    return qw, sc.astype(np.float16)


def pack_expert(model_dir: Path, weight_map: dict[str, str], layer: int, e: int) -> bytes:
    """One expert in the layout of qwen4_rvii_worker.hip (see its header comment)."""
    t = {m: gptq(model_dir, weight_map, layer, e, m) for m in ("gate", "up", "down")}
    if t["gate"][0].shape != (HIDDEN // 8, INTER) or t["down"][0].shape != (INTER // 8, HIDDEN):
        raise ValueError(f"layer {layer} expert {e}: unexpected shapes")
    # gate/up: [r = 16 g + 2 s + h][c = 64 cb + lane][m] -> [cb][g][s][lane][h][m]
    q = np.stack([t["gate"][0], t["up"][0]], -1).reshape(NGU, 8, 2, CBI, 64, 2)
    gu_w = q.transpose(3, 0, 1, 4, 2, 5)
    gu_s = np.stack([t["gate"][1], t["up"][1]], -1).reshape(NGU, CBI, 64, 2).transpose(1, 0, 2, 3)
    # down: [r = 16 g + 4 s + h][c = 64 cb + lane] -> [cb][g][s][lane][h]
    dn_w = t["down"][0].reshape(NGD, 4, 4, CBH, 64).transpose(3, 0, 1, 4, 2)
    dn_s = t["down"][1].reshape(NGD, CBH, 64).transpose(1, 0, 2)
    out = b"".join(np.ascontiguousarray(a).tobytes() for a in (gu_w, gu_s, dn_w, dn_s))
    if len(out) != EXPERT_BYTES:
        raise ValueError(f"layer {layer} expert {e}: {len(out)} bytes")
    return out


def pack_layer(args: tuple[Path, dict[str, str], Path, int, int]) -> int:
    """Packs a layer's experts into their slots of experts.bin."""
    model_dir, weight_map, path, layer, slot0 = args
    fd = os.open(path, os.O_WRONLY)
    try:
        for e in range(N_EXPERTS):
            os.pwrite(fd, pack_expert(model_dir, weight_map, layer, e), (slot0 + e) * EXPERT_BYTES)
    finally:
        os.close(fd)
    return layer


def find_model_dir() -> Path:
    """The checkpoint's snapshot in the HF cache."""
    roots = [os.environ.get("HF_HUB_CACHE", ""), "/root/.cache/huggingface/hub", "~/.cache/huggingface/hub"]
    for r in roots:
        hits = sorted(Path(r).expanduser().glob(f"models--{REPO.replace('/', '--')}/snapshots/*/"))
        if r and hits:
            return hits[-1]
    sys.exit(f"prepare: the checkpoint {REPO} is not in the HF cache")


def parse_layers(spec: str) -> list[int]:
    """The layers of a specification, e.g. '0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]."""
    out: set[int] = set()
    for part in spec.split(","):
        if part.strip():
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    if not out or min(out) < 0 or max(out) >= N_LAYERS:
        raise ValueError(f"invalid layers: {spec!r}")
    return sorted(out)


def cache_dir(out: Path, layers: list[int]) -> Path:
    """The cache directory of a set of layers."""
    spans: list[str] = []
    for x in layers:
        if spans and spans[-1].split("-")[-1] == str(x - 1):
            spans[-1] = f"{spans[-1].split('-')[0]}-{x}"
        else:
            spans.append(str(x))
    return out / f"layers-{'_'.join(spans)}"


def main() -> None:
    """Packs the experts (if the cache does not exist yet) and prints the cache directory."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, default=os.environ.get("Q4R_MODEL_DIR") or None)
    p.add_argument("--layers", required=True, help="the layers whose experts the worker keeps, e.g. 0-39 or 0-3")
    p.add_argument("--out", type=Path, default=os.environ.get("Q4R_CACHE", "/root/.cache/vllm-models/qwen4-rvii"))
    p.add_argument("--jobs", type=int, default=8, help="processes")
    a = p.parse_args()
    layers = parse_layers(a.layers)
    out = cache_dir(a.out, layers)
    if (out / "meta.json").exists():
        print(out)
        return
    model_dir: Path = a.model_dir or find_model_dir()
    with (model_dir / "model.safetensors.index.json").open() as f:
        weight_map = json.load(f)["weight_map"]
    slots = [(layer, e) for layer in layers for e in range(N_EXPERTS)]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "experts.bin"
    with path.open("wb") as f:
        f.truncate(len(slots) * EXPERT_BYTES)
    t0 = time.time()
    tasks = [(model_dir, weight_map, path, layer, i * N_EXPERTS) for i, layer in enumerate(layers)]
    with ProcessPoolExecutor(a.jobs) as ex:
        for n, layer in enumerate(ex.map(pack_layer, tasks), 1):
            print(f"prepare: layer {layer} ({n}/{len(layers)}), {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    np.array(slots, np.int32).tofile(out / "slots.bin")
    meta = {"layers": layers, "n_experts": len(slots), "expert_bytes": EXPERT_BYTES, "model_dir": str(model_dir)}
    (out / "meta.json.tmp").write_text(json.dumps(meta))
    (out / "meta.json.tmp").rename(out / "meta.json")
    gib = len(slots) * EXPERT_BYTES / 2**30
    print(f"prepare: {len(slots)} experts ({gib:.2f} GiB) in {time.time() - t0:.0f} s", file=sys.stderr)
    print(out)


if __name__ == "__main__":
    main()
