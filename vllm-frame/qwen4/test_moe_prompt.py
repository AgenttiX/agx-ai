"""Check the prompts' expert products of moe_experts_cached with each token quantized once per layer.

The default packing against each expert's rows quantized again (FRAME_QWEN4_PACK_ONCE=0), which must give the same
bytes and so the same output.

Run it in the image (README.md), in a directory on a disk (the experts are read with O_DIRECT, which tmpfs lacks):
FRAME_QWEN4_EXPERT_CACHE_MB=100 python3 test_moe_prompt.py /path/to/_C_frame_qwen4.abi3.so
The setting is read once per process, so each variant runs in a process of its own.
With a second library (test_moe_prompt.py NEW.so OLD.so), the two libraries' default outputs are compared instead,
for a change that rounds differently (the vectorized SiLU of 2026-12-14): their relative RMS difference.
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

H, INTER, E, K = 2048, 512, 16, 8


def block_stride(k: int) -> int:
    """Bytes of 8 packed int4 columns of k inputs (qwen4_ops.cpp's block_stride)."""
    return 8 * 18 * (k // 32) + 64


def write_experts(path: Path) -> tuple[int, int]:
    """E random experts with finite scales (BF16 0.01, zero row sums and biases); returns gate/up and expert bytes."""
    gu, dn = (2 * INTER // 8) * block_stride(H), (H // 8) * block_stride(INTER)
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, size=E * (gu + dn), dtype=np.uint8)
    scales = np.frombuffer(np.full(8, 0x3C24, np.uint16).tobytes(), np.uint8)

    def fix(base: int, k: int, blocks: int) -> None:
        groups = k // 32
        for b in range(blocks):
            blk = base + b * block_stride(k)
            for g in range(groups):
                data[blk + g * 144 + 128 : blk + g * 144 + 144] = scales
            data[blk + groups * 144 : blk + groups * 144 + 64] = 0

    for e in range(E):
        fix(e * (gu + dn), H, 2 * INTER // 8)
        fix(e * (gu + dn) + gu, INTER, H // 8)
    data.tofile(path)
    return gu, gu + dn


def run(lib: str, path: Path, out: Path) -> None:
    """The outputs for 13, 678 and 1152 tokens (not multiples of 4 or 8), saved to `out`."""
    torch.ops.load_library(lib)
    gu, eb = (2 * INTER // 8) * block_stride(H), (2 * INTER // 8) * block_stride(H) + (H // 8) * block_stride(INTER)
    if not path.exists():
        assert write_experts(path) == (gu, eb)
    torch.ops.frame_qwen4.expert_cache_add_layer(0, str(path), eb, E)
    g = torch.Generator().manual_seed(1)
    outs = []
    for t in (13, 678, 1152):
        x = torch.randn(t, H, generator=g)
        ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(t)])
        w = torch.rand(t, K, generator=g)
        w /= w.sum(1, keepdim=True)
        t0 = time.perf_counter()
        y = torch.ops.frame_qwen4.moe_experts_cached(x, ids, w, 0, gu, INTER, torch.empty(0, dtype=torch.long))
        print(f"{t} tokens: {(time.perf_counter() - t0) * 1e3:.1f} ms", flush=True)
        assert torch.isfinite(y).all()
        outs.append(y)
    torch.save(outs, out)


def main() -> None:
    """Both variants in subprocesses, then the comparison."""
    if len(sys.argv) == 4:
        run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
        return
    two_libs = len(sys.argv) == 3
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
        path = Path(d) / "experts.bin"
        res = {}
        for v in ("1", "0"):
            out = Path(d) / f"out{v}.pt"
            lib = sys.argv[1 if v == "1" or not two_libs else 2]
            env = {**os.environ, "FRAME_QWEN4_PACK_ONCE": "1" if two_libs else v}
            subprocess.run([sys.executable, __file__, lib, str(path), str(out)], check=True, env=env)
            res[v] = torch.load(out)
        for a, b, t in zip(res["1"], res["0"], (13, 678, 1152), strict=True):
            if two_libs:
                rel = ((a - b).norm() / b.norm()).item()
                print(f"{t} tokens: relative RMS difference {rel:.2e}, {(a != b).float().mean().item():.1%} differ")
                assert rel < 1e-3
            else:
                assert torch.equal(a, b), f"{t} tokens: differ by up to {(a - b).abs().max().item()}"
    print("OK" if two_libs else "OK: the same outputs")


if __name__ == "__main__":
    main()
