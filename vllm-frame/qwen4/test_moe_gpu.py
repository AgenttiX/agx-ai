r"""Check the GPU share of the prompts' experts (FRAME_QWEN4_GPU_EXPERTS, frame_vk's moe_submit) against the CPU.

The same random experts as test_moe_prompt.py, computed by moe_experts_cached on the CPU alone, with all experts on the
GPU (a ratio of 1e6) and shared (3). The GPU quantizes the activations in its own way (per row, uint8 with a zero
point, as frame_vk's linear layers), so the outputs differ by rounding: their relative RMS difference is printed and
must stay below 2 %. With 2304 tokens (a prompt chunk), all experts are ready at once: a GPU batch of all of them
would exceed the 128 MiB of a buffer (frame_vk's "moe_submit: too many rows", fixed on 2026-12-15).

Run it in the image with the GPU and /dev/udmabuf, in a directory on a disk (O_DIRECT):
podman run --rm --device /dev/dri --device /dev/udmabuf --group-add keep-groups -v .:/w -w /w \
    -e FRAME_QWEN4_EXPERT_CACHE_MB=100 --entrypoint /opt/venv/bin/python3 ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    test_moe_gpu.py /path/to/_C_frame_qwen4.abi3.so /path/to/_C_frame_vk.abi3.so
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np  # pyrefly: ignore[missing-import]
import torch  # pyrefly: ignore[missing-import]

sys.path.insert(0, str(Path(__file__).parent))
from test_moe_prompt import INTER, E, H, K, block_stride, write_experts

# Tokens per call
TOKENS = (13, 678, 1152, 2304)


def fix_row_sums(path: Path, eb: int, gu: int) -> None:
    """Write the row sums of the packed blocks, which test_moe_prompt.py leaves at 0.

    A row sum is the sum over the groups of scale * sum of the int4 values; the GPU's activations have a zero point
    that it corrects.
    """
    data = np.fromfile(path, np.uint8)
    for e in range(E):
        for base, k, blocks in ((e * eb, H, 2 * INTER // 8), (e * eb + gu, INTER, H // 8)):
            groups, bs = k // 32, block_stride(k)
            blk = data[base : base + blocks * bs].reshape(blocks, bs)
            g = blk[:, : groups * 144].reshape(blocks, groups, 144)
            q = g[:, :, :128].reshape(blocks, groups, 2, 8, 8)  # segment, row, byte
            lo = (q & 15).astype(np.int8)
            hi = (q >> 4).astype(np.int8)
            vals = np.where(lo > 7, lo - 16, lo).astype(np.float32).sum((2, 4)) + \
                np.where(hi > 7, hi - 16, hi).astype(np.float32).sum((2, 4))  # [blocks, groups, row]
            # [blocks, groups, 8]
            sc = (g[:, :, 128:144].copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            rs = (vals * sc).sum(1).astype(np.float32)  # [blocks, 8]
            blk[:, groups * 144 : groups * 144 + 32] = rs.view(np.uint8).reshape(blocks, 32)
            data[base : base + blocks * bs] = blk.reshape(-1)
    data.tofile(path)


def dequantize(data: np.ndarray, base: int, k: int, n: int) -> torch.Tensor:
    """The float32 weight [n, k] of a packed matrix at data[base:] (the layout of gemm_q4.comp's comment)."""
    groups, bs = k // 32, block_stride(k)
    blk = data[base : base + n // 8 * bs].reshape(n // 8, bs)
    g = blk[:, : groups * 144].reshape(n // 8, groups, 144)
    q = g[:, :, :128].reshape(n // 8, groups, 2, 8, 8)  # block, group, segment, row, byte
    lo = (q & 15).astype(np.int8)
    hi = (q >> 4).astype(np.int8)
    lo = np.where(lo > 7, lo - 16, lo).astype(np.float32)
    hi = np.where(hi > 7, hi - 16, hi).astype(np.float32)
    sc = (g[:, :, 128:144].copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)  # [block, group, row]
    # k within the group: segment * 8 + byte (low nibbles), + 16 (high)
    vals = np.concatenate([lo.transpose(0, 3, 1, 2, 4).reshape(n // 8, 8, groups, 16),
                           hi.transpose(0, 3, 1, 2, 4).reshape(n // 8, 8, groups, 16)], axis=3)
    w = vals * sc.transpose(0, 2, 1)[:, :, :, None]
    return torch.from_numpy(w.reshape(n, k).copy())


def exact(path: Path, eb: int, gu: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The experts in float32 with the dequantized weights and unquantized activations."""
    data = np.fromfile(path, np.uint8)
    out = torch.zeros_like(x)
    for e in range(E):
        rows, slot = torch.where(ids == e)
        if len(rows) == 0:
            continue
        wgu = dequantize(data, e * eb, H, 2 * INTER)
        wd = dequantize(data, e * eb + gu, INTER, H)
        h = x[rows].double() @ wgu.double().T
        a = torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]
        out.index_add_(0, rows, ((a @ wd.double().T) * w[rows, slot, None].double()).float())
    return out


def run(lib: str, vk: str, path: Path, out: Path) -> None:
    """The outputs for TOKENS, saved to `out`."""
    torch.ops.load_library(lib)
    gu = (2 * INTER // 8) * block_stride(H)
    eb = gu + (H // 8) * block_stride(INTER)
    if float(os.environ.get("FRAME_QWEN4_GPU_EXPERTS", "0")) > 0:
        torch.ops.load_library(vk)
        slots = max(int(os.environ["FRAME_QWEN4_EXPERT_CACHE_MB"]) * 1000000 // eb, 768)
        mem = torch.ops.frame_vk.host_buffer(slots * eb, eb)
        torch.ops.frame_qwen4.expert_cache_use_memory(mem)
    torch.ops.frame_qwen4.expert_cache_add_layer(0, str(path), eb, E)
    g = torch.Generator().manual_seed(1)
    outs = []
    for t in TOKENS:
        x = torch.randn(t, H, generator=g)
        ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(t)])
        w = torch.rand(t, K, generator=g)
        w /= w.sum(1, keepdim=True)
        for rep in range(3):
            t0 = time.perf_counter()
            y = torch.ops.frame_qwen4.moe_experts_cached(x, ids, w, 0, gu, INTER, torch.empty(0, dtype=torch.long))
            if rep == 2:
                print(f"{t} tokens: {(time.perf_counter() - t0) * 1e3:.1f} ms", flush=True)
        assert torch.isfinite(y).all()
        outs.append(y)
        if os.environ.get("FRAME_QWEN4_GPU_EXPERTS") == "0":
            outs.append(exact(path, eb, gu, x, ids, w))
    torch.save(outs, out)


def main() -> None:
    """The CPU, the GPU and both, each in a subprocess, then the comparison."""
    if len(sys.argv) == 5:
        run(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
        return
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
        path = Path(d) / "experts.bin"
        gu, eb = write_experts(path)
        fix_row_sums(path, eb, gu)
        res = {}
        for v in ("0", "1e6", "3"):
            print(f"FRAME_QWEN4_GPU_EXPERTS={v}", flush=True)
            out = Path(d) / f"out{v}.pt"
            env = {**os.environ, "FRAME_QWEN4_GPU_EXPERTS": v}
            cmd = [sys.executable, __file__, sys.argv[1], sys.argv[2], str(path), str(out)]
            subprocess.run(cmd, check=True, env=env)
            res[v] = torch.load(out)
        cpu, ref = res["0"][0::2], res["0"][1::2]
        res["0"] = cpu
        for t, a, r in zip(TOKENS, cpu, ref, strict=True):
            print(f"CPU, {t} tokens: relative RMS error against float32 {((a - r).norm() / r.norm()).item():.2e}")
        for v in ("1e6", "3"):
            for a, b, r, t in zip(res[v], cpu, ref, TOKENS, strict=True):
                rel = ((a - b).norm() / b.norm()).item()
                err = ((a - r).norm() / r.norm()).item()
                print(f"GPU {v}, {t} tokens: relative RMS difference to the CPU {rel:.2e}, "
                      f"error against float32 {err:.2e}")
        assert all(((a - b).norm() / b.norm()).item() < 0.02 for v in ("1e6", "3")
                   for a, b in zip(res[v], res["0"], strict=True))
    print("OK")


if __name__ == "__main__":
    main()
