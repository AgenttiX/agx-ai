r"""The int8 kernels of agx_gfx906/gemv.hip (w8_linear) against an FP64 reference, exllama's 8-bit kernel and PyTorch.

Exactness for 1-64 tokens (also with large activation channels, which overflowed exllama's FP16 sums), and the time
per call in HIP graphs over 40 distinct matrices. Run in the image (the Qwen4 services may stay up, ~0.5 GB):

    docker run --rm --device /dev/dri --device /dev/kfd --group-add video -v $PWD/vllm-radeon-vii:/w \\
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-gfx906:latest /w/test_gemv8.py
"""

from collections.abc import Callable
import sys

import torch
from vllm.agx_gfx906 import gemv  # pyrefly: ignore[missing-import]
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # pyrefly: ignore[missing-import]
    pack_quantized_values_into_int32,
)
from vllm.scalar_type import scalar_types  # pyrefly: ignore[missing-import]

from vllm import _custom_ops as ops  # pyrefly: ignore[missing-module-attribute]

DEV = "cuda"
WT = scalar_types.uint8b128
LAYERS = 40
REPLAYS = 20


def make(k: int, n: int, group: int, big_scales: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random packed int8 weights [K / 4, N], their scales [K / group, N] and the FP64 matrix [K, N]."""
    q = torch.randint(0, 256, (k, n), dtype=torch.int32, device=DEV)
    scale, offset = (0.1, 0.05) if big_scales else (0.01, 0.001)
    s = (torch.rand(k // group, n, device=DEV) * scale + offset).half()
    w = (q - 128).double() * s.double().repeat_interleave(group, 0)
    return pack_quantized_values_into_int32(q, WT, packed_dim=0).contiguous(), s, w


def torch_path(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The dequantization before 2026-12-14: a K x N uint8 matrix, converted and scaled in PyTorch."""
    k, n = w.shape[0] * 4, w.shape[1]
    group = k // s.shape[0]
    wk = w.view(torch.uint8).view(k // 4, n, 4).permute(0, 2, 1).reshape(k, n).contiguous()
    return wk.view(k // group, group, n).to(torch.float16).sub_(128).mul_(s.unsqueeze(1)).view(k, n)


def rel_err(y: torch.Tensor, ref: torch.Tensor) -> float:
    """The largest error relative to the largest output."""
    return ((y.double() - ref).abs().max() / ref.abs().max()).item()


def exactness() -> int:
    """Print the errors and return the number of failures."""
    fails = 0
    print("== exactness (relative max error vs FP64)")
    for k, n, group in ((2560, 1024, 32), (2560, 9728, 32), (2048, 4096, 128), (4096, 2048, 128), (2048, 512, 2048)):
        w, s, wref = make(k, n, group)
        same = torch.equal(gemv.dequant8(w, s), torch_path(w, s))
        print(f"K={k} N={n} G={group}: dequant8 == PyTorch path: {same}")
        fails += not same
        for m in (1, 2, 3, 4, 5, 6, 64):
            for big in (False, True):
                x = torch.randn(m, k, device=DEV).half()
                if big:
                    x[:, :8] = 1000
                y = gemv.w8_linear(x, w, s)
                err = rel_err(y, x.double() @ wref)
                ok = bool(torch.isfinite(y).all()) and err < 2e-3
                fails += not ok
                if not ok or m in (1, 5, 64):
                    print(f"  M={m} big={big}: rel err {err:.2e}{'' if ok else '  FAIL'}")
    print("== large scales, activations at 2000 (the exact outputs exceed the FP16 range)")
    w, s, wref = make(2560, 1024, 128, big_scales=True)
    for m in (1, 3, 5):
        x = torch.randn(m, 2560, device=DEV).half()
        x[:, :8] = 2000
        y = gemv.w8_linear(x, w, s)
        ref = x.double() @ wref
        print(f"  M={m}: max |ref| {ref.abs().max().item():.3g}, finite {bool(torch.isfinite(y).all())}")
    return fails


def time_graph(f: Callable[[], object]) -> float:
    """Microseconds per layer of f (which runs all layers) captured in a HIP graph."""
    f()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        f()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / REPLAYS / LAYERS


def speed() -> None:
    """Print the time per call of the int8 kernels, exllama's and the PyTorch path."""
    print(f"== speed in HIP graphs, {LAYERS} distinct weights, us per call")
    for k, n, group in ((2048, 4096, 128), (2048, 8192, 128), (4096, 2048, 128), (2560, 9728, 32), (9728, 2560, 32)):
        weights = [make(k, n, group)[:2] for _ in range(LAYERS)]
        zeros = pack_quantized_values_into_int32(
            torch.full((k // group, n), 128, dtype=torch.int32, device=DEV), WT, packed_dim=1,
        )
        shuffled = []
        for w, _ in weights:
            q = w.clone()
            ops.gptq_shuffle(q, 8)
            shuffled.append(q)
        row = f"K={k} N={n} G={group}:"
        for m in (1, 3, 5, 64):
            x = torch.randn(m, k, device=DEV).half()
            agx = time_graph(lambda x=x, weights=weights: [gemv.w8_linear(x, w, s) for w, s in weights])
            exl = time_graph(lambda x=x, weights=weights, shuffled=shuffled, zeros=zeros: [
                ops.gptq_gemm(x, q, zeros, s, True, True, 8) for q, (_, s) in zip(shuffled, weights, strict=True)
            ])
            old = time_graph(lambda x=x, weights=weights: [torch.matmul(x, torch_path(w, s)) for w, s in weights])
            row += f"  M={m}: agx {agx:.0f}, exllama {exl:.0f}, torch {old:.0f}"
        print(row, flush=True)
        del weights, shuffled
        torch.cuda.empty_cache()


def main() -> int:
    """Run the tests; exit code 1 on a failure."""
    torch.manual_seed(0)
    fails = exactness()
    speed()
    print("FAILS", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
