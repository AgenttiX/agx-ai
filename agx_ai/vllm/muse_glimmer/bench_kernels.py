r"""Check the int4 weight kernels of Muse Glimmer against Meta's formula, and time them in the model's shapes.

Run it in the image, with the GPU free, e.g. from the root of the repository (for changes of the Python code without a
new image, also with ``-v "$PWD/agx_ai:/usr/local/lib/python3.14/dist-packages/agx_ai:ro"``)::

    docker run --rm --gpus '"device=0"' --memory 16g --entrypoint python3 \
        IMAGE -m agx_ai.vllm.muse_glimmer.bench_kernels
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch

from agx_ai.vllm.muse_glimmer import fq4_kernels as kernels
from agx_ai.vllm.muse_glimmer import gemm_q4

#: The matrices of a decoder layer as (outputs, inputs): Q, K, V and the gate; the attention's output; the two inputs
#: and the output of the MLP
LAYER: tuple[tuple[int, int], ...] = ((4096 + 512 + 4096, 6656), (6656, 4096), (2 * 19968, 6656), (6656, 19968))
HEAD: tuple[int, int] = (202048, 6656)
#: The matrices that only the drafter has: Q, K and V, and the projection of the model's hidden states
DRAFTER: tuple[tuple[int, int], ...] = ((6144, 6656), (6656, 33280))
LAYERS: int = 52


def weights(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random weights with the value ranges of the checkpoint, in its layout."""
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
    scale = (torch.rand(n, k // 256, device="cuda") * 2e-3 + 1e-3).half()
    offset = (-7.5 + torch.randn(n, k // 256, device="cuda") * 0.5).half()
    return packed, scale, offset


def check() -> None:
    """Print the relative errors of the kernels against the formula, in all shapes of the model and the drafter."""
    for n, k in LAYER + DRAFTER:
        w = weights(n, k)
        exact = kernels.dequantize(*w).float()
        rt = kernels.repack(*w)
        for m in (1, 16, 25, 300):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            ref = (x.float() @ exact.t()).double()
            q, s, asum = kernels.act_quant(x)
            ref8 = ((q.float() * s.float()[:, None]) @ exact.t()).double()
            sums = q.long().reshape(m, -1, 256).sum(-1)
            err16 = ((kernels.gemm_a16(x, *rt).double() - ref).norm() / ref.norm()).item()
            err8 = ((kernels.gemm_a8(x, *rt).double() - ref8).norm() / ref8.norm()).item()
            err = ((gemm_q4.linear(x, *gemm_q4.pack(*w)).double() - ref8).norm() / ref8.norm()).item()
            act = ((ref8 - ref).norm() / ref.norm()).item()
            print(f"{n}x{k} m={m}: Triton a16 {err16:.1e}, a8 {err8:.1e}, CUDA a8 {err:.1e}, int8 activations "
                  f"{act:.1e}, sums {'ok' if torch.equal(sums.int(), asum) else 'WRONG'}")
    w = weights(1000, 6656)
    ids = torch.randint(0, 1000, (77,), device="cuda")
    ref = kernels.dequantize(*w)[ids]
    host = [t.cpu().pin_memory() for t in w]
    print("embedding:", torch.equal(kernels.embedding(ids, *w), ref), torch.equal(kernels.embedding(ids, *host), ref))


def time_us(m: int, n: int, k: int, kind: str, repeat: int) -> float:
    """The median time of a GEMM in microseconds."""
    rt: tuple[torch.Tensor, ...] = (gemm_q4.pack if kind == "CUDA a8" else kernels.repack)(*weights(n, k))
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    gemm: Any = {"CUDA a8": gemm_q4.linear, "Triton a8": kernels.gemm_a8, "Triton a16": kernels.gemm_a16}[kind]
    for _ in range(3):
        gemm(x, *rt)
    times = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(4):
            gemm(x, *rt)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) / 4 * 1e6)
    return sorted(times)[len(times) // 2]


def main() -> None:
    """Check the kernels and print the times per matrix and per step."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 16, 512, 2048])
    parser.add_argument("--kinds", nargs="+", default=["CUDA a8", "Triton a8", "Triton a16"])
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args()
    check()
    for m in args.tokens:
        for kind in args.kinds:
            layer = [time_us(m, n, k, kind, args.repeat) for n, k in LAYER]
            head = time_us(min(m, 16), *HEAD, kind, args.repeat)
            step = LAYERS * sum(layer) + head
            print(f"m={m} {kind}: " + ", ".join(f"{t:.0f}" for t in layer)
                  + f" us per matrix, lm_head {head:.0f} us, all layers {step / 1e3:.2f} ms, {m / step * 1e6:.0f} t/s")


if __name__ == "__main__":
    main()
