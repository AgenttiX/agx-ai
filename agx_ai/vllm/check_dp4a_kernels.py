#!/usr/bin/env python3
# ruff: noqa: B023  (each closure is timed within its own loop iteration)
r"""Exactness and speed of the dp4a kernels of 2026-12-12 against the paths they replace, on the GPU of the image.

- ``silu_mul``: the MoE GEMM with ``silu(gate) * up`` in its epilogue against the GEMM and vLLM's ``silu_and_mul``.
- ``hc``: ``dp4a_hc_up_mix`` against ``hc_silu``, the dp4a linear layer and ``hc_gate_mix`` (Qwen4Exp's hyper-connection
  mix of one token), bit for bit, and both in CUDA graphs of 80 weight sets.
- ``gemv``: the dp4a GEMV of rows with K = 64-512, in CUDA graphs of 40 weight sets; with ``--save FILE``, its outputs.
  The small-K kernel is chosen by ``AGX_GEMV_SMALLK_P`` (read once per process), so compare two runs:
  ``AGX_GEMV_SMALLK_P=0 ... gemv --save old.pt``, then ``... gemv --save new.pt --compare old.pt``.

Run in the vllm-pascal image (``../../vllm-t480``) with the GPU free, e.g.:

    docker run --rm --gpus all -v vllm-t480_vllm-cache:/root/.cache/vllm \
        -e TORCH_EXTENSIONS_DIR=/root/.cache/vllm/torch_extensions -e VLLM_DP4A_W4A8=1 -v $PWD:/work -w /work \
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest agx_ai/vllm/check_dp4a_kernels.py hc
"""

import argparse
from collections.abc import Callable
from pathlib import Path

# The module runs in a vLLM image; the development environment does not have these packages.
import torch  # pyrefly: ignore[missing-import]
from vllm.model_executor.kernels.linear.mixed_precision.dp4a_w4a8 import (  # pyrefly: ignore[missing-import]
    dp4a_hc_up_mix,
    dp4a_w4a8_linear,
    dp4a_w4a8_moe,
    moe_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # pyrefly: ignore[missing-import]
    moe_align_block_size,
)
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_silu  # pyrefly: ignore[missing-import]


def graph_us(fn: Callable[[], object], calls: int, replays: int = 30) -> float:
    """Microseconds per call of fn (which makes ``calls`` calls) captured in a CUDA graph."""
    graph = torch.cuda.CUDAGraph()
    fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / replays / calls


def random_weights(n: int, k: int, sets: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Random q4_0 weights [n, k / 32, 4] and scales [n, k / 32] (any bits are valid int4 blocks)."""
    return [
        (
            torch.randint(-(2**31), 2**31 - 1, (n, k // 32, 4), dtype=torch.int32, device="cuda"),
            (torch.rand(n, k // 32, device="cuda") * 0.02 + 0.002).half(),
        )
        for _ in range(sets)
    ]


def check_silu_mul() -> None:
    """The MoE GEMM with the fused SiLU against the GEMM and silu_and_mul (Qwen4-35B-A3B's expert shapes).

    Also for one group of experts of the prefill with the experts in pageable host memory (dp4a_moe's
    _apply_pageable_gpu): the group's weights only, the other experts' slots mapped past e_hi, which the GEMM skips.
    """
    experts, n, k, top_k, group = 256, 1024, 2048, 8, 64
    for m in (600, 3264):
        x = (torch.randn(m, k, device="cuda") * 0.5).half()
        wq = torch.randint(-(2**31), 2**31 - 1, (experts, n, k // 8), dtype=torch.int32, device="cuda")
        wd = (torch.rand(experts, n, k // 32, device="cuda") * 0.01 + 0.002).half()
        ids = torch.randn(m, experts, device="cuda").topk(top_k, dim=-1).indices.to(torch.int32)
        for e_hi in (-1, group):
            if e_hi < 0:
                w, s, i, block = wq, wd, ids, moe_block_size(m, top_k, experts)
                sorted_ids, expert_ids, num_post = moe_align_block_size(i, block, experts, None)
            else:
                w, s, i = wq[:e_hi], wd[:e_hi], torch.where(ids < e_hi, ids, e_hi)
                block = max(64, moe_block_size(m, top_k, e_hi))
                sorted_ids, expert_ids, num_post = moe_align_block_size(i, block, e_hi + 1, None)
            # Zeros: the skipped slots stay 0 in both (silu(0) * 0).
            full = torch.zeros(m * top_k, n, dtype=torch.half, device="cuda")
            ref = torch.zeros(m * top_k, n // 2, dtype=torch.half, device="cuda")
            out = torch.zeros_like(ref)

            def old() -> None:
                dp4a_w4a8_moe(x, w, s, full, sorted_ids, expert_ids, num_post, None, top_k, block, 0, e_hi)
                torch.ops._C.silu_and_mul(ref, full)  # noqa: SLF001 - vLLM's activation op

            def new() -> None:
                dp4a_w4a8_moe(x, w, s, out, sorted_ids, expert_ids, num_post, None, top_k, block, 0, e_hi, True)

            old()
            new()
            torch.cuda.synchronize()
            differ = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
            what = "all experts" if e_hi < 0 else f"a group of {e_hi} experts"
            print(f"silu_mul M={m}, {what}: {differ} of {out.numel()} values differ "
                  f"(max {float((out.float() - ref.float()).abs().max()):.3g}); "
                  f"{graph_us(old, 1, 3) / 1000:.2f} -> {graph_us(new, 1, 3) / 1000:.2f} ms")


def check_hc() -> None:
    """dp4a_hc_up_mix against hc_silu + the dp4a linear layer + hc_gate_mix."""
    n, k, hc, sets = 8192, 256, 4, 80
    weights = random_weights(n, k, sets)
    total = differ = 0
    for trial in range(50):
        down = (torch.randn(1, 320, device="cuda") * (3 if trial % 2 else 0.3)).half()
        xn = torch.randn(1, n, device="cuda").half()
        wq, wd = weights[trial % sets]
        ref = hc_gate_mix(xn, dp4a_w4a8_linear(hc_silu(down[:, :k], hc), wq, wd), hc)
        out = dp4a_hc_up_mix(down[:, :k], xn, wq, wd)
        total += ref.numel()
        differ += int((ref.view(torch.int16) != out.view(torch.int16)).sum())
    print(f"hc: {differ} of {total} values differ")
    down = torch.randn(1, 320, device="cuda").half()
    xn = torch.randn(1, n, device="cuda").half()
    old = graph_us(lambda: [hc_gate_mix(xn, dp4a_w4a8_linear(hc_silu(down[:, :k], hc), wq, wd), hc)
                            for wq, wd in weights], sets)
    new = graph_us(lambda: [dp4a_hc_up_mix(down[:, :k], xn, wq, wd) for wq, wd in weights], sets)
    print(f"hc: {old:.1f} -> {new:.1f} us per module")


def check_gemv(save: Path | None, compare: Path | None) -> None:
    """The dp4a GEMV for small K: times, and outputs to save or compare."""
    torch.manual_seed(0)
    outputs: dict[str, torch.Tensor] = {}
    for n, k in ((8192, 256), (2048, 512), (320, 256), (1000, 128), (64, 64)):
        sets = 40
        weights = random_weights(n, k, sets)
        for m in (1, 2, 4):
            x = torch.randn(m, k, device="cuda").half()
            outputs[f"{n}x{k}x{m}"] = dp4a_w4a8_linear(x, *weights[0]).cpu()
        x = torch.randn(1, k, device="cuda").half()
        us = graph_us(lambda: [dp4a_w4a8_linear(x, wq, wd) for wq, wd in weights], sets)
        print(f"gemv {n} x {k}: {us:.1f} us per call (with the activation's quantization)")
    if save is not None:
        torch.save(outputs, save)
    if compare is not None:
        ref = torch.load(compare)
        differ = [key for key in ref if not torch.equal(ref[key].view(torch.int16), outputs[key].view(torch.int16))]
        print("gemv: bit-identical" if not differ else f"gemv: different in {differ}")


def main() -> None:
    """Run the checks given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checks", nargs="+", choices=("silu_mul", "hc", "gemv"))
    parser.add_argument("--save", type=Path, help="gemv: save the outputs to this file")
    parser.add_argument("--compare", type=Path, help="gemv: compare the outputs with this file")
    args = parser.parse_args()
    torch.manual_seed(0)
    for check in args.checks:
        if check == "silu_mul":
            check_silu_mul()
        elif check == "hc":
            check_hc()
        else:
            check_gemv(args.save, args.compare)


if __name__ == "__main__":
    main()
