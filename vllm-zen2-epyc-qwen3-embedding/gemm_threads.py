"""Probe of the CPU's FP32 GEMM speed: one layer of Qwen3-VL-2B's language model (2048 tokens) with vLLM's oneDNN path.

Run in the vLLM CPU image with the threads as the first argument (see README.md). On the 16 cores of the EPYC 7302 it
took 182-185 ms when the host was quiet, 346-390 ms while other guests of the host were busy: run it before a benchmark.
"""

import sys
import time

import torch
import vllm.platforms  # noqa: F401 (loads vLLM's CPU kernels)

from vllm import _cpu_ops as ops

torch.set_num_threads(int(sys.argv[1]))
total = 0.0
for k, n in [(2048, 4096), (2048, 2048), (2048, 12288), (6144, 2048)]:  # qkv, o, gate_up, down
    x = torch.randn(2048, k)
    handler = ops.create_onednn_mm(torch.randn(n, k).t(), 32)
    ops.onednn_mm(handler, x, None)
    start = time.perf_counter()
    for _ in range(5):
        ops.onednn_mm(handler, x, None)
    total += (time.perf_counter() - start) / 5
print(f"threads {sys.argv[1]}: one layer of 2048 tokens {total * 1e3:.0f} ms")
