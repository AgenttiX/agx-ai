"""Tests of agx_ai.vllm.nemochonk.agx_share."""

import numpy as np
import pytest

from agx_ai.vllm.nemochonk.agx_share import CPU_MS, GPU_MS, LIMITS, CpuShare


@pytest.mark.parametrize(("gpu_speed", "cpu_speed"), [(1.0, 1.0), (0.5, 1.0), (1.0, 3.0), (2.0, 0.5)])
def test_both_finish_together(gpu_speed: float, cpu_speed: float) -> None:
    """After some blocks, the GPU waits little on any machine, in large and small chunks, and the CPU is used."""
    rng = np.random.default_rng(0)
    share = CpuShare()
    late, unused, total = [], [], []
    for i in range(600):
        tokens = 8192 if i % 3 else 700
        counts = np.sort(rng.integers(1, tokens // 20, 170))
        n = share.choose(tokens, counts)
        cpu = cpu_speed * (CPU_MS[0] + CPU_MS[1] * n + CPU_MS[2] * float(counts[:n].sum()))
        gpu = gpu_speed * (GPU_MS[0] + GPU_MS[1] * (len(counts) - n) + GPU_MS[2] * tokens)
        share.update(gpu, max(cpu - gpu, 0.0))
        if i >= 300:
            late.append(max(cpu - gpu, 0.0))
            unused.append(max(gpu - cpu, 0.0))
            total.append(gpu)
    assert sum(late) < 0.05 * sum(total)
    assert sum(unused) < 0.2 * sum(total)


def test_small_cases() -> None:
    share = CpuShare()
    assert share.choose(100, np.array([], dtype=np.int64)) == 0
    assert share.choose(8192, np.array([1, 2])) == 2  # the GPU is busy with the rest of the block anyway
    for _ in range(300):
        share.choose(8192, np.arange(1, 150))
        share.update(60000.0, 60000.0)  # outliers
    assert share.cpu <= LIMITS[1]
    assert share.gpu <= LIMITS[1]
