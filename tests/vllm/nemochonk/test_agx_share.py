"""Tests of agx_ai.vllm.nemochonk.agx_share."""

import numpy as np
import pytest

from agx_ai.vllm.nemochonk.agx_share import BATCH, CPU_MS, GPU_MS, LIMITS, RADEON_MS, Split, fill_batches


@pytest.mark.parametrize(("gpu_speed", "cpu_speed", "radeon_speed"), [
    (1.0, 1.0, None), (0.5, 1.0, None), (1.0, 3.0, None), (2.0, 0.5, None), (1.0, 1.0, 1.0), (1.0, 0.7, 4.0)])
def test_all_finish_together(gpu_speed: float, cpu_speed: float, radeon_speed: float | None) -> None:
    """After some blocks, the GPU waits little on any machine, in large and small chunks, and the others are used."""
    rng = np.random.default_rng(0)
    split = Split()
    late, unused, total, radeons = [], [], [], []
    for i in range(600):
        tokens = 8192 if i % 3 else 700
        counts = np.sort(rng.integers(1, tokens // 20, 170))
        there = rng.random(170) < 0.35 if radeon_speed else None
        shares = split.choose(tokens, counts, there)
        assert sorted(np.concatenate(shares)) == list(range(170))
        if there is not None:
            assert there[shares.radeon].all()
        cpu = cpu_speed * (CPU_MS[0] + CPU_MS[1] * len(shares.cpu) + CPU_MS[2] * float(counts[shares.cpu].sum()))
        gpu = gpu_speed * (GPU_MS[0] + GPU_MS[1] * len(shares.streamed) + GPU_MS[2] * tokens)
        batches = float((-(-counts[shares.radeon] // BATCH)).sum())
        radeon = (radeon_speed or 0) * (RADEON_MS[0] + RADEON_MS[1] * batches + RADEON_MS[2] * tokens)
        used = len(shares.radeon) > 0
        split.update(gpu, cpu if len(shares.cpu) else None, radeon if used else None)
        if i >= 300:
            late.append(max(cpu - gpu, (radeon if used else 0.0) - gpu, 0.0))
            unused.append(max(gpu - cpu, 0.0))
            total.append(gpu)
            radeons.append(len(shares.radeon))
    assert sum(late) < 0.05 * sum(total)
    assert sum(unused) < 0.2 * sum(total)
    assert (sum(radeons) > 0) == (radeon_speed is not None)


def test_radeon_takes_what_it_has_time_for() -> None:
    """All of its experts if it is fast, the least used of them if it is slow."""
    split = Split()
    counts = np.arange(1, 201)
    there = counts % 2 == 0
    assert len(split.choose(8192, counts, there).radeon) == 100
    split.radeon = 6.0
    radeon = split.choose(8192, counts, there).radeon
    assert 0 < len(radeon) < 100
    assert list(radeon) == list(np.nonzero(there)[0][:len(radeon)])
    split.radeon = LIMITS[1]
    assert len(split.choose(100, counts[:20], there[:20]).radeon) == 0
    split.update(5.0, 5.0)  # without a measurement, it gets another chance
    assert split.radeon < LIMITS[1]


def test_small_cases() -> None:
    split = Split()
    assert [len(part) for part in split.choose(100, np.array([], dtype=np.int64))] == [0, 0, 0]
    assert len(split.choose(8192, np.array([1, 2])).cpu) == 2  # the GPU is busy with the rest of the block anyway
    for _ in range(300):
        split.choose(8192, np.arange(1, 150), np.arange(1, 150) > 50)
        split.update(60000.0, 60000.0, 60000.0)  # outliers
    assert max(split.gpu, split.cpu, split.radeon) <= LIMITS[1]


def test_fill_batches() -> None:
    """Each pair of the chosen experts is in a batch of its expert's slot exactly once, with its weight."""
    rng = np.random.default_rng(0)
    top_k, tokens, empty = 4, 50, 99
    ids = np.array([rng.choice(8, top_k, replace=False) for _ in range(tokens)])
    weights = rng.random(tokens * top_k).astype(np.float32)
    pairs = np.argsort(ids.ravel(), kind="stable")
    offsets = np.concatenate(([0], np.cumsum(np.bincount(ids.ravel(), minlength=8))))
    experts = np.array([5, 2, 7])
    slots = np.array([50, 20, 70], dtype=np.int32)
    out = (np.full(40, -7, np.int32), np.full((40, BATCH), -7, np.int32), np.full((40, BATCH), np.nan, np.float32))
    n = fill_batches(experts, slots, pairs, weights, offsets, top_k, empty, out)
    assert n == sum(-(-int((ids == e).sum()) // BATCH) for e in experts)
    assert (out[0][n:] == -7).all()
    found = {(int(s), int(t)): float(w) for s, row, ws in zip(out[0][:n], out[1][:n], out[2][:n], strict=True)
             for t, w in zip(row, ws, strict=True) if t != empty}
    assert found == {(int(slot), t): float(weights[t * top_k + k]) for e, slot in zip(experts, slots, strict=True)
                     for t in range(tokens) for k in range(top_k) if ids[t, k] == e}
    assert (out[2][:n][out[1][:n] == empty] == 0).all()
