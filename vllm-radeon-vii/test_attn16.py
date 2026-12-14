r"""Exactness and speed of the gfx906 FP16 attention of prompt chunks (agx_gfx906/attn16.hip) for Qwen3-Embedding-4B.

Against an FP32 reference and Triton's unified attention with its gfx906 tiles, for every query length 1-200 with and
without earlier context and mixed batches, in separate K and V tensors and in the layout of vLLM's Triton backend (K and
V of a token and head side by side in one tensor). Run in the image:
    docker run --rm --device /dev/dri --device /dev/kfd --group-add video -v $PWD/vllm-radeon-vii:/w \
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-gfx906:latest /w/test_attn16.py
"""

import math
import random
import sys

from test_prefill_tiles import DIM, KV_HEADS, TOLERANCE, Batch, time_ms  # pyrefly: ignore[missing-import]
import torch
from vllm.agx_gfx906 import attn16  # pyrefly: ignore[missing-import]


def run(batch: Batch, out: torch.Tensor) -> None:
    """The HIP kernel into out (it must take every case of these tests; batches of one token are checked as chunks)."""
    if not attn16.supported(batch.q, batch.k, batch.table, batch.cu, batch.lens, max(2, *batch.query_lens), False,
                            True, (-1, -1), 0.0):
        raise RuntimeError("attn16 does not support the test's arguments")
    attn16.attention(batch.q, batch.k, batch.v, out, batch.cu, batch.lens, max(batch.seq_lens), batch.table, DIM**-0.5)


def run_triton(batch: Batch, max_query_len: int) -> None:
    """Triton's unified attention (the patched function would call the HIP kernel)."""
    enabled, attn16.ENABLED = attn16.ENABLED, False
    try:
        batch.run(max_query_len)
    finally:
        attn16.ENABLED = enabled


def interleave(batch: Batch) -> None:
    """Put K and V into one tensor [blocks, block size, KV heads, 2 x 128], as vLLM's Triton backend views its cache."""
    kv = torch.cat([batch.k, batch.v], dim=-1)
    batch.k, batch.v = kv[..., :DIM], kv[..., DIM:]
    assert batch.k.shape[2] == KV_HEADS


def main() -> int:
    """Check the cases, then time Qwen's batches."""
    torch.manual_seed(0)
    rng = random.Random(0)
    cases = [([n], [0]) for n in range(1, 201)] + [([n], [rng.randint(1, 300)]) for n in range(1, 201)]
    cases += [
        ([rng.randint(1, 300) for _ in range(n)], [rng.choice([0, 0, rng.randint(1, 200)]) for _ in range(n)])
        for n in (2, 5, 17, 40)
        for _ in range(5)
    ]
    fails = 0
    worst = worst_triton = 0.0
    for i, (query_lens, context_lens) in enumerate(cases):
        batch = Batch(query_lens, context_lens)
        if i % 2:
            interleave(batch)
        ref = batch.reference()
        out = torch.full_like(batch.q, float("nan"))
        run(batch, out)
        run_triton(batch, max(query_lens))
        err = (out.float() - ref).abs().max().item()
        worst = max(worst, err) if not math.isnan(err) else math.nan
        worst_triton = max(worst_triton, (batch.out.float() - ref).abs().max().item())
        if not err <= TOLERANCE:
            fails += 1
            print(f"FAIL query lens {query_lens[:6]} context {context_lens[:6]}: {err:.1e}")
    print(f"{len(cases)} batches, worst error {worst:.1e} (Triton {worst_triton:.1e}, tolerance {TOLERANCE:.0e}), "
          f"FAILS {fails}")
    print("batch: Triton (gfx906 tiles) / attn16 (ms)")
    timed = {
        "17 x 480 tokens": ([480] * 17, [0] * 17),
        "17 texts, the first one after 180 tokens of context": ([300, *[480] * 15, 212], [180] + [0] * 16),
        "2048 tokens after 6000": ([2048], [6000]),
        "8 x 100 tokens": ([100] * 8, [0] * 8),
        "64 x 20 tokens": ([20] * 64, [0] * 64),
        "10 tokens": ([10], [0]),
    }
    for name, (query_lens, context_lens) in timed.items():
        batch = Batch(query_lens, context_lens)
        interleave(batch)
        out = torch.empty_like(batch.q)
        longest = max(query_lens)
        triton = time_ms(lambda b=batch, m=longest: run_triton(b, m))
        hip = time_ms(lambda b=batch, o=out: run(b, o))
        print(f"{name}: {triton:.3f} / {hip:.3f} ({triton / hip:.2f}x)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
