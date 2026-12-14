r"""Exactness and speed of the gfx906 prefill tiles of vLLM's unified attention (kernels.patch) for Qwen3-Embedding-4B.

The patched launcher takes 16 query tokens (64 rows) per program for prompt chunks (max_seqlen_q > 1) with 32/8 heads
of 128 and an FP16 cache. With max_seqlen_q = 1, the same call keeps the original 4 tokens per program (the 2D kernel
reads the lengths from the device, so the results are the same), which this test uses as the baseline.

Run in the image:
    docker run --rm --device /dev/dri --device /dev/kfd --group-add video -v $PWD/vllm-radeon-vii:/w \
        --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-gfx906:latest /w/test_prefill_tiles.py
"""

from collections.abc import Callable
import itertools
import random
import sys

import torch
from vllm.v1.attention.ops.triton_unified_attention import unified_attention  # pyrefly: ignore

# Qwen3-Embedding-4B: 32 query heads, 8 KV heads of 128, causal; vLLM's block size of 16 tokens.
HEADS: int = 32
KV_HEADS: int = 8
DIM: int = 128
BLOCK: int = 16
TOLERANCE: float = 4e-3


class Batch:
    """Queries of several sequences, with their keys and values (earlier context included) in a paged cache."""

    query_lens: list[int]
    seq_lens: list[int]
    k: torch.Tensor
    v: torch.Tensor
    table: torch.Tensor
    q: torch.Tensor
    cu: torch.Tensor
    lens: torch.Tensor
    out: torch.Tensor

    def __init__(self, query_lens: list[int], context_lens: list[int]) -> None:
        """Make random inputs; the cache blocks of the sequences are shuffled."""
        self.query_lens = query_lens
        self.seq_lens = [q + c for q, c in zip(query_lens, context_lens, strict=True)]
        blocks = [-(-s // BLOCK) for s in self.seq_lens]
        perm = torch.randperm(sum(blocks) + 4, device="cuda")
        self.k = torch.randn(perm.numel(), BLOCK, KV_HEADS, DIM, device="cuda", dtype=torch.float16)
        self.v = torch.randn_like(self.k)
        self.table = torch.zeros(len(blocks), max(blocks), dtype=torch.int32, device="cuda")
        for i, (start, n) in enumerate(zip(itertools.accumulate([0, *blocks]), blocks, strict=False)):
            self.table[i, :n] = perm[start:start + n]
        self.q = torch.randn(sum(query_lens), HEADS, DIM, device="cuda", dtype=torch.float16)
        self.cu = torch.tensor([0, *itertools.accumulate(query_lens)], dtype=torch.int32, device="cuda")
        self.lens = torch.tensor(self.seq_lens, dtype=torch.int32, device="cuda")
        self.out = torch.empty_like(self.q)

    def run(self, max_query_len: int) -> None:
        """Unified attention into self.out (max_query_len 1: the original tiles)."""
        unified_attention(
            self.q, self.k, self.v, self.out, self.cu, max_query_len, self.lens, max(self.seq_lens), DIM**-0.5, True,
            (-1, -1), self.table, 0, None, None, None
        )

    def reference(self) -> torch.Tensor:
        """FP32 attention per sequence, each query seeing its context and the earlier queries."""
        ref = torch.empty(self.q.shape, dtype=torch.float32, device="cuda")
        for i, (s, a, b) in enumerate(zip(self.seq_lens, self.cu[:-1].tolist(), self.cu[1:].tolist(), strict=True)):
            blocks = self.table[i, :-(-s // BLOCK)].long()
            k, v = (c[blocks].reshape(-1, KV_HEADS, DIM)[:s].float().repeat_interleave(HEADS // KV_HEADS, 1)
                    for c in (self.k, self.v))
            mask = torch.ones(b - a, s, dtype=torch.bool, device="cuda").tril(s - (b - a))
            ref[a:b] = torch.nn.functional.scaled_dot_product_attention(
                self.q[a:b].float().transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask
            ).transpose(0, 1)
        return ref


def time_ms(f: Callable[[], None], n: int = 10) -> float:
    """Mean time of f in milliseconds."""
    f()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        f()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def main() -> int:
    """Check every query length 1-200 with and without context and mixed batches, then time Qwen's batches."""
    torch.manual_seed(0)
    rng = random.Random(0)
    cases = [([n], [0]) for n in range(1, 201)] + [([n], [rng.randint(1, 300)]) for n in range(1, 201)]
    cases += [
        ([rng.randint(1, 300) for _ in range(n)], [rng.choice([0, 0, rng.randint(1, 200)]) for _ in range(n)])
        for n in (2, 5, 17, 40)
        for _ in range(5)
    ]
    fails = 0
    worst = 0.0
    for query_lens, context_lens in cases:
        batch = Batch(query_lens, context_lens)
        ref = batch.reference()
        for max_query_len in (max(query_lens), 1):
            batch.run(max_query_len)
            err = (batch.out.float() - ref).abs().max().item()
            worst = max(worst, err)
            if not err <= TOLERANCE:
                fails += 1
                print(f"FAIL query lens {query_lens[:6]} context {context_lens[:6]} max_q {max_query_len}: {err:.1e}")
    print(f"{len(cases)} batches, worst error {worst:.1e} (tolerance {TOLERANCE:.0e}), FAILS {fails}")
    print("batch: original tiles / gfx906 tiles (ms)")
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
        old, new = (time_ms(lambda m=m, b=batch: b.run(m)) for m in (1, max(query_lens)))
        print(f"{name}: {old:.3f} / {new:.3f} ({old / new:.2f}x)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
