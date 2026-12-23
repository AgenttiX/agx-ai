"""Check the attention over the 4-bit KV cache of Muse Glimmer against an fp64 reference, and time it.

Run it in the image, with the GPU free, e.g. from the root of the repository (for changes of the Python code without a
new image, also with ``-v "$PWD/agx_ai:/usr/local/lib/python3.14/dist-packages/agx_ai:ro"``)::

    docker run --rm --gpus '"device=0"' --memory 16g --entrypoint python3 IMAGE -m agx_ai.vllm.muse_glimmer.bench_attn
"""

from __future__ import annotations

import argparse
import time

import torch

from agx_ai.vllm.muse_glimmer import attn_q4

PAGE_TOKENS: int = attn_q4.PAGE_TOKENS
SCALE: float = attn_q4.DIM ** -0.5
Q_SCALE: float = 3.87


def quantize(x: torch.Tensor) -> torch.Tensor:
    """Quantize and dequantize by the specification of the checkpoint (``kv_cache.formula``)."""
    g = x.float().reshape(*x.shape[:-1], 4, 32)
    low, high = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span / 15).clamp(min=2.0 ** -24).half().float()
    offset = (low / scale).half().float()
    return ((torch.round(g / scale - offset).clamp(0, 15) + offset) * scale).reshape(x.shape)


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Normalize the last dimension to the RMS 1, as the model does with Q and K."""
    return x / x.pow(2).mean(-1, keepdim=True).sqrt()


class Cache:
    """A cache with the K and V of some sequences in shuffled pages."""

    def __init__(self, lens: list[int], keep: bool = True) -> None:
        pages = [-(-n // PAGE_TOKENS) for n in lens]
        self.lens: list[int] = lens
        self.stride: int = PAGE_TOKENS * attn_q4.KV_HEADS * attn_q4.CELL
        self.kv: torch.Tensor = torch.zeros((sum(pages) + 1) * self.stride, dtype=torch.uint8, device="cuda")
        order = torch.randperm(sum(pages), device="cuda").int() + 1
        self.table: torch.Tensor = torch.zeros((len(lens), max(pages) + 3), dtype=torch.int32, device="cuda")
        self.k: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        for i, n in enumerate(lens):
            self.table[i, :pages[i]] = order[sum(pages[:i]):sum(pages[:i + 1])]
            for start in range(0, n, 65536):
                positions = torch.arange(start, min(n, start + 65536), device="cuda")
                k = rms_norm(torch.randn(len(positions), 2, 128, device="cuda")).bfloat16()
                v = torch.randn(len(positions), 2, 128, device="cuda").bfloat16()
                slots = self.table[i, positions // PAGE_TOKENS].long() * PAGE_TOKENS + positions % PAGE_TOKENS
                attn_q4.store(k, v, self.kv, self.stride, slots)
                if keep:
                    self.k.append(k)
                    self.v.append(v)

    def run(self, q: torch.Tensor, queries: list[int]) -> torch.Tensor:
        """The attention of the last tokens of each sequence."""
        start = torch.tensor([0, *queries], device="cuda").cumsum(0).int()
        out = torch.empty_like(q)
        attn_q4.attention(q, self.kv, self.stride, self.table, start,
                          torch.tensor(self.lens, device="cuda").int(), SCALE, len(queries), max(queries), out)
        return out


def queries_like(cache: Cache, queries: list[int]) -> torch.Tensor:
    """Queries that are similar to some key, for scores of a realistic range."""
    q = rms_norm(torch.randn(sum(queries), 32, 128, device="cuda"))
    offset = 0
    for i, n in enumerate(queries):
        if cache.k:
            pick = torch.randint(0, cache.lens[i], (n, 32), device="cuda")
            keys = cache.k[i][pick, torch.arange(32, device="cuda") // 16].float()
            q[offset:offset + n] = rms_norm(q[offset:offset + n] * 0.8 + keys * 0.6)
        offset += n
    return (q * Q_SCALE).bfloat16()


def check() -> bool:
    """Compare with the reference for several numbers of sequences, queries and keys."""
    good = True
    for lens, queries in (
        ([1], [1]), ([17], [17]), ([300], [1]), ([2000], [2]), ([5000], [3]), ([5000], [8]), ([5001], [9]),
        ([3333], [16]), ([4100], [2048]), ([700, 3000, 90], [1, 1, 1]), ([700, 3000, 90], [8, 8, 8]),
        ([3000, 700, 90], [1000, 5, 1]), ([40000], [6]),
    ):
        cache = Cache(lens)
        q = queries_like(cache, queries)
        out = cache.run(q, queries).double()
        errors = []
        offset = 0
        for i, n in enumerate(queries):
            k, v = quantize(cache.k[i]).double(), quantize(cache.v[i]).double()
            qi = q[offset:offset + n].double()
            for head in range(0, 32, 5):
                s = qi[:, head] @ k[:, head // 16].t() * SCALE
                keys = torch.arange(lens[i], device="cuda")
                allowed = keys[None] < (lens[i] - n + 1 + torch.arange(n, device="cuda"))[:, None]
                ref = s.masked_fill(~allowed, -torch.inf).softmax(-1) @ v[:, head // 16]
                errors.append(((out[offset:offset + n, head] - ref).norm() / ref.norm()).item())
            offset += n
        good &= max(errors) < 2e-2
        print(f"keys {lens}, queries {queries}: relative error {max(errors):.1e}")
    return good


def main() -> None:
    """Check the kernels and print their times."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", type=int, nargs="+", default=[8192, 131072, 1048576])
    parser.add_argument("--queries", type=int, nargs="+", default=[1, 8, 16, 512, 2048])
    args = parser.parse_args()
    print("correct" if check() else "WRONG")
    for keys in args.keys:
        cache = Cache([keys], keep=False)
        for n in args.queries:
            q = queries_like(cache, [n])
            times = []
            for _ in range(6):
                torch.cuda.synchronize()
                start = time.perf_counter()
                cache.run(q, [n])
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            ms = sorted(times[1:])[2] * 1e3
            pairs = keys * n * attn_q4.HEADS / ms / 1e8
            print(f"{keys} keys, {n} tokens: {ms:.3f} ms per layer, {13 * ms:.1f} ms per step, {pairs:.2f}e11 pairs/s, "
                  f"{keys * 2 * attn_q4.CELL / ms / 1e6:.0f} GB/s")


if __name__ == "__main__":
    main()
