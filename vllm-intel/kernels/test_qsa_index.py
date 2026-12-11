"""Checks qsa_index.cl (vllm.agx_intel.xpu_qsa.index_scores) against a PyTorch reference and times it.

Run in the vllm-intel image with the GPU: python test_qsa_index.py
The shapes are Qwen4-35B-A3B's: 4 query heads, a head dimension of 128, one compressed key per 4 tokens.
"""

import importlib
import time

import torch

xpu_qsa = importlib.import_module("vllm.agx_intel.xpu_qsa")
ocl = importlib.import_module("vllm.agx_intel.ocl")
HEADS, HD, PAGE = 4, 128, 4
UNSET = -7.0


def case(lens, ctx):
    """Requests of lens[i] query rows at the end of contexts of ctx compressed keys, in a shuffled paged cache."""
    pages = -(-ctx // PAGE)
    reqs = len(lens)
    cache = torch.randn(pages * reqs + 3, PAGE, 1, HD, device="xpu").to(torch.bfloat16)
    table = torch.randperm(pages * reqs + 3, device="xpu")[: pages * reqs].view(reqs, pages).to(torch.int32)
    q = torch.randn(sum(lens), HEADS, HD, device="xpu").to(torch.bfloat16)
    visible = torch.cat([ctx - n // 4 + torch.arange(n) // 4 for n in lens]).clamp(0, ctx).to(torch.int32).to("xpu")
    start = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="xpu") + 11
    return q, cache, table, visible, start


def check(lens, ctx, offset=0, rows=None, uniform=False):
    """Compare with float32 PyTorch, including that only the visible columns of the scored rows are written."""
    q, cache, table, visible, start = case(lens, ctx)
    rows = rows or sum(lens)
    width = table.shape[1] * PAGE
    logits = torch.full((rows, width), UNSET, device="xpu")
    assert xpu_qsa.index_scores(q, cache, table, visible, logits, max(lens), None if uniform else start, offset)
    ref = torch.full_like(logits, UNSET)
    first = 0
    for r, n in enumerate(lens):
        keys = cache[table[r].long()].view(-1, HD).float()
        for row in range(max(first, offset), min(first + n, offset + rows)):
            v = int(visible[row])
            ref[row - offset, :v] = (q[row].float() @ keys[:v].T).clamp_min(0).sum(0)
        first += n
    err = ((logits - ref).norm() / ref.norm()).item()
    print(f"requests {lens} keys {ctx} rows {offset}+{rows}: rel err {err:.1e}")
    assert torch.equal(logits == UNSET, ref == UNSET)
    assert err < 1e-5, err


def main():
    """Check decoding and prompt shapes, then time both."""
    check([1], 700, uniform=True)
    check([3], 4000, uniform=True)
    check([3, 3], 501, uniform=True)
    check([37], 130)
    check([5, 21, 2], 333)
    check([50, 9], 333, offset=16, rows=32)
    for n in (1, 3, 2048):
        q, cache, table, visible, start = case([n], 4096)
        logits = torch.empty(n, 4096, device="xpu")
        reps = 5 if n > 64 else 100
        for warm in (True, False):
            t = time.perf_counter()
            for _ in range(1 if warm else reps):
                xpu_qsa.index_scores(q, cache, table, visible, logits, n, start if n > 3 else None)
            ocl.wait()
        print(f"{n} rows, 4096 keys: {(time.perf_counter() - t) / reps * 1e3:.3f} ms")
    print("OK")


if __name__ == "__main__":
    main()
