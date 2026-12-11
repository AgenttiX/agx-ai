"""Checks the Triton kernels of Qwen4 that still run on XPU against PyTorch on the CPU.

Run in the vllm-intel:qwen4 image with the GPU: python test_qwen4_triton.py
Triton's Intel backend miscompiled a kernel with masked loads (test_ple_conv.py), so these are the others that choose
between two sources with masks: the n-gram ids, the gate of the PLE layer, the compression of the QSA indexer's keys
and its metadata. Memory that must not be read is filled with large values.
"""

import importlib
import sys

import torch

ple = importlib.import_module("vllm.models.qwen4_exp.common.ops.ple")
qsa = importlib.import_module("vllm.models.qwen4_exp.xpu.ops.qsa")
index = importlib.import_module("vllm.models.qwen4_exp.common.qsa_indexer")
ocl = importlib.import_module("vllm.agx_intel.ocl")
RATIO, HD, PAGE = 4, 128, 4
JUNK = 1000.0
failed = 0


def report(name: str, ok: bool, detail: object = "") -> None:
    """Count and print a failed check (all with -v)."""
    global failed  # noqa: PLW0603
    failed += not ok
    if not ok or "-v" in sys.argv:
        print("ok   " if ok else "WRONG", name, detail)


def starts(lens: list[int]) -> torch.Tensor:
    """The first row of each request and the end."""
    return torch.tensor([sum(lens[:r]) for r in range(len(lens) + 1)], dtype=torch.int32)


def ngram_ids(lens: list[int]) -> None:
    """The n-gram ids, which hash each token with the 1 and 2 tokens before it, and the context of the request."""
    eos, heads = 7, 8
    ids = torch.randint(8, 248320, (sum(lens),))
    ids[torch.rand(len(ids)) < 0.1] = eos
    context = torch.randint(8, 248320, (len(lens), 2))
    context[0, 0] = eos
    mult = torch.tensor([0x9E3779B97F4A7C15 - 2**64 | 1, 0x5851F42D4C957F2D, 0x14057B7EF767814F])
    sizes = torch.randint(9_900_000, 10_000_000, (2 * heads,)) | 1
    offsets = torch.cumsum(sizes, 0) - sizes
    start = starts(lens)
    ref = torch.empty(len(ids), 2 * heads, dtype=torch.int64)
    for r in range(len(lens)):
        seq = torch.cat([context[r], ids[start[r] : start[r + 1]]])
        for t in range(2, len(seq)):
            # A token before an end-of-text token (the current one does not count) is replaced by it.
            one = seq[t - 1]
            two = seq[t - 2] if one != eos else torch.tensor(eos)
            mixed = seq[t] * mult[0] ^ one * mult[1]
            for n, value in ((0, mixed), (1, mixed ^ two * mult[2])):
                part = slice(n * heads, (n + 1) * heads)
                ref[start[r] + t - 2, part] = torch.remainder(value, sizes[part]) + offsets[part]
    inputs = (ids.to(torch.int32), start, context, mult, sizes, offsets)
    got = ple.ple_ngram_ids(*(v.to("xpu") for v in inputs), eos, heads)
    ocl.wait()
    wrong = (got.cpu() != ref).any(1).nonzero().flatten().tolist()
    report(f"n-gram ids {lens}", not wrong, f"rows {wrong[:10]}")


def gate(rows: int) -> None:
    """The gate and the normalized input of the convolution."""
    h, hc = 2048, 4
    b = torch.bfloat16
    key, hidden = torch.randn(rows, h * hc + h).to(b), torch.randn(rows, h * hc).to(b)
    weights = [(torch.randn(h * hc) * 0.1).to(b) for _ in range(3)]
    k, v = key.split([h * hc, h], 1)

    def norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x = x.float().view(rows, hc, h)
        return (x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w.float().view(hc, h))).to(b).float()

    d = ((norm(k, weights[0]) * norm(hidden, weights[1])).to(b).float().sum(-1).to(b).float() / h**0.5).to(b).float()
    g = (d.sign() * d.abs().clamp_min(1e-6).sqrt().to(b).float()).sigmoid().to(b).float()
    gated = (g[..., None] * v.float()[:, None]).to(b)
    ref = (gated.view(rows, -1).float(), norm(gated, weights[2]).view(rows, -1))
    kx, vx = key.to("xpu").split([h * hc, h], 1)
    got = ple.ple_gate(kx, vx, hidden.to("xpu"), *(w.to("xpu") for w in weights), 1e-6)
    ocl.wait()
    for name, a, r in zip(("gated", "normed"), got, ref, strict=True):
        err = ((a.cpu().float() - r).norm(dim=1) / r.norm(dim=1)).max().item()
        report(f"gate {rows} rows, {name}", err < 0.02, f"relative error {err:.4f}")


def compress(lens: list[int], before: list[int], ring: int = 8) -> None:
    """The mean key and first position of each group of 4 tokens: from this step's rows and the ring of earlier ones."""
    reqs, n, start = len(lens), sum(lens), starts(lens)
    keys = [torch.randn(b + c, HD).to(torch.bfloat16) for b, c in zip(before, lens, strict=True)]
    cache = torch.full((reqs + 3, ring, 1, HD), JUNK, dtype=torch.bfloat16)
    rope = torch.full((reqs + 3, ring, 1, 3), 10**6, dtype=torch.int64)
    blocks = torch.randperm(reqs + 2)[:reqs] + 1
    rows, positions, requests = [], [], []
    for r, (b, c) in enumerate(zip(before, lens, strict=True)):
        for p in range(max(0, b - ring), b):
            cache[blocks[r], p % ring, 0] = keys[r][p]
            rope[blocks[r], p % ring, 0] = p * 3 + torch.arange(3)
        rows.append(keys[r][b:])
        positions.append(torch.arange(b, b + c))
        requests += [r] * c
    logical = torch.cat(positions)
    slots = torch.where((logical + 1) % RATIO == 0, logical, -1).to(torch.int32)
    ref = torch.zeros(n, HD)
    first = torch.zeros(n, 3, dtype=torch.int64)
    for i in range(n):
        if slots[i] >= 0:
            p = int(logical[i])
            ref[i] = keys[requests[i]][p - RATIO + 1 : p + 1].float().mean(0)
            first[i] = (p - RATIO + 1) * 3 + torch.arange(3)
    x = {"device": "xpu"}
    pooled, pos = qsa.qsa_compress_groups_with_ratio(
        torch.cat(rows)[:, None].to("xpu"), (logical[:, None, None] * 3 + torch.arange(3)).to("xpu"), cache.to("xpu"),
        blocks[:, None].to(torch.int32).to("xpu"), torch.tensor(requests, dtype=torch.int32, **x), start.to("xpu"),
        logical.to("xpu"), slots.to("xpu"), RATIO, rope.to("xpu"),
    )
    ocl.wait()
    used = slots >= 0
    bad = ((pooled.cpu()[:, 0].float() - ref).abs() > 0.02).any(1) & used
    report(f"compressed keys {lens} after {before}", not bad.any(), f"rows {bad.nonzero().flatten().tolist()[:10]}")
    bad = (pos.cpu() != first).any(1) & used
    report(f"first positions {lens} after {before}", not bad.any(), f"rows {bad.nonzero().flatten().tolist()[:10]}")


def metadata(lens: list[int], before: list[int], ratio: int, ring: int) -> None:
    """The request, position, visible blocks and cache slot of each row."""
    reqs, n, start = len(lens), sum(lens), starts(lens)
    seq = torch.tensor([b + c for b, c in zip(before, lens, strict=True)], dtype=torch.int32)
    table = (torch.randperm(reqs * 1200).view(reqs, 1200) + 1).to(torch.int32)
    request = torch.repeat_interleave(torch.arange(reqs), torch.tensor(lens))
    position = torch.cat([torch.arange(b, b + c) for b, c in zip(before, lens, strict=True)])
    if ring:
        last = position + ring >= seq[request]
        slot = torch.where(last, table[request, 0] * ring + position % ring, -1)
    else:
        group = position // ratio
        slot = torch.where((position + 1) % ratio == 0, table[request, group // PAGE] * PAGE + group % PAGE, -1)
    out = [torch.full((n,), -9, dtype=d, device="xpu") for d in (torch.int32, torch.int64, torch.int32, slot.dtype)]
    if ring:  # the circular cache keeps int64 slots as vLLM's common slot mapping
        out[3] = out[3].to(torch.int64)
    common = torch.arange(n, device="xpu")
    index._launch_qsa_metadata_kernel(  # noqa: SLF001
        start.to("xpu"), seq.to("xpu"), common, table.to("xpu"), *out, None, storage_block_size=PAGE,
        compress_ratio=ratio, circular_buffer_size=ring, request_capacity=None,
    )
    ocl.wait()
    refs = (request, position, (position + 1) // ratio, slot)
    for name, got, ref in zip(("requests", "positions", "visible blocks", "slots"), out, refs, strict=True):
        wrong = (got.cpu().long() != ref.long()).nonzero().flatten().tolist()
        report(f"metadata {lens} after {before} ring {ring}: {name}", not wrong, f"rows {wrong[:10]}")


def main() -> None:
    """All kernels at the sizes of prompts, decoding and drafted tokens."""
    for lens in ([1], [3], [72], [2048], [3, 40, 1]):
        ngram_ids(lens)
    for rows in (1, 3, 72, 600):
        gate(rows)
    for lens, before in (([1], [7]), ([3], [9]), ([3], [6]), ([72], [0]), ([72], [2048]), ([2048], [2050]),
                         ([3, 30, 1], [5, 0, 1023])):
        compress(lens, before)
        metadata(lens, before, RATIO, 0)
        metadata(lens, before, RATIO, 8)
    print("OK" if not failed else f"{failed} checks failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
