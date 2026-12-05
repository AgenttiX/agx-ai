"""Checks attn.cl (vllm.agx_intel.xpu_attn) against a PyTorch reference on a paged KV cache, and times it.

Run in the vllm-intel image with the GPU: python test_attn.py
"""

import time

import torch
from vllm.agx_intel import ocl, xpu_attn


def reference(q, kc, vc, ks, vs, cu, seqk, bt, scale, window, mm=None):
    """The attention in FP32 with PyTorch (mm: per sequence, the inclusive bidirectional ranges of images)."""
    out = torch.empty_like(q, dtype=torch.float32)
    hq, hkv = q.shape[1], kc.shape[2]
    bs = kc.shape[1]
    for s in range(len(seqk)):
        a, b = cu[s].item(), cu[s + 1].item()
        n = seqk[s].item()
        idx = torch.arange(n, device=q.device)
        blk = bt[s][idx // bs]
        kk = kc[blk, idx % bs].float()  # n, hkv, d
        vv = vc[blk, idx % bs].float()
        if ks is not None:
            kk = kk * ks[blk, idx % bs][..., None]
            vv = vv * vs[blk, idx % bs][..., None]
        kk = kk.repeat_interleave(hq // hkv, 1)
        vv = vv.repeat_interleave(hq // hkv, 1)
        qq = q[a:b].float() * scale
        sc = torch.einsum("thd,nhd->htn", qq, kk)
        pos = n - (b - a) + torch.arange(b - a, device=q.device)
        mask = idx[None, :] > pos[:, None]
        for rs, re in (mm[s] if mm else []):
            if rs < re:
                inr = (pos[:, None] >= rs) & (pos[:, None] <= re) & (idx[None, :] >= rs) & (idx[None, :] <= re)
                mask &= ~inr
        if window >= 0:
            mask |= idx[None, :] < (pos[:, None] - window)
        sc = sc.masked_fill(mask[None], float("-inf"))
        out[a:b] = torch.einsum("htn,nhd->thd", sc.softmax(-1), vv)
    return out


def run(d, hq, hkv, qlens, klens, window, int8, bs=64, timing=False, mm=None):
    """Check the kernel against the reference on a random paged cache (and time it).

    mm: per sequence, a list of inclusive (start, end) ranges of image positions (Gemma 4's bidirectional mask).
    """
    dev = "xpu"
    torch.manual_seed(0)
    nblk_seq = [(k + bs - 1) // bs for k in klens]
    nb = sum(nblk_seq) + 3
    # The cache as vLLM's Triton backend sees it: [blocks, heads, bs, 2 * d] transposed to [blocks, bs, heads, ...]
    kv = torch.randn(nb, hkv, bs, 2 * d, device=dev)
    ks = vs = None
    if int8:
        kv = torch.randint(-127, 128, kv.shape, device=dev, dtype=torch.int8)
        ks = torch.rand(nb, bs, hkv, device=dev) * 0.02
        vs = torch.rand(nb, bs, hkv, device=dev) * 0.02
    else:
        kv = kv.half()
    kc, vc = kv.transpose(1, 2).split(d, dim=-1)
    perm = torch.randperm(nb, device=dev, dtype=torch.int32)
    bt = torch.zeros(len(klens), max(nblk_seq), dtype=torch.int32, device=dev)
    o = 0
    for s, n in enumerate(nblk_seq):
        bt[s, :n] = perm[o:o + n]
        o += n
    cu = torch.tensor([0, *torch.tensor(qlens).cumsum(0).tolist()], dtype=torch.int32, device=dev)
    seqk = torch.tensor(klens, dtype=torch.int32, device=dev)
    q = torch.randn(sum(qlens), hq, d, device=dev).half()
    out = torch.empty_like(q)
    scale = d ** -0.5
    ws = (window, 0) if window >= 0 else None
    mmt = None
    if mm:
        nr = max(len(r) for r in mm)
        mmt = torch.tensor([list(r) + [(0, 0)] * (nr - len(r)) for r in mm], dtype=torch.int32, device=dev)
    args = (q, kc, vc, out, cu, max(qlens), seqk, max(klens), bt, scale, ws, int8, ks, vs, mmt)
    xpu_attn.attention(*args)
    ref = reference(q, kc, vc, ks, vs, cu, seqk, bt, scale, window, mm)
    # The error relative to the output's magnitude (the outputs are averages of V rows, smaller than V).
    err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
    qs = qlens if len(qlens) <= 4 else f"{len(qlens)}x{qlens[0]}"
    ks_ = klens if len(klens) <= 4 else f"{len(klens)}x{klens[0]}"
    msg = f"D={d} Hq={hq} Hkv={hkv} q={qs} k={ks_} window={window} int8={int8} mm={mm}: rel err {err:.1e}"
    if timing:
        # The best of 5 rounds (the GPU may be shared with other processes).
        best = float("inf")
        for _ in range(5):
            ocl.wait()
            n = 10
            t0 = time.perf_counter()
            for _ in range(n):
                xpu_attn.attention(*args)
            ocl.wait()
            best = min(best, (time.perf_counter() - t0) / n)
        # The K/V bytes read at least once (decoding: the bandwidth bound)
        kv_bytes = sum(min(n, window + q + 1) if window >= 0 else n for n, q in zip(klens, qlens, strict=True))
        kv_bytes *= hkv * 2 * d * (1 if int8 else 2)
        msg += f", {best * 1e3:.3f} ms ({kv_bytes / best / 1e9:.0f} GB/s of K/V)"
    print(msg)
    # int8: Q is quantized to int8 (~0.6 % relative error)
    assert err < (2e-2 if int8 else 2e-3), msg


if __name__ == "__main__":
    import sys

    timing_only = "--timing" in sys.argv
    if not timing_only:
        for int8 in (False, True):
            run(512, 8, 1, [1], [1000], -1, int8)
            run(256, 8, 1, [1, 1], [700, 70], 511, int8)
            run(512, 8, 2, [37, 5], [100, 300], -1, int8)
            run(256, 16, 8, [3], [2000], 1023, int8)
            run(256, 16, 2, [200], [200], -1, int8)
            run(512, 16, 2, [4, 2], [3000, 129], -1, int8)  # speculative decoding
            run(512, 8, 2, [1] * 5, [1, 64, 65, 3000, 9000], -1, int8)  # several sequences
            run(256, 8, 8, [100, 1], [1000, 50], 127, int8)  # G = 1
            run(128, 8, 2, [70], [600], -1, int8)
            run(512, 8, 1, [300], [5000], -1, int8, bs=16)
            # Images: bidirectional ranges within the prefill chunk, split across chunks, two per sequence, with a
            # sliding window that clamps them, and a decode step after an image (no effect).
            run(512, 8, 1, [600], [600], -1, int8, mm=[[(100, 379)]])
            run(512, 8, 2, [300, 400], [300, 1400], -1, int8, mm=[[(250, 529)], [(1100, 1200), (1300, 1500)]])
            run(256, 8, 1, [700], [900], 127, int8, mm=[[(300, 579)]])
            run(512, 8, 1, [1, 1], [600, 900], -1, int8, mm=[[(100, 379)], [(0, 0)]])
    # Timing (Gemma 4 E2B/E4B/26B-A4B and Qwen3.6-35B-A3B shapes)
    for int8 in (False, True):
        run(512, 8, 1, [1], [8192], -1, int8, timing=True)
        run(512, 8, 1, [1], [32768], -1, int8, timing=True)
        run(512, 8, 1, [4], [32768], -1, int8, timing=True)  # speculative decoding: 4 tokens
        run(512, 8, 2, [1] * 4, [8192] * 4, -1, int8, timing=True)  # E4B, 4 sequences
        run(512, 16, 2, [1], [32768], -1, int8, timing=True)  # 26B-A4B global
        run(256, 16, 2, [1], [32768], -1, int8, timing=True)  # Qwen3.6
        run(256, 8, 1, [1], [8192], 511, int8, timing=True)
        run(256, 16, 8, [1], [8192], 1023, int8, timing=True)  # 26B-A4B sliding
        run(512, 8, 2, [2048], [2048], -1, int8, timing=True)
        run(512, 8, 2, [512], [8192], -1, int8, timing=True)  # a prefill chunk after 7.5k tokens
        run(512, 16, 2, [2048], [16384], -1, int8, timing=True)  # 26B-A4B, a chunk at 14k-16k
        run(256, 16, 2, [2048], [2048], -1, int8, timing=True)  # Qwen3.6
        run(256, 8, 2, [2048], [2048], 511, int8, timing=True)
        run(256, 16, 8, [2048], [8192], 1023, int8, timing=True)
