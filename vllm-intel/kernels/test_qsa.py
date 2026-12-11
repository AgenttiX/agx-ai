"""Checks qsa.cl (vllm.agx_intel.xpu_qsa) against a PyTorch reference and times it.

Run in the vllm-intel image with the GPU: python test_qsa.py [--fp8] [ROWS ...]
(--fp8: the cache in FP8 e4m3, as with kv-cache-dtype fp8; the reference reads the same rounded values.)
The shapes are Qwen4-35B-A3B's: 16 query heads, 2 KV heads, head dimension 256, a selection of 2048 tokens.
"""

import importlib
import sys
import time

import torch

xpu_qsa = importlib.import_module("vllm.agx_intel.xpu_qsa")
ocl = importlib.import_module("vllm.agx_intel.ocl")
HEADS, KV_HEADS, HD, TOPK, PAGE = 16, 2, 256, 2048, 16
FP8 = "--fp8" in sys.argv


def reference(q, k_cache, v_cache, indices, block_table, token_to_req):
    """The attention of each row over its selected rows, in float32."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = HEADS // KV_HEADS
    for r in range(q.shape[0]):
        sel = indices[r][indices[r] >= 0].long()
        if not sel.numel():
            continue
        pages = block_table[token_to_req[r], sel // PAGE].long()
        k = k_cache[pages, sel % PAGE].float()  # [n, KV_HEADS, HD] (FP8: converted by PyTorch)
        v = v_cache[pages, sel % PAGE].float()
        for h in range(HEADS):
            s = (k[:, h // group] @ q[r, h].float()) * HD**-0.5
            out[r, h] = torch.softmax(s, 0) @ v[:, h // group]
    return out


def case(rows, ctx, causal):
    """Random queries and a paged cache of ctx tokens; causal: each row selects the tokens up to its position."""
    pages = (ctx + PAGE - 1) // PAGE
    nb = pages + 5
    dtype = torch.float8_e4m3fn if FP8 else torch.bfloat16
    kv_cache = (torch.randn(nb, KV_HEADS, PAGE, 2 * HD, device="xpu")).to(dtype)
    k_cache, v_cache = kv_cache.transpose(1, 2).split(HD, dim=-1)
    q = torch.randn(rows, HEADS, HD, device="xpu").to(torch.bfloat16)
    block_table = torch.randperm(nb, device="xpu")[:pages].to(torch.int32)[None]
    indices = torch.full((rows, TOPK), -1, dtype=torch.int32, device="xpu")
    for r in range(rows):
        if causal:
            pos = ctx - rows + r
            sel = torch.randperm(min(pos + 1, TOPK), device="xpu")  # unordered, like the indexer's selection
            if pos + 1 > TOPK:
                sel = torch.randperm(pos + 1, device="xpu")[:TOPK]
        else:
            sel = torch.randperm(ctx, device="xpu")[: TOPK // 2]
        indices[r, : sel.numel()] = sel.to(torch.int32)
    token_to_req = torch.zeros(rows, dtype=torch.int32, device="xpu")
    return q, k_cache, v_cache, indices, block_table, token_to_req


def check_blocks(rows, ctx):
    """Block IDs, positions and the output gate (the interface of models/qwen4_exp/xpu) against the token indices."""
    ratio = 4
    q, k_cache, v_cache, _, block_table, token_to_req = case(rows, ctx, True)
    positions = torch.arange(ctx - rows, ctx, device="xpu")
    blocks = torch.full((rows, TOPK // ratio), -1, dtype=torch.int32, device="xpu")
    indices = torch.full((rows, TOPK + ratio - 1), -1, dtype=torch.int32, device="xpu")
    for r in range(rows):
        visible = (ctx - rows + r + 1) // ratio
        sel = torch.randperm(visible, device="xpu")[: TOPK // ratio]
        blocks[r, : sel.numel()] = sel.to(torch.int32)
        tokens = torch.cat([(sel[:, None] * ratio + torch.arange(ratio, device="xpu")).flatten(),
                            torch.arange(visible * ratio, ctx - rows + r + 1, device="xpu")])
        indices[r, : tokens.numel()] = tokens.to(torch.int32)
    gate = torch.randn(rows, HEADS * HD, device="xpu").to(torch.bfloat16) * 3
    out = torch.empty_like(q)
    assert xpu_qsa.sparse_paged_attention(q, k_cache, v_cache, blocks, block_table, token_to_req, out,
                                          positions=positions, compress_ratio=ratio, output_gate=gate)
    ref = reference(q, k_cache, v_cache, indices, block_table, token_to_req) * gate.view(q.shape).float().sigmoid()
    err = ((out.float() - ref).norm() / ref.norm()).item()
    print(f"blocks: rows {rows} ctx {ctx}: rel err {err:.4f}")
    assert err < 0.01, err


def main():
    """Check small cases, then time Qwen4-35B-A3B's prefill and decode shapes."""
    for rows, ctx, causal in [(5, 300, True), (3, 3000, True), (4, 1000, False), (2, 40, True)]:
        args = case(rows, ctx, causal)
        out = torch.empty_like(args[0])
        assert xpu_qsa.sparse_paged_attention(*args, out)
        ref = reference(*args)
        err = ((out.float() - ref).norm() / ref.norm()).item()
        print(f"rows {rows} ctx {ctx} causal {causal}: rel err {err:.4f}")
        assert err < 0.01, err
    for rows, ctx in [(5, 300), (3, 3001), (1, 3), (2, 2051), (3, 4098)]:
        check_blocks(rows, ctx)
    for rows in [int(a) for a in sys.argv[1:] if a != "--fp8"] or [2048, 1]:
        args = case(rows, max(rows, 2048), True)
        out = torch.empty_like(args[0])
        xpu_qsa.sparse_paged_attention(*args, out)
        ocl.wait()
        n = 3 if rows > 64 else 50
        t = time.perf_counter()
        for _ in range(n):
            xpu_qsa.sparse_paged_attention(*args, out)
        ocl.wait()
        dt = (time.perf_counter() - t) / n
        print(f"rows {rows}, context {max(rows, 2048)}: {dt * 1e3:.2f} ms per layer")
    print("OK")


if __name__ == "__main__":
    main()
