"""Checks the NVFP4 K/V cache of Qwen4's QSA layers in OpenCL C against upstream's Triton kernels, and times it.

- qsa_ops.cl's qsa_store_nvfp4 (vllm.agx_intel.xpu_qsa.store_nvfp4) must write the same bytes as upstream's
  qsa_store_nvfp4_cache (models/qwen4_exp/xpu/ops/qsa_nvfp4.py), including ties of the E2M1 rounding, -0.0, groups of
  zeros, subnormal and clamped scales, inf and NaN.
- qsa.cl -DNVFP4 (xpu_qsa.sparse_paged_attention) over a cache written by upstream's store must match a PyTorch
  reference over the dequantized rows and upstream's Triton qsa_sparse_paged_attention.

- Both also with a cache whose blocks lie above 2^32 bytes in one tensor, as in the server with 1048576 tokens.

Run in the vllm-intel image with the GPU, next to test_qsa.py: python test_qsa_nvfp4.py [--time] [--no-high] [ROWS ...]
The shapes are Qwen4-35B-A3B's: 16 query heads, 2 KV heads, head dimension 256, a selection of 2048 tokens.
"""

import importlib
import sys
import time

import torch

xpu_qsa = importlib.import_module("vllm.agx_intel.xpu_qsa")
ocl = importlib.import_module("vllm.agx_intel.ocl")
upstream_store = importlib.import_module("vllm.models.qwen4_exp.xpu.ops.qsa_nvfp4").qsa_store_nvfp4_cache
upstream_attn = importlib.import_module("vllm.models.qwen4_exp.xpu.ops.qsa").qsa_sparse_paged_attention
test_qsa = importlib.import_module("test_qsa")

HEADS, KV_HEADS, HD, TOPK, PAGE = 16, 2, 256, 2048, 16
ROW = xpu_qsa.nvfp4_row_bytes(HD)
# Blocks 232 MiB apart: from block 9 past 2^31 bytes and from block 18 past 2^32, as with 1048576 tokens (the store
# check: 20 blocks, 4.3 GiB; the attention check: 24 blocks, 5.2 GiB).
HIGH_BLOCK_BYTES = 232 << 20
HIGH = " (blocks above 4 GiB)"
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def new_cache(blocks, block_bytes=0):
    """K and V caches [blocks, PAGE, KV_HEADS, ROW] as the model's views of one uint8 tensor (nvfp4).

    block_bytes: the blocks that far apart in one larger tensor, as in the server, whose single KV cache tensor also
    holds the other layers' blocks (with 1048576 tokens, 8 GB: offsets above 2^32).
    """
    if not block_bytes:
        kv = torch.zeros(blocks, KV_HEADS, PAGE, 2 * ROW, dtype=torch.uint8, device="xpu")
        return kv.transpose(1, 2).split(ROW, dim=-1)
    buf = torch.zeros((blocks - 1) * block_bytes + PAGE * KV_HEADS * 2 * ROW, dtype=torch.uint8, device="xpu")
    shape, strides = (blocks, PAGE, KV_HEADS, ROW), (block_bytes, 2 * ROW, PAGE * 2 * ROW, 1)
    return buf.as_strided(shape, strides), buf.as_strided(shape, strides, ROW)


def dequantize(cache):
    """The float values [..., HD] of NVFP4 rows [..., ROW] (the scale 0x7F: NaN)."""
    data = cache[..., : HD // 2].long()
    lut = E2M1.to(cache.device)
    vals = torch.stack([lut[data & 15], lut[data >> 4]], -1).flatten(-2)
    scales = cache[..., HD // 2 :].contiguous().view(torch.float8_e4m3fn).float()
    return vals * scales.repeat_interleave(16, -1)


def special_rows(n):
    """BF16 rows [n, KV_HEADS, HD] with groups of 16 at the edges of the rounding."""
    g = n * KV_HEADS * HD // 16
    x = torch.randn(g, 16) * torch.exp2(torch.randint(-20, 14, (g, 1)).float())
    kind = torch.randint(0, 9, (g,))
    # Ties: the scale s (a value of E4M3) times the midpoints of E2M1, and amax = 6 s.
    scales = torch.tensor([0.001953125, 0.0078125, 0.013671875, 0.015625, 0.25, 1.125, 3.0, 448.0])
    s = scales[torch.randint(0, 8, (g,))]
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.5, 6.0])[torch.randint(0, 9, (g, 16))]
    ties = s[:, None] * mids * (torch.randint(0, 2, (g, 16)) * 2 - 1)
    ties[:, 0] = 6 * s
    x[kind == 0] = ties[kind == 0]
    x[kind == 1] = 0.0
    x[kind == 2] = -0.0
    x[kind == 3] *= 1e-7  # subnormal scales
    x[kind == 4] *= 1e4  # clamped at 448
    x[kind == 5, 3] = float("inf")
    x[kind == 6, 5] = float("nan")
    x[kind == 7, 7] = -float("inf")
    x[kind == 8, ::2] = -0.0
    return x.view(n, KV_HEADS, HD).to(torch.bfloat16).to("xpu")


def check_store(block_bytes=0):
    """Bit-identity of the store with upstream's, with skipped slots (-1) and strided rows (a slice of q/k/v)."""
    blocks = 20
    for n in [1, 3, 37, 200]:
        for rows in (special_rows(n), torch.randn(n, KV_HEADS, HD, device="xpu").to(torch.bfloat16)):
            qkv = torch.zeros(n, 3, KV_HEADS, HD, dtype=torch.bfloat16, device="xpu")
            qkv[:, 1] = rows
            qkv[:, 2] = rows.flip(0) * 0.5
            key, value = qkv[:, 1], qkv[:, 2]
            slots = torch.randperm(blocks * PAGE)[:n].long()
            slots[torch.rand(n) < 0.1] = -1
            if block_bytes:
                slots[0] = blocks * PAGE - 1  # the last block, above 2^32 bytes
            slots = slots.to("xpu")
            ref_k, ref_v = new_cache(blocks)
            upstream_store(ref_k, slots, key)
            upstream_store(ref_v, slots, value)
            k, v = new_cache(blocks, block_bytes)
            assert xpu_qsa.store_nvfp4(k, v, slots, key, value)
            ocl.wait()
            bad = (k.cpu() != ref_k.cpu()).sum().item() + (v.cpu() != ref_v.cpu()).sum().item()
            assert bad == 0, f"store: {bad} bytes differ (rows {n})"
            del k, v
    print(f"store: bit-identical{HIGH if block_bytes else ''}")


def kv_rows(n, wide):
    """BF16 K/V rows [n, KV_HEADS, HD]; wide: each group of 16 times 2^-20 to 2^14 (subnormal and clamped scales)."""
    x = torch.randn(n, KV_HEADS, HD // 16, 16)
    if wide:
        x *= torch.exp2(torch.randint(-20, 15, (n, KV_HEADS, HD // 16, 1)).float())
    return x.view(n, KV_HEADS, HD).to(torch.bfloat16).to("xpu")


def case(rows, ctx, ratio, wide=False, block_bytes=0):
    """Random queries, an NVFP4 cache of ctx tokens written by upstream's store, QSA block IDs and positions."""
    pages = (ctx + PAGE - 1) // PAGE
    nb = pages + 5
    k_cache, v_cache = new_cache(nb, block_bytes)
    block_table = torch.randperm(nb, device="xpu")[:pages].to(torch.int32)[None]
    if block_bytes:  # the last block (above 2^32 bytes) among the selected ones
        block_table[0, 0] = nb - 1 if (block_table != nb - 1).all() else block_table[0, 0]
    tok = torch.arange(ctx, device="xpu")
    slots = (block_table[0, tok // PAGE].long() * PAGE + tok % PAGE)
    upstream_store(k_cache, slots, kv_rows(ctx, wide))
    upstream_store(v_cache, slots, kv_rows(ctx, wide))
    q = torch.randn(rows, HEADS, HD, device="xpu").to(torch.bfloat16)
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
    token_to_req = torch.zeros(rows, dtype=torch.int32, device="xpu")
    return q, k_cache, v_cache, blocks, indices, block_table, token_to_req, positions, gate


def check_attention(rows, ctx, ratio=4, wide=False, block_bytes=0):
    """qsa.cl -DNVFP4 against the dequantized reference and upstream's Triton kernel."""
    q, k_cache, v_cache, blocks, indices, block_table, token_to_req, positions, gate = case(rows, ctx, ratio, wide,
                                                                                            block_bytes)
    out = torch.empty_like(q)
    assert xpu_qsa.sparse_paged_attention(q, k_cache, v_cache, blocks, block_table, token_to_req, out,
                                          positions=positions, compress_ratio=ratio, output_gate=gate)
    ocl.wait()
    ref = test_qsa.reference(q, dequantize(k_cache), dequantize(v_cache), indices, block_table, token_to_req)
    ref = (ref * gate.view(q.shape).float().sigmoid()).cpu()
    up = upstream_attn(q, k_cache, v_cache, blocks, block_table, token_to_req, output_gate=gate,
                       positions=positions, compress_ratio=ratio).float().cpu()
    out = out.float().cpu()
    # The norms on the CPU: torch.norm on XPU spent over 10 minutes in the CPU at its first call.
    err = ((out - ref).norm() / ref.norm()).item()
    err_up = ((up - ref).norm() / ref.norm()).item()
    diff = ((out - up).norm() / up.norm()).item()
    name = f"rows {rows} ctx {ctx}{' (wide scales)' if wide else ''}{HIGH if block_bytes else ''}"
    print(f"{name}: rel err {err:.4f} (upstream's Triton {err_up:.4f}), vs Triton {diff:.4f}")
    assert err < 0.01, err
    assert diff < 0.01, diff


def timing(rows):
    """Time qsa.cl (ms per layer) over the same selection with NVFP4, FP8 and BF16 caches, and of the NVFP4 stores."""
    ctx = max(rows, 2048)
    q, k_cache, v_cache, blocks, _, block_table, token_to_req, positions, gate = case(rows, ctx, 4)
    out = torch.empty_like(q)
    kv16 = torch.randn(k_cache.shape[0], KV_HEADS, PAGE, 2 * HD, device="xpu").to(torch.bfloat16)
    caches = {"nvfp4": (k_cache, v_cache), "bf16": kv16.transpose(1, 2).split(HD, dim=-1),
              "fp8": kv16.to(torch.float8_e4m3fn).transpose(1, 2).split(HD, dim=-1)}

    def attn(kind):
        return lambda: xpu_qsa.sparse_paged_attention(q, *caches[kind], blocks, block_table, token_to_req, out,
                                                      positions=positions, compress_ratio=4, output_gate=gate)

    key = torch.randn(rows, KV_HEADS, HD, device="xpu").to(torch.bfloat16)
    slots = torch.arange(rows, device="xpu").long()

    def store():
        xpu_qsa.store_nvfp4(k_cache, v_cache, slots, key, key)

    def store_up():
        upstream_store(k_cache, slots, key)
        upstream_store(v_cache, slots, key)

    base = xpu_qsa.BUILD_OPTIONS
    variants = {"nvfp4": ("nvfp4", base), "fp8": ("fp8", base), "bf16": ("bf16", base)}

    def run(name, fn, n):
        fn()
        ocl.wait()  # also the OpenCL C launches, which torch.xpu.synchronize() does not wait for
        torch.xpu.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        ocl.wait()
        torch.xpu.synchronize()
        return (time.perf_counter() - t) / n

    # Interleaved rounds, as the iGPU's clock falls under a sustained load: the median of each.
    times: dict[str, list[float]] = {v: [] for v in variants}
    for _ in range(5):
        for name, (kind, options) in variants.items():
            xpu_qsa.BUILD_OPTIONS = options
            times[name].append(run(name, attn(kind), 2 if rows > 64 else 30))
    xpu_qsa.BUILD_OPTIONS = base
    for name, ts in times.items():
        print(f"rows {rows}, context {ctx}: attention {name} {sorted(ts)[len(ts) // 2] * 1e3:.3f} ms per layer"
              f" (min {min(ts) * 1e3:.3f})")
    for name, fn in (("store", store), ("upstream's store", store_up)):
        print(f"rows {rows}, context {ctx}: {name} {run(name, fn, 50) * 1e3:.3f} ms per layer")


def main():
    """Check the store and the attention, then time Qwen4-35B-A3B's prefill and decode shapes."""
    torch.manual_seed(0)
    check_store()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--time" not in sys.argv:  # --time: only the timing
        for rows, ctx in [(5, 300), (3, 3001), (1, 3), (2, 2051), (3, 4098), (1, 9000), (64, 2600)]:
            check_attention(rows, ctx)
        for rows, ctx in [(3, 3001), (1, 9000)]:
            check_attention(rows, ctx, wide=True)
        if "--no-high" not in sys.argv:  # needs ~5 GB of free RAM
            check_store(HIGH_BLOCK_BYTES)
            check_attention(3, 300, block_bytes=HIGH_BLOCK_BYTES)
    for rows in [int(a) for a in args] or [2048, 3, 1]:
        timing(rows)
    print("OK")


if __name__ == "__main__":
    main()
