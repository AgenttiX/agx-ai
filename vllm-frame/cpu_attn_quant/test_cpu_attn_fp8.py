"""Checks the FP8 KV cache of the CPU attention on Arm (vllm/_C_cpu_attn_fp8.abi3.so) against a PyTorch reference.

Run in the image of ../Dockerfile: podman run --rm -v $PWD:/w:ro --entrypoint python3 vllm-frame /w/test_cpu_attn_fp8.py
For each case, it writes random keys and values into a paged KV cache with cpu_attn_reshape_and_cache and runs
cpu_attention_with_kv_cache. The reference is fp32 attention with the keys and values rounded to the same FP8 type,
so that the difference shows errors of the kernel rather than of FP8. The BF16 cache with vLLM's own NEON kernel is
the baseline for the error of FP8.
"""

import math

import torch

from vllm import _cpu_ops as ops

FP8_TYPES = {"fp8_e4m3": torch.float8_e4m3fn, "fp8_e5m2": torch.float8_e5m2}


def reference(q, k, v, q_start, window):
    """Causal attention in fp32 for the query positions q_start..q_start + len(q) - 1, with GQA."""
    n_heads, n_kv = q.shape[1], k.shape[1]
    k = k.float().repeat_interleave(n_heads // n_kv, dim=1)
    v = v.float().repeat_interleave(n_heads // n_kv, dim=1)
    logits = torch.einsum("qhd,khd->hqk", q.float(), k) / math.sqrt(q.shape[-1])
    pos_q = torch.arange(q.shape[0]).unsqueeze(1) + q_start
    pos_k = torch.arange(k.shape[0]).unsqueeze(0)
    mask = pos_k > pos_q
    if window > 0:
        mask |= pos_k <= pos_q - window
    logits.masked_fill_(mask, -float("inf"))
    return torch.einsum("hqk,khd->qhd", logits.softmax(-1), v)


def run(kv_dtype, isa, head_dim, seq_len, q_len, window, block_size=128, n_heads=8, n_kv=2):
    """Max abs error and relative RMS error of the kernel's output against the reference."""
    torch.manual_seed(head_dim + seq_len + q_len + window)
    k = torch.randn(seq_len, n_kv, head_dim).bfloat16()
    v = (torch.randn(seq_len, n_kv, head_dim) * 0.5).bfloat16()
    q = (torch.randn(q_len, n_heads, head_dim) * 2).bfloat16()
    n_blocks = (seq_len + block_size - 1) // block_size + 1
    fp8 = kv_dtype != "auto"
    cache = torch.zeros(n_blocks, n_kv, block_size, 2 * head_dim, dtype=torch.uint8 if fp8 else torch.bfloat16)
    key_cache, value_cache = cache.view(n_blocks, n_kv, block_size * 2, head_dim).chunk(2, dim=2)
    # Blocks in reverse order, to check the block table
    block_table = torch.arange(n_blocks - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    pos = torch.arange(seq_len)
    slots = (block_table[0, pos // block_size].long() * block_size + pos % block_size).contiguous()
    ops.cpu_attn_reshape_and_cache(k, v, key_cache, value_cache, slots, isa, 1.0, 1.0, kv_dtype)

    query_start_loc = torch.tensor([0, q_len], dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    meta = ops.cpu_attn_get_scheduler_metadata(
        1, n_heads, n_kv, head_dim, seq_lens, torch.bfloat16, query_start_loc, True, window, isa, False, None,
        kv_dtype,
    )
    out = torch.empty_like(q)
    ops.cpu_attention_with_kv_cache(
        q, key_cache, value_cache, out, query_start_loc, seq_lens, 1 / math.sqrt(head_dim), True, None, window,
        block_table, 0.0, meta, None, None, 1.0, 1.0, kv_dtype,
    )
    if fp8:
        k, v = k.to(FP8_TYPES[kv_dtype]), v.to(FP8_TYPES[kv_dtype])
    ref = reference(q, k, v, seq_len - q_len, window)
    err = out.float() - ref
    return err.abs().max().item(), (err.square().mean() / ref.square().mean()).sqrt().item()


def main() -> None:
    """Run the cases and fail if the FP8 kernel does not match its reference."""
    worst = 0.0
    for head_dim in (256, 512):
        for seq_len, q_len, window in ((700, 1, -1), (700, 1, 512), (3000, 1, -1), (1500, 300, -1), (1500, 300, 512)):
            row = f"head_dim {head_dim}, {seq_len} tokens, {q_len} queries, window {window}:"
            for kv_dtype, isa in (("auto", "neon"), ("fp8_e4m3", "neon"), ("fp8_e5m2", "neon")):
                max_err, rel = run(kv_dtype, isa, head_dim, seq_len, q_len, window)
                row += f"  {kv_dtype} {max_err:.4f} ({rel:.2%})"
                if kv_dtype != "auto":
                    worst = max(worst, rel)
            print(row, flush=True)
    print(f"worst relative RMS error of FP8 against its reference: {worst:.2%}")
    # The output is BF16 (0.4 % relative rounding), plus the error of the softmax and of the accumulation
    assert worst < 0.01


if __name__ == "__main__":
    main()
