"""Checks the int8 KV cache of the CPU attention on Arm (vllm/_C_cpu_attn_quant.abi3.so) against a PyTorch reference.

Run in the image of ../Dockerfile:
    podman run --rm -v $PWD:/w:ro --entrypoint python3 vllm-frame /w/test_cpu_attn_int8.py [--speed]
For each case, it writes random keys and values into a paged KV cache with cpu_attn_reshape_and_cache and runs
cpu_attention_with_kv_cache. The error of the kernel itself (int8 queries, uint8 probabilities) is measured against fp32
attention of the int8-rounded keys and values, and the total error against fp32 attention of the original ones, next
to that of the BF16 and FP8 E4M3 caches. --speed times the decode and prefill attention instead.
"""

import math
import sys
import time

import torch

from vllm import _cpu_ops as ops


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


def int8_round(x):
    """X rounded as the int8 cache stores it: a scale per token and head of absmax / 127."""
    s = x.float().abs().amax(-1, keepdim=True) / 127
    return (x.float() / s).round().clamp(-127, 127) * s


def make(kv_dtype, head_dim, seq_len, n_kv, block_size, peaked):
    """Random keys and values in a paged cache with the blocks in reverse order."""
    k = torch.randn(seq_len, n_kv, head_dim)
    if peaked:
        # A few keys aligned with the queries, so that the attention is peaked with a long tail
        k[:: max(1, seq_len // 7)] *= 4
    k = k.bfloat16()
    v = (torch.randn(seq_len, n_kv, head_dim) * 0.5).bfloat16()
    n_blocks = (seq_len + block_size - 1) // block_size + 1
    if kv_dtype == "int8_per_token_head":
        cache = torch.zeros(n_blocks, n_kv, block_size, 2 * (head_dim + 4), dtype=torch.int8)
        width = head_dim + 4
    else:
        cache = torch.zeros(n_blocks, n_kv, block_size, 2 * head_dim,
                            dtype=torch.uint8 if kv_dtype.startswith("fp8") else torch.bfloat16)
        width = head_dim
    key_cache, value_cache = cache.view(n_blocks, n_kv, block_size * 2, width).chunk(2, dim=2)
    block_table = torch.arange(n_blocks - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    pos = torch.arange(seq_len)
    slots = (block_table[0, pos // block_size].long() * block_size + pos % block_size).contiguous()
    ops.cpu_attn_reshape_and_cache(k, v, key_cache, value_cache, slots, "neon", 1.0, 1.0, kv_dtype)
    return k, v, key_cache, value_cache, block_table


def attend(kv_dtype, q, key_cache, value_cache, block_table, seq_len, window, split=False):
    """The kernel's output and a function that reruns it."""
    q_len, n_heads, head_dim = q.shape
    query_start_loc = torch.tensor([0, q_len], dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], dtype=torch.int32)
    meta = ops.cpu_attn_get_scheduler_metadata(
        1, n_heads, key_cache.shape[1], head_dim, seq_lens, torch.bfloat16, query_start_loc, True, window, "neon",
        split, None, kv_dtype,
    )
    out = torch.empty_like(q)

    def run():
        ops.cpu_attention_with_kv_cache(
            q, key_cache, value_cache, out, query_start_loc, seq_lens, 1 / math.sqrt(head_dim), True, None, window,
            block_table, 0.0, meta, None, None, 1.0, 1.0, kv_dtype,
        )
        return out

    return run(), run


def rel_rms(x, ref):
    """Relative RMS error of x against ref."""
    return ((x.float() - ref).square().mean() / ref.square().mean()).sqrt().item()


def check() -> None:
    """Print the errors of the int8 kernel and fail if its own error is too large.

    Its own error is against fp32 attention of the int8-rounded cache, the total one against the original cache, with
    BF16 and FP8 E4M3 for comparison.
    """
    worst = 0.0
    for head_dim in (256, 512):
        for seq_len, q_len, window, peaked in (
            (700, 1, -1, False), (700, 1, 512, False), (3000, 1, -1, False), (3000, 1, -1, True),
            (1500, 300, -1, False), (1500, 300, 512, False), (1500, 7, -1, True), (8000, 1, -1, True),
        ):
            torch.manual_seed(head_dim + seq_len + q_len + window)
            row = f"hd {head_dim} {seq_len:5d} tok {q_len:3d} q win {window:4d} {'peaked' if peaked else 'random'}:"
            q = (torch.randn(q_len, 8, head_dim) * 2).bfloat16()
            for kv_dtype in ("auto", "fp8_e4m3", "int8_per_token_head"):
                torch.manual_seed(1)
                k, v, kc, vc, bt = make(kv_dtype, head_dim, seq_len, 2, 128, peaked)
                out, _ = attend(kv_dtype, q, kc, vc, bt, seq_len, window)
                ref = reference(q, k, v, seq_len - q_len, window)
                total = rel_rms(out, ref)
                if kv_dtype == "int8_per_token_head":
                    own = rel_rms(out, reference(q, int8_round(k), int8_round(v), seq_len - q_len, window))
                    worst = max(worst, own)
                    row += f"  int8 {total:.2%} (own {own:.2%})"
                else:
                    row += f"  {kv_dtype} {total:.2%}"
            print(row, flush=True)
    print(f"worst relative RMS error of int8 against the int8-rounded reference: {worst:.2%}")
    assert worst < 0.02


def speed() -> None:
    """Decode attention of one token, 8 query heads, 2 KV heads, head size 512, block size 128, KV split on."""
    for seq_len in (6400, 16000, 47000):
        row = f"{seq_len} tokens:"
        q = torch.randn(1, 8, 512).bfloat16()
        for kv_dtype in ("auto", "fp8_e4m3", "int8_per_token_head"):
            _, _, kc, vc, bt = make(kv_dtype, 512, seq_len, 2, 128, False)
            _, run = attend(kv_dtype, q, kc, vc, bt, seq_len, -1, split=True)
            for _ in range(3):
                run()
            t = time.perf_counter()
            for _ in range(30):
                run()
            row += f"  {kv_dtype} {(time.perf_counter() - t) / 30 * 1e3:.2f} ms"
        print(row, flush=True)
    # Prefill: a chunk of 1024 query tokens at the end of the context
    for seq_len in (2048, 16000):
        row = f"prefill 1024 at {seq_len}:"
        q = torch.randn(1024, 8, 512).bfloat16()
        for kv_dtype in ("auto", "fp8_e4m3", "int8_per_token_head"):
            _, _, kc, vc, bt = make(kv_dtype, 512, seq_len, 2, 128, False)
            _, run = attend(kv_dtype, q, kc, vc, bt, seq_len, -1)
            run()
            t = time.perf_counter()
            for _ in range(3):
                run()
            row += f"  {kv_dtype} {(time.perf_counter() - t) / 3 * 1e3:.1f} ms"
        print(row, flush=True)


if __name__ == "__main__":
    if "--speed" in sys.argv:
        speed()
    else:
        check()
