"""Test and time torch.ops.frame_vk.attention (the attention of prompts on the GPU) against the CPU's int8 kernel.

In the image (the CPU kernel with 5 threads on CPUs 3-7):

podman run --rm --device /dev/dri --group-add keep-groups -v ./vllm-frame/vulkan_gemm:/t:ro --entrypoint taskset \
    vllm-frame -c 3-7 python3 /t/test_frame_vk_attn.py [--speed]

For each case, random keys and values are written into a paged int8 KV cache in Vulkan memory (frame_vk.kv_buffer)
with the CPU's cpu_attn_reshape_and_cache (vllm-frame's cpu_attn_quant), and both kernels attend over it. Their
errors are measured against fp32 attention of the int8-rounded keys and values.
"""

import math
import os
from pathlib import Path
import sys
import time

import torch

import vllm
from vllm import _cpu_ops as ops

os.environ["FRAME_VK_ATTN_MIN_TOKENS"] = "1"  # read by the library at its first use
torch.ops.load_library(str(Path(vllm.__file__).parent / "_C_frame_vk.abi3.so"))
torch.set_num_threads(5)
KV = "int8_per_token_head"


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


def make(head_dim, seq_len, n_kv, block_size, peaked):
    """Random keys and values in a paged int8 cache in Vulkan memory, with the blocks in reverse order."""
    k = torch.randn(seq_len, n_kv, head_dim)
    if peaked:
        k[:: max(1, seq_len // 7)] *= 4
    k = k.bfloat16()
    v = (torch.randn(seq_len, n_kv, head_dim) * 0.5).bfloat16()
    n_blocks = (seq_len + block_size - 1) // block_size + 1
    shape = (n_blocks, n_kv, block_size, 2 * (head_dim + 4))
    cache = torch.ops.frame_vk.kv_buffer(math.prod(shape)).view(shape)
    key_cache, value_cache = cache.view(n_blocks, n_kv, block_size * 2, head_dim + 4).chunk(2, dim=2)
    block_table = torch.arange(n_blocks - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
    pos = torch.arange(seq_len)
    slots = (block_table[0, pos // block_size].long() * block_size + pos % block_size).contiguous()
    ops.cpu_attn_reshape_and_cache(k, v, key_cache, value_cache, slots, "neon", 1.0, 1.0, KV)
    return k, v, key_cache, value_cache, block_table


def kernels(q, key_cache, value_cache, block_table, seq_len, window, cpu_share=0):
    """Functions that run the CPU and the GPU kernel and return their outputs.

    With cpu_share (percent), the GPU computes the first tokens while the CPU computes the last ones, as vLLM does
    with FRAME_VK_ATTN_CPU_SHARE (vllm-cpu.patch).
    """
    q_len, n_heads, head_dim = q.shape
    scale = 1 / math.sqrt(head_dim)
    n_cpu = q_len * cpu_share // 100
    n_gpu = q_len - n_cpu

    def cpu_kernel(rows, end):
        """The CPU kernel for the tokens rows of q, whose last one is at position end - 1."""
        query_start_loc = torch.tensor([0, rows.stop - rows.start], dtype=torch.int32)
        seq_lens = torch.tensor([end], dtype=torch.int32)
        meta = ops.cpu_attn_get_scheduler_metadata(
            1, n_heads, key_cache.shape[1], head_dim, seq_lens, torch.bfloat16, query_start_loc, True, window,
            "neon", False, None, KV,
        )

        def run(out):
            ops.cpu_attention_with_kv_cache(
                q[rows], key_cache, value_cache, out[rows], query_start_loc, seq_lens, scale, True, None, window,
                block_table, 0.0, meta, None, None, 1.0, 1.0, KV,
            )

        return run

    out_cpu, out_gpu = torch.empty_like(q), torch.empty_like(q)
    cpu_all = cpu_kernel(slice(0, q_len), seq_len)
    cpu_part = cpu_kernel(slice(n_gpu, q_len), seq_len) if n_cpu else None
    gpu_query_start_loc = torch.tensor([0, n_gpu], dtype=torch.int32)
    gpu_seq_lens = torch.tensor([seq_len - n_cpu], dtype=torch.int32)

    def cpu():
        cpu_all(out_cpu)
        return out_cpu

    def gpu():
        done = torch.ops.frame_vk.attention(
            q[:n_gpu], key_cache, value_cache, out_gpu[:n_gpu], gpu_query_start_loc, gpu_seq_lens, block_table,
            scale, window, 0.0, True,
        )
        assert done, "not run on the GPU"
        if cpu_part:
            cpu_part(out_gpu)
        torch.ops.frame_vk.attention_wait()
        return out_gpu

    return cpu, gpu


def rel_rms(x, ref):
    """Relative RMS error of x against ref."""
    return ((x.float() - ref).square().mean() / ref.square().mean()).sqrt().item()


def check() -> None:
    """Print the errors of both kernels and fail if the GPU's is much larger than the CPU's."""
    worst = 0.0
    for head_dim in (256, 512):
        for seq_len, q_len, window, peaked in (
            (700, 130, -1, False), (1500, 300, 512, False), (1500, 300, -1, True), (3000, 1024, 512, False),
            (5000, 1024, -1, False), (8000, 200, -1, True),
        ):
            torch.manual_seed(head_dim + seq_len + q_len + window)
            q = (torch.randn(q_len, 8, head_dim) * 2).bfloat16()
            k, v, kc, vc, bt = make(head_dim, seq_len, 2, 128, peaked)
            ref = reference(q, int8_round(k), int8_round(v), seq_len - q_len, window)
            row = f"hd {head_dim} {seq_len:5d} tok {q_len:4d} q win {window:4d} {'peaked' if peaked else 'random'}:"
            for cpu_share in (0, 30):
                cpu, gpu = kernels(q, kc, vc, bt, seq_len, window, cpu_share)
                e_gpu = rel_rms(gpu(), ref)
                worst = max(worst, e_gpu)
                row += f" GPU + {cpu_share} % CPU {e_gpu:.2%},"
            print(f"{row} CPU {rel_rms(cpu(), ref):.2%}", flush=True)
    print(f"worst relative RMS error of the GPU against the int8-rounded reference: {worst:.2%}")
    assert worst < 0.03


def timed(fn, reps=3):
    """Mean time of fn in seconds, after one warm-up call."""
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def speed() -> None:
    """A prompt chunk of 1024 tokens of Gemma 4 E4B: 8 query heads, 2 KV heads, block size 128."""
    for head_dim, seq_len, window in ((256, 3072, 512), (512, 2048, -1), (512, 16384, -1), (512, 47104, -1)):
        q = torch.randn(1024, 8, head_dim).bfloat16()
        _, _, kc, vc, bt = make(head_dim, seq_len, 2, 128, False)
        row = f"head size {head_dim}, 1024 tokens at {seq_len}, window {window}:"
        for cpu_share in (0, 20, 30, 40):
            cpu, gpu = kernels(q, kc, vc, bt, seq_len, window, cpu_share)
            row += f" GPU + {cpu_share} % CPU {timed(gpu) * 1e3:.1f} ms,"
        print(f"{row} CPU {timed(cpu) * 1e3:.1f} ms", flush=True)


if __name__ == "__main__":
    if "--speed" in sys.argv:
        speed()
    else:
        check()
