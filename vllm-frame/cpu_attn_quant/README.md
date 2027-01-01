# FP8 and int8 KV caches for vLLM's CPU attention on Arm

vLLM v0.36.0 supports an FP8 KV cache (`--kv-cache-dtype fp8`, `fp8_e4m3`, `fp8_e5m2`) on the CPU only on x86 with
AVX-512 or AMX, and an int8 KV cache with a scale per token and head (`int8_per_token_head`) only in its Triton
attention backend. This directory adds both for Arm CPUs with BF16 (Armv8.6+, e.g. the Steam Frame's Snapdragon 8
Gen 3; int8 also needs I8MM), as a separate PyTorch extension, `vllm/_C_cpu_attn_quant.abi3.so`, built in the image
of [../Dockerfile](../Dockerfile), so that vLLM itself need not be rebuilt. FP8 was written and measured on
2026-11-29 ([results](../changelog.md#fp8-kv-cache-2026-11-29)), int8 on 2026-11-30
([results](../changelog.md#int8-kv-cache-2026-11-30)).

## FP8

- [cpu-attn-fp8-neon.patch](cpu-attn-fp8-neon.patch): the changes to vLLM's `csrc/cpu`:
  - `cpu_attn_neon_bfmmla.hpp`: the BFMMLA attention kernel, which vLLM uses for BF16 on Arm, with an FP8 KV cache.
    The keys and values are stored as FP8 in the same tile layouts and decoded to BF16 as they are loaded (a shift
    and an add that rebiases the exponent, so the values are exact; FP8 subnormals become zero, as in vLLM's x86
    decoders for AMX). The per-tensor K scale goes into the queries, the V scale into the output.
  - `cpu_attn_neon.hpp`: the NEON FMLA kernel (FP16 and FP32 models) with an FP8 KV cache, decoded to FP32.
  - `cpu_types_arm.hpp`: the FP8 decoders of `BF16Vec32` for the portable `VEC` kernel, which were stubs on Arm.
  - `generate_cpu_attn_dispatch.py`, `cpu_attn.cpp`: the FP8 kernels instantiated and allowed on Arm.
- [test_cpu_attn_fp8.py](test_cpu_attn_fp8.py): checks the kernels against FP32 attention of the FP8-rounded keys
  and values (decode and prefill, sliding windows, GQA, blocks out of order, head sizes 256 and 512).

## int8

- [cpu-attn-int8-neon.patch](cpu-attn-int8-neon.patch) (applied after the FP8 patch):
  - `cpu_attn_neon_int8.hpp`: the attention kernel for BF16 models with an int8 KV cache, a scale per token and head
    (absmax / 127), as designed in [../INT8_ATTENTION.md](../INT8_ATTENTION.md):
    - Q@K^T with the int8 matrix multiply-accumulate (`SMMLA`, 2x8 by 8x2 int8 tiles into int32): the queries are
      quantized to int8 per query token and head, and the int32 logits are multiplied by the scales of the query and
      of the key.
    - P@V with `USMMLA`: the probabilities times the V scales of their tokens are quantized to uint8 per row and KV
      block (scale max / 255). The softmax normalizer is computed from the unquantized probabilities.
    - The cache of a block and KV head is made of groups of 16 tokens, each with its int8 keys or values in the
      operand layouts of the two instructions and the 16 fp32 scales: the same page size as vLLM's
      `int8_per_token_head` in the Triton backend (`head_size` bytes and an fp32 scale per token, head and K/V).
  - `generate_cpu_attn_dispatch.py`, `cpu_attn.cpp`, `cpu_attn_neon.hpp`: the int8 kernel instantiated for NEON with
    I8MM (`kv_cache_dtype` index 3).
- [test_cpu_attn_int8.py](test_cpu_attn_int8.py): checks the kernel against FP32 attention of the int8-rounded
  keys and values (the same cases as the FP8 test, plus peaked attention with a long tail), and times it (`--speed`).

## Both

- [bindings.cpp](bindings.cpp): registers the attention ops as `torch.ops._C_cpu_attn_quant.*`.
- [build.sh](build.sh): applies both patches to vLLM's source and compiles `cpu_attn.cpp` and `utils.cpp` into
  `vllm/_C_cpu_attn_quant.abi3.so` (~4 min).

[../vllm-cpu.patch](../vllm-cpu.patch) routes the attention ops of an FP8 or int8 KV cache on Arm to this extension
(`vllm/_cpu_ops.py`), allows them for the CPU attention backend on Arm, selects the NEON ISA for them, and sets the
page size of `int8_per_token_head` (`customize_spec` in `vllm/v1/attention/backends/cpu_attn.py`).

## Kernel measurements

Decode attention of one query token (8 query heads, 2 KV heads, head size 512, block size 128, KV split on, 5 big
cores of the Snapdragon 8 Gen 3), time per call:

| Context | BF16 (BFMMLA) | FP8 E4M3 (BFMMLA) | FP8 E5M2 (BFMMLA) | E4M3 with the FMLA kernel | E4M3 with the VEC kernel |
|---|---|---|---|---|---|
| 6.4k tokens | 1.03 ms | 0.85 ms | 1.01 ms | 1.38-1.65 ms | 3.7 ms |
| 16k tokens | 2.20 ms | 2.07 ms | 2.10 ms | 3.6-3.9 ms | 9.0 ms |
| 47k tokens | 6.24 ms | 5.93 ms | 6.20 ms | 10.0-11.0 ms | 26.0 ms (no KV split) |

FP8 in the BFMMLA kernel is as fast as BF16 although it reads half the bytes: BF16 reads the 192 MB of K and V
at 47k tokens at ~31 GB/s, about what the big cores get from DRAM (see the
[profile](../changelog.md#profile-of-a-decoding-step-2026-11-30)), while FP8 is limited by decoding its values to BF16
(this table of 2026-11-29 first read it as computation-bound for both). The first version, which decoded FP8 to FP32
for the portable `VEC` kernel, was 3-4x slower. The relative RMS error of the output against the FP8-rounded
reference is 0.53 % for E4M3 (the flushed subnormals and the BF16 queries) and 0.37 % for E5M2, about that of the
BF16 kernel against BF16 (0.38 %).

The int8 kernel (2026-11-30, `test_cpu_attn_int8.py --speed`, the same setup; another run of BF16 and FP8):

| | BF16 (BFMMLA) | FP8 E4M3 (BFMMLA) | int8 (SMMLA, USMMLA) |
|---|---|---|---|
| Decode, 6.4k tokens | 0.58 ms | 0.80 ms | 0.24 ms |
| Decode, 16k tokens | 2.08 ms | 2.04 ms | 0.94 ms |
| Decode, 47k tokens | 6.14 ms | 5.84 ms | 3.24 ms |
| Prefill chunk of 1024 tokens at 2k | 32.9 ms | 104.0 ms | 25.0 ms |
| Prefill chunk of 1024 tokens at 16k | 410 ms | 1094 ms | 277 ms |

int8 decodes at ~30 GB/s of KV cache, so at the DRAM's speed with half the bytes of BF16, and prefills 1.3-1.5x as
fast as BF16 (the int8 products do twice the multiply-adds of BFMMLA per instruction, with nothing to decode).

The relative RMS error of the output against FP32 attention of the original (BF16) keys and values, for head sizes
256 and 512, 700-8000 tokens of context, 1-300 queries, with and without a sliding window: BF16 0.16-0.49 %, FP8 E4M3
5.1-6.9 %, int8 1.5-2.7 %. Of the int8 error, 0.7-1.8 % is the kernel's own (against the int8-rounded keys and
values), mostly from the int8 queries: probabilities with 16 bits (two USMMLAs, a high and a low byte) lowered it only
from 0.7-1.8 % to 0.7-1.7 %, and made prefill 10-30 % slower, so they were not kept.

## Upstream

The patches are written against vLLM v0.36.0 (which moved its NEON files to `csrc/cpu/neon/`; the added kernels are
the same as with v0.34.0) and could be proposed to vLLM: the FP8 one only removes the x86-only restriction of the FP8
KV cache, the int8 one adds a kernel next to the others. The Python side would then be the changes of `cpu_attn.py`
without the separate extension.
