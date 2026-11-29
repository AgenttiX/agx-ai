# FP8 KV cache for vLLM's CPU attention on Arm

vLLM v0.34.0 supports an FP8 KV cache (`--kv-cache-dtype fp8`, `fp8_e4m3`, `fp8_e5m2`) on the CPU only on x86 with
AVX-512 or AMX. This directory adds it for Arm CPUs with BF16 (Armv8.6+, e.g. the Steam Frame's Snapdragon 8 Gen 3),
as a separate PyTorch extension built in the image of [../Dockerfile](../Dockerfile), so that vLLM itself need not be
rebuilt. Written and measured on 2026-11-29; see [../README.md](../README.md#fp8-kv-cache-2026-11-29) for the results.

- [cpu-attn-fp8-neon.patch](cpu-attn-fp8-neon.patch): the changes to vLLM's `csrc/cpu`:
  - `cpu_attn_neon_bfmmla.hpp`: the BFMMLA attention kernel, which vLLM uses for BF16 on Arm, with an FP8 KV cache.
    The keys and values are stored as FP8 in the same tile layouts and decoded to BF16 as they are loaded (a shift
    and an add that rebiases the exponent, so the values are exact; FP8 subnormals become zero, as in vLLM's x86
    decoders for AMX). The per-tensor K scale goes into the queries, the V scale into the output.
  - `cpu_attn_neon.hpp`: the NEON FMLA kernel (FP16 and FP32 models) with an FP8 KV cache, decoded to FP32.
  - `cpu_types_arm.hpp`: the FP8 decoders of `BF16Vec32` for the portable `VEC` kernel, which were stubs on Arm.
  - `generate_cpu_attn_dispatch.py`, `cpu_attn.cpp`: the FP8 kernels instantiated and allowed on Arm.
- [bindings.cpp](bindings.cpp): registers the attention ops as `torch.ops._C_cpu_attn_fp8.*`.
- [build.sh](build.sh): applies the patch to vLLM's source and compiles `cpu_attn.cpp` and `utils.cpp` into
  `vllm/_C_cpu_attn_fp8.abi3.so` (~2 min).
- [test_cpu_attn_fp8.py](test_cpu_attn_fp8.py): checks the kernels against FP32 attention of the FP8-rounded keys
  and values (decode and prefill, sliding windows, GQA, blocks out of order, head sizes 256 and 512).

[../vllm-cpu.patch](../vllm-cpu.patch) routes the attention ops of an FP8 KV cache on Arm to this extension
(`vllm/_cpu_ops.py`), allows FP8 for the CPU attention backend on Arm, and selects the NEON ISA for it
(`vllm/v1/attention/backends/cpu_attn.py`).

## Kernel measurements

Decode attention of one query token (8 query heads, 2 KV heads, head size 512, block size 128, KV split on, 5 big
cores of the Snapdragon 8 Gen 3), time per call:

| Context | BF16 (BFMMLA) | FP8 E4M3 (BFMMLA) | FP8 E5M2 (BFMMLA) | E4M3 with the FMLA kernel | E4M3 with the VEC kernel |
|---|---|---|---|---|---|
| 6.4k tokens | 1.03 ms | 0.85 ms | 1.01 ms | 1.38-1.65 ms | 3.7 ms |
| 16k tokens | 2.20 ms | 2.07 ms | 2.10 ms | 3.6-3.9 ms | 9.0 ms |
| 47k tokens | 6.24 ms | 5.93 ms | 6.20 ms | 10.0-11.0 ms | 26.0 ms (no KV split) |

The attention is limited by the computation, not by reading the KV cache: FP8 in the BFMMLA kernel is as fast as
BF16 (halving the bytes does not make it faster), and the first version, which decoded FP8 to FP32 for the portable
`VEC` kernel, was 3-4x slower. The relative RMS error of the output against the FP8-rounded reference is 0.53 % for
E4M3 (the flushed subnormals and the BF16 queries) and 0.37 % for E5M2, about that of the BF16 kernel against BF16
(0.38 %).

## Upstream

The patch is written against vLLM v0.34.0 and could be proposed to vLLM: it only removes the x86-only restriction
of the FP8 KV cache. The Python side would then be the two changes of `cpu_attn.py` without the separate extension.
