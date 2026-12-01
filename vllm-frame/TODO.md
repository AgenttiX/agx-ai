# TODO: vLLM on the Steam Frame

Open work for this configuration, roughly in order of the expected gain per effort (as of 2026-12-01). The
measurements behind the estimates are in the [README](README.md). Even with the first item, llama.cpp on the GPU
([../llama-cpp-frame](../llama-cpp-frame), 14.6 t/s, 64k tokens of context in 6.4 GiB) will probably stay the better
choice on the Frame.

## Optimizations

The [profile](README.md#profile-of-a-decoding-step-2026-11-30) of 2026-11-30 showed that ~76 % of a decoding step is
reading the int4 weights at the speed the CPU cluster gets from DRAM, and the rest is spread over small items. Done
since: the int8 KV cache ([int8 KV cache](README.md#int8-kv-cache-2026-11-30)) and the GEMMs of prompts on the GPU
([Prompt processing on the GPU](README.md#prompt-processing-on-the-gpu-2026-12-01)).

1. **Speculative decoding** (days, uncertain). Verifying 2-3 drafted tokens costs KleidiAI's GEMVs no more than one
   token (395-402 µs vs 395 µs per 10240 x 2560 matrix from DRAM), so Google's MTP drafter could give a gain like
   llama.cpp's (+22 % on the GPU with MTP 1). vLLM supports it on Arm only with Triton: with `triton-cpu`'s aarch64
   wheel, vLLM switches to its regular model runner, but `triton-cpu` could not compile its vocabulary-wide sampling
   kernels (`_bias_kernel`, `_temperature_kernel`) in reasonable time and memory
   ([Speculative decoding](README.md#speculative-decoding-with-triton-cpu-2026-11-30)). Next steps: PyTorch versions
   of those kernels on the CPU (vLLM's `v1/worker/gpu/sample/`), a `CC` wrapper for GCC's missing CPU detection, the
   Triton compile cache in the image (~45 s per kernel at the first start), and the memory with the drafter (the
   regular runner takes ~0.6 GiB more). Or port the speculative decoding into the standalone runner.
2. **Prompt processing** is now on the GPU for its GEMMs and the attention of the layers without a sliding window
   ([vulkan_gemm](vulkan_gemm/README.md), 2026-12-01): 186-188 t/s for 2048 tokens (llama.cpp on the GPU: 216-228),
   170 t/s at 16k (llama.cpp: 133), 149 t/s at 47k. Left: a faster Q @ K^T shader (~1.4 TOPS vs 2 for the GEMMs), and
   more CPU work during the GPU's: see [vulkan_gemm](vulkan_gemm/README.md#not-tried).

## Smaller open questions

- Prompt speed at depth with a prefill chunk of 512 vs 1024 tokens.
- Why `MADV_COLLAPSE` failed for 3.1 GiB of the 5 GiB of weights and KV cache ([Huge pages](README.md#huge-pages)).
- The vision and audio towers (0.9 GiB in FP16), which did not fit next to the model; the int8 KV cache freed ~0.5 GiB.
- A larger context with the int8 cache (1 GiB: ~110k tokens), if prompts of that size (~35 min) are of any use.
- Propose the FP8 and int8 KV caches of [cpu_attn_quant](cpu_attn_quant/README.md) to vLLM: the FP8 port only
  removes the x86-only restriction, the int8 one adds a kernel; the separate extension would then be unnecessary.

## Maintenance

- Check the first GitHub Actions run of the image after the FP8 extension and the build from the repository root
  (2026-11-29), the int8 KV cache (2026-11-30, `+i8mm`) and the GPU prompts and attention (2026-12-01, the Turnip,
  glslang and libdrm builds, ~15 min more): they were only built locally. Until the new image is pulled,
  [config.yaml](config.yaml)'s `int8_per_token_head` fails with the old one (which ignores `VLLM_FRAME_VK=1`).

## Not planned

- A GEMV kernel closer to the CPU's bandwidth: KleidiAI reads its packed weights (with the scales) at ~37 GB/s, not
  33 GB/s as first counted, and a prototype with software prefetching and a larger share of the rows for the X4 was
  not faster ([A faster GEMV](README.md#a-faster-gemv-2026-11-30)); at most ~15 % of the GEMVs are left to plain
  reads (44 GB/s).
- 16-bit probabilities in the int8 attention (two `USMMLA`s): the kernel's error comes mostly from the int8 queries,
  and prefill was 10-30 % slower ([cpu_attn_quant](cpu_attn_quant/README.md#kernel-measurements)).

- Building vLLM's `cpu_gemm_wna16` for Arm (W4A16 instead of W4A8): it reads the same int4 weights, and decoding is
  bound by reading them ([Profile](README.md#profile-of-a-decoding-step-2026-11-30)).
- The small items of the profile (the attention's custom-op wrappers, the BF16 per-layer model projection, the norms):
  the gated GELU, the largest of them in the profile, gained nothing when split across the threads
  ([Gated GELU](README.md#gated-gelu-split-across-the-threads-2026-11-30)); the profiler inflates small kernels.
- int8 per-layer embeddings with a smaller KV cache (FP8, 0.5 GiB): they did not fit even while loading with a 1 GiB
  BF16 cache, and the int8 embedding alone made no measurable difference ([Embeddings](README.md#embeddings)).
- Dynamic scheduling of the threads (PyTorch and vLLM rebuilt) or several threads per big core, to use the little
  cores too: at most a few percent on prompts, nothing on generation (see
  [Using the little cores too](README.md#using-the-little-cores-too-2026-11-27) and
  [Offloading](README.md#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29)).
- The [vllm-vulkan](https://github.com/ericcurtin/vllm-vulkan) plugin: through vLLM it would offload only unquantized
  layers, one operation at a time, and its native engine does not support E4B or the Adreno's 128 MiB buffer limit
  (see [The vllm-vulkan plugin](README.md#the-vllm-vulkan-plugin-2026-11-29)).
