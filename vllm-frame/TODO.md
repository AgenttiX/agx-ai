# TODO: vLLM on the Steam Frame

Open work for this configuration, roughly in order of the expected gain per effort (as of 2026-11-30). The
measurements behind the estimates are in the [README](README.md). Even with the first item, llama.cpp on the GPU
([../llama-cpp-frame](../llama-cpp-frame), 14.6 t/s, 64k tokens of context in 6.4 GiB) will probably stay the better
choice on the Frame.

## Optimizations

The [profile](README.md#profile-of-a-decoding-step-2026-11-30) of 2026-11-30 showed that ~76 % of a decoding step is
reading the int4 weights at the speed the CPU cluster gets from DRAM, and the rest is spread over small items.

1. **Speculative decoding** (days, uncertain). Verifying 2-3 drafted tokens costs KleidiAI's GEMVs no more than one
   token (395-402 µs vs 395 µs per 10240 x 2560 matrix from DRAM), so Google's MTP drafter could give a gain like
   llama.cpp's (+22 % on the GPU with MTP 1). vLLM supports it on Arm only with Triton: with `triton-cpu`'s aarch64
   wheel, vLLM switches to its regular model runner, but `triton-cpu` could not compile its vocabulary-wide sampling
   kernels (`_bias_kernel`, `_temperature_kernel`) in reasonable time and memory
   ([Speculative decoding](README.md#speculative-decoding-with-triton-cpu-2026-11-30)). Next steps: PyTorch versions
   of those kernels on the CPU (vLLM's `v1/worker/gpu/sample/`), a `CC` wrapper for GCC's missing CPU detection, the
   Triton compile cache in the image (~45 s per kernel at the first start), and the memory with the drafter (the
   regular runner takes ~0.6 GiB more). Or port the speculative decoding into the standalone runner.
2. **A GEMV kernel closer to the CPU's bandwidth** (days, uncertain): KleidiAI's kernel reads 33 GB/s from DRAM, plain
   reads reach 44 GB/s, so at most ~25 % of the GEMVs (~17 ms of ~90 ms per step), e.g. with software prefetching
   and a split of the rows that gives the X4 a larger share than the A720s.
3. **An int8 KV cache with a scale per token and head** (several days): the design is in
   [INT8_ATTENTION.md](INT8_ATTENTION.md). It would help only at long contexts (the attention is ~40 % of a token at
   47.5k tokens) and halve the KV memory, like FP8 but with less quality loss.
4. **Prompt processing** (68 t/s vs llama.cpp's 132 t/s on the GPU at 16k tokens): without a GPU backend for vLLM
   there is no large gain left; the prefill chunk is already tuned. Offloading the linear layers of a prompt chunk to
   Vulkan GEMMs could make prompts ~2-3x faster, but that is most of a Vulkan backend for vLLM.

## Smaller open questions

- Prompt speed at depth with a prefill chunk of 512 vs 1024 tokens.
- Why `MADV_COLLAPSE` failed for 3.1 GiB of the 5 GiB of weights and KV cache ([Huge pages](README.md#huge-pages)).
- The vision and audio towers (0.9 GiB in FP16), which would not fit next to the model as the memory is now.
- Propose the FP8 KV cache port of [cpu_attn_fp8](cpu_attn_fp8/README.md) to vLLM: it only removes the x86-only
  restriction, and the separate extension would then be unnecessary.

## Maintenance

- Check the first GitHub Actions run of the image after the FP8 extension and the build from the repository root
  (2026-11-29): both were only built locally.

## Not planned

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
