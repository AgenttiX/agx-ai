# TODO: vLLM on the Steam Frame

Open work for this configuration, roughly in order of the expected gain per effort (as of 2026-11-29). The
measurements behind the estimates are in the [README](README.md). Even with the first two items, llama.cpp on the GPU
([../llama-cpp-frame](../llama-cpp-frame), 14.6 t/s, 64k tokens of context in 6.4 GiB) will probably stay the better
choice on the Frame.

## Optimizations

1. **Profile a decode step** (a few hours). At 10.4 t/s a token takes ~96 ms, but reading the ~2.6 GB of int4
   weights at the measured ~67 GB/s takes only ~39 ms. The rest is the attention, the operations between the matrix
   multiplications and the engine's per-step work (see
   [Offloading](README.md#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29)). A torch profile
   (`--profiler-config`) would show which. Small operations repeated in each of the 42 layers (the norms, the gating
   of the per-layer embeddings, the int8 quantization of the activations, each an OpenMP region with a barrier
   across 5 threads) may be fusable. The cheapest way to find a real gain, and it decides whether the next items are
   worth doing.
2. **Speculative decoding without Triton** (days, uncertain). The CPU model runner refuses MTP ("The CPU model runner
   without Triton does not yet support: speculative decoding") because its helper kernels (the input preparation of
   the drafter and the rejection sampler) are written in Triton. With PyTorch versions of them, Google's 0.16 GB
   drafter `google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant` could run, as in llama.cpp, which generates
   14.6 t/s on the GPU with MTP 1. Decoding is bound by the memory and the per-step overhead, so verifying 2 tokens
   should cost little more than generating 1: maybe +30-50 % in generation, the largest potential gain, and the most
   work. Alternatively Triton for the CPU (`triton-cpu`), which would also enable Triton's attention.
3. **An int8 KV cache with a scale per token and head** (several days): the design is in
   [INT8_ATTENTION.md](INT8_ATTENTION.md). It would help only at long contexts (the attention is ~40 % of a token at
   47.5k tokens) and halve the KV memory, like FP8 but with less quality loss.
4. **Building vLLM's `cpu_gemm_wna16` for Arm** (a day or two): int4 weights with 16-bit activations instead of
   quantizing the activations to int8. Probably a small speed gain, perhaps slightly better quality, and one more
   kernel to maintain.
5. **Prompt processing** (68 t/s vs llama.cpp's 132 t/s on the GPU at 16k tokens): without a GPU backend for vLLM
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

- int8 per-layer embeddings with a smaller KV cache (FP8, 0.5 GiB): they did not fit even while loading with a 1 GiB
  BF16 cache, and the int8 embedding alone made no measurable difference ([Embeddings](README.md#embeddings)).
- Dynamic scheduling of the threads (PyTorch and vLLM rebuilt) or several threads per big core, to use the little
  cores too: at most a few percent on prompts, nothing on generation (see
  [Using the little cores too](README.md#using-the-little-cores-too-2026-11-27) and
  [Offloading](README.md#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29)).
- The [vllm-vulkan](https://github.com/ericcurtin/vllm-vulkan) plugin: through vLLM it would offload only unquantized
  layers, one operation at a time, and its native engine does not support E4B or the Adreno's 128 MiB buffer limit
  (see [The vllm-vulkan plugin](README.md#the-vllm-vulkan-plugin-2026-11-29)).
