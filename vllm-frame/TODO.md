# TODO: vLLM on the Steam Frame

Open work for this configuration, roughly in order of the expected gain per effort (as of 2026-12-02). The
measurements behind the estimates are in the [README](README.md). With MTP, vLLM generates faster than llama.cpp on the
GPU ([../llama-cpp-frame](../llama-cpp-frame), chat 14.1 t/s), but llama.cpp needs ~2 GiB less memory for a larger
context (64k tokens and the vision and audio encoder in 6.4 GiB).

## Optimizations

The [profile](README.md#profile-of-a-decoding-step-2026-11-30) of 2026-11-30 showed that ~76 % of a decoding step is
reading the int4 weights at the speed the CPU cluster gets from DRAM. Done since: the int8 KV cache, the GEMMs and
attention of prompts on the GPU, and speculative decoding with the MTP drafter
([MTP](README.md#speculative-decoding-with-the-mtp-drafter-2026-12-01)), which made chat 66 % faster.

1. **3 drafted tokens** (minutes): edits 20 % faster, chat the same, ~0.23 GiB more memory. The Python processes
   use 1.3 GiB less since 2026-12-02 ([Memory](README.md#memory-of-the-python-processes-2026-12-02)), so this may
   now fit next to SteamVR.
2. **The rest of a speculative step** (hours, ~10 %): of 124.5 ms per step with 2 drafted tokens, the lm_head over
   3 rows and the sampling take 16.4 ms and the two draft steps 8.3 ms, ~3.5 ms of it in the drafter's centroid
   top-k and Python overhead.
3. **Prompt processing** (days, uncertain): 321 t/s for 2048 tokens with fast prefill since 2026-12-02 (llama.cpp on
   the GPU: 216-228). The GEMMs reach 2.0-2.3 TOPS; the remaining ~35 % of a chunk on the CPU could only overlap with
   the GPU through a pipelined forward pass over two halves of the chunk. See
   [vulkan_gemm](vulkan_gemm/README.md#not-tried). 2048-token chunks were 6-7 % faster than 1024 for E2B with fast
   prefill; for E4B, 2048 was slower before fast prefill, and not retested since (it costs KV tokens).

## Smaller open questions

- The towers in less memory (on since 2026-12-02, 0.9 GiB in BF16; ~1.1 GiB of `MemAvailable` left during a
  47k-token prompt): vLLM has no int8 linear kernel for the Arm CPU (as for the lm_head), and W4A8 like the language
  model would need a quality check of the towers; a server without the audio tower (0.58 GiB) would need `limit-mm-per-prompt` with
  `audio: 0` (not tested whether vLLM then skips loading it).
- Video: a small moving object (120 px of 640) was not tracked at 70 tokens per frame; more tokens per frame would
  need a change to vLLM's Gemma 4 processor (`_VIDEO_MAX_SOFT_TOKENS`).
- Long prompts were 5-7 % slower with the towers in one hot run (86-93 °C, 1.9 GiB of the engine core in swap); not
  repeated.
- A larger context with the int8 cache (1 GiB: ~110k tokens): does not fit with the towers; without them, ~1.5 GiB
  of `MemAvailable` would be left with MTP.
- The API server in the engine core process too (one process, ~0.3-0.4 GiB less): it made generation 25 % slower on
  2026-11-27, presumably through the GIL; free-threaded Python uses more memory than that would save.
- Why the API server was ~0.4 GiB larger with MTP on 2026-12-01: in a stub API server, the speculative configuration
  made no difference at startup, and those numbers left out the swapped memory, so probably a measurement artifact.
- Propose the FP8 and int8 KV caches of [cpu_attn_quant](cpu_attn_quant/README.md) to vLLM: the FP8 port only
  removes the x86-only restriction, the int8 one adds a kernel; the separate extension would then be unnecessary.
  Likewise the MTP support of the standalone CPU runner.
- E2B ([config-gemma-4-e2b-qat.yaml](config-gemma-4-e2b-qat.yaml)): int4 per-layer embeddings leave 1.1-1.4 GiB more
  memory at a KL divergence of twice the noise floor (one comparison); a second noise-floor run and a few more
  retrieval depths would tell whether that loss matters. 3 drafted tokens: edits +19 %, generation at 16k -8 %
  (one run each).

## Maintenance

- Check the first GitHub Actions run of the image after the FP8 extension and the build from the repository root
  (2026-11-29), the int8 KV cache (2026-11-30, `+i8mm`) and the GPU prompts and attention (2026-12-01, the Turnip,
  glslang and libdrm builds, ~15 min more), MTP (2026-12-01) and the memory changes (2026-12-02): they were only
  built locally, and fast prefill with MTP (2026-12-02) was tested with the patched `config/vllm.py` mounted into the
  local image. Until the new image is pulled, [config.yaml](config.yaml)'s `int8_per_token_head`,
  `speculative-config` and `kv-sharing-fast-prefill` fail with the old one (which ignores `VLLM_FRAME_VK=1`). The
  drafters must be downloaded to `~/.cache/vllm-models` (see the config files).

## Not planned

- A GEMV kernel closer to the CPU's bandwidth: KleidiAI reads its packed weights (with the scales) at ~37 GB/s, not
  33 GB/s as first counted, and a prototype with software prefetching and a larger share of the rows for the X4 was
  not faster ([A faster GEMV](README.md#a-faster-gemv-2026-11-30)); at most ~15 % of the GEMVs are left to plain
  reads (44 GB/s).
- Signed int8 x int8 dot products in the shaders: slower with this Turnip (2026-12-01).
- The small per-layer GEMMs on the CPU, prefill chunks of 512 or 2048 tokens: slower (2026-12-01).
- Huge pages: `MADV_COLLAPSE` fails with `ENOMEM` for fragmented memory, does not apply to the Vulkan memory of the
  GPU path, and gave no speed when it worked (2026-12-01).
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
