# TODO: vLLM on the Steam Frame

Open work for this configuration, roughly in order of the expected gain per effort (as of 2026-12-03). The
measurements behind the estimates are in the [README](README.md). With MTP, vLLM generates faster than llama.cpp on the
GPU ([../llama-cpp-frame](../llama-cpp-frame), chat 14.1 t/s), but llama.cpp needs ~2 GiB less memory for a larger
context (64k tokens and the vision and audio encoder in 6.4 GiB).

## Optimizations

The [profile](README.md#profile-of-a-decoding-step-2026-11-30) of 2026-11-30 showed that ~76 % of a decoding step is
reading the int4 weights at the speed the CPU cluster gets from DRAM. Done since: the int8 KV cache, the GEMMs and
attention of prompts on the GPU, and speculative decoding with the MTP drafter
([MTP](README.md#speculative-decoding-with-the-mtp-drafter-2026-12-01)), which made chat 66 % faster.

Since 2026-12-03 also: the two halves of each prompt chunk pipelined over the CPU and the GPU (prompts +15-19 %), a
faster Q @ K^T on the GPU, and ~3 ms less per speculative step
([Pipelined prompt chunks](README.md#pipelined-prompt-chunks-2026-12-03),
[3 drafted tokens](README.md#3-drafted-tokens-and-the-rest-of-a-speculative-step-2026-12-03)).

Since 2026-12-03's evening: the pipelined prompts in less memory (bf16 GEMM outputs, intermediates released early),
so **3 drafted tokens are the default**, and the temperature on the top-k logits only
([Memory of the pipelined prompts](README.md#memory-of-the-pipelined-prompts-2026-12-03)).

Since 2026-12-06: a GEMM micro-kernel for 8 rows of this repository ([kai8.h](vulkan_gemm/kai8.h); generation and
edits +8 %) and no long drafts beyond 24k tokens of context
([A GEMM micro-kernel for 8 rows](README.md#a-gemm-micro-kernel-for-8-rows-and-long-drafts-at-long-contexts-2026-12-06)).

Since 2026-12-05: up to 7 drafted tokens, with KleidiAI's micro-kernel called on cache-sized blocks of columns
for 5-8 rows and a second threshold for the 4th to 7th draft (E4B edits +21 %, E2B +40 %), and OpenMP in the Vulkan
extension (prompts +3-7 %) ([Up to 7 drafted tokens](README.md#up-to-7-drafted-tokens-and-openmp-in-the-vulkan-extension-2026-12-05)).

1. **Long drafts at long contexts**: the attention (~77 % of the CPU's peak) makes 5-8 verified rows and each drafted
   token cost more with the context, so they are capped at 24k tokens (E2B 8k, 2026-12-06). A cap that weighs the
   context against the drafter's confidence, rather than a fixed length, might keep some of them; E4B's crossing
   between 16k and 32k was not measured more finely.
2. **Prompt processing** (days): the pipelined prefill is bound by the GPU, which runs at its top clock (903 MHz)
   while it works (2026-12-05); since 2026-12-04 the CPU computes 25 % of the GPU's attention (47k: +7 %), and it
   still waits ~0.9 s of a 3.6-s chunk at 47k tokens. A fused attention would save at most 4-8 % of the attention
   ([Attention of prompts, again](README.md#attention-of-prompts-again-2026-12-04)); the attention passes and the
   GEMMs all run at ~2-2.5 TOPS of int8 dot products, ~40 % of the GPU's peak (~6 TOPS): the GEMM shader is bound by
   the latency of its shared-memory reads at the occupancy its accumulators allow (up to +30-45 % without them, as
   an upper bound), so only a different structure of the shader could gain much, e.g. fewer accumulators per thread
   with more threads, or subgroup operations instead of shared memory ([Headroom](vulkan_gemm/README.md#headroom-of-the-kernels-2026-12-05)). A CPU share of the GEMMs (10 %) was slower
   again with the multithreaded quantization (2026-12-05).

### Qwen4-35B-A3B ([README](README.md#qwen4-35b-a3b-2026-12-06), 2026-12-06)

3. **Prompts** (since the third round of 2026-12-07, see the [README](README.md#qwen4-35b-a3b-n-gram-reads-and-hyper-connections-2026-12-07)):
   per 1152-token chunk (~14 s), the experts ~5.5 s (~115 ms of products per layer at ~250 GMAC/s, KleidiAI's
   arithmetic, while ~150 experts per layer are read from the SSD, ~108 ms), the hyper-connections ~1.8 s (~22 ms per
   call, ~18 ms of it oneDNN's BF16 products), the Gated DeltaNet ~1.1 s (`gdn_prefill`, ~90 GMAC/s of float32 NEON)
   and its convolution ~0.3 s, the QSA attention ~0.7 s, the compiled graph's projections on the GPU ~2.3 s. The GPU is
   idle while the CPU computes the experts. **A GPU share of the experts** is possible without a second copy: the
   expert cache in a `memfd` (`O_DIRECT` can read into it) shared with Turnip through `/dev/udmabuf`
   (`VK_EXT_external_memory_dma_buf`; tested: the GPU sees each new read; the container needs `AddDevice=/dev/udmabuf`,
   the `video` group has access). It needs a grouped int4 GEMM over the cache's buffers (≤128 MiB each, ~36 rows per
   expert; gemm_q4.comp has tiles of 128 rows), the SiLU and quantization between the two products, and the CPU to
   add the GPU's rows. But each layer's ~150 reads (~108 ms) then bound the experts unless they are read during the
   layer before, and reading ahead slowed the products as much as it saved: measure the GPU kernel on these
   shapes first.
4. **Decoding** (~5.6-5.7 t/s in the test runs, 177-191 ms per token): per layer, the experts ~2.1 ms (products of the
   cached ones ~0.96 ms, waiting for the SSD ~0.8 ms, ~1.5 of 8 read; the products take ~0.15 ms per expert against
   0.06 in a benchmark, also without the read-ahead, and not from TLB misses, perf; concurrent `O_DIRECT` reads alone
   make the benchmark 1.5 times slower), the dense projections ~40 ms per token (at the speed of reading them), the
   hyper-connections ~0.21 ms per call (81 per token), the lm_head ~16 ms (int8, at the speed of reading it; int4 lost
   quality; exact int8 logits only for the top candidates of an int4 copy would save ~7 ms, and memory if the int8
   copy stayed on the SSD), the Gated DeltaNet's step ~0.47 ms per layer (vLLM's kernel ~0.2 ms of it; a C++ version
   was not faster). Each 0.5 GB more of expert cache would save ~8 reads per token, but `MemAvailable` falls to
   1.3 GiB at the end of a 31k-token prompt.
5. **MTP** for Qwen4: not attempted (2026-12-07). A step over 3 tokens costs 2.3 times one over 1 token (the experts
   of each token, mostly from the SSD), so with ~47 % of 2 drafts accepted in chats it would be slower; edits (94 %)
   might gain. It would need the speculative paths of the Gated DeltaNet's and the PLE's states and the drafter's own
   QSA caches in the CPU runner.

## Smaller open questions

- The towers in less memory (on since 2026-12-02, 0.9 GiB in BF16; ~1.1 GiB of `MemAvailable` left during a
  47k-token prompt): vLLM has no int8 linear kernel for the Arm CPU (as for the lm_head), and W4A8 like the language
  model would need a quality check of the towers; without the audio tower (`limit-mm-per-prompt: {"audio": 0}`,
  commented out in config.yaml), vLLM does not load it: 1827 vs 1370 MiB left during a 47k-token prompt (2026-12-04).
- The lm_head on the GPU with `gpu_power.sh` was 1-3 % slower with 3 drafted tokens (2026-12-04), and 11 % slower for
  E2B with 2 drafted tokens at the default clocks (2026-12-05); not tried with E2B and `gpu_power.sh`. Decoding GEMVs on the GPU: slower than the CPU even at 578 MHz.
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
  retrieval depths would tell whether that loss matters.
- The memory with up to 7 drafted tokens was not measured again (the verification of 8 instead of 4 rows needs a few
  MiB more of activations); the drafter's KV is the target's.

## Maintenance

- The GitHub Actions builds of the image succeed (checked 2026-12-05: every run since 2026-11-28); the image of
  b66ef8d (`ghcr.io/agenttix/agx-ai/vllm-frame:latest`) has the pipelined prefill, the Vulkan extension and the MTP
  runner, and serves [config.yaml](config.yaml) at the speeds of the local builds (generation 30.0 t/s, chat
  18.3 t/s, 2048-token prompts 406 t/s, 16k 381 t/s). The drafters must be downloaded to `~/.cache/vllm-models` (see
  the config files).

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
