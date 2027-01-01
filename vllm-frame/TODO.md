# TODO: vLLM on the Steam Frame

Open work for this configuration, roughly in order of the expected gain per effort (as of 2026-12-03; Qwen4-35B-A3B as of 2026-12-09). The
measurements behind the estimates are in the [changelog](changelog.md). With MTP, vLLM generates faster than llama.cpp on the
GPU ([../llama-cpp-frame](../llama-cpp-frame), chat 14.1 t/s), but llama.cpp needs ~2 GiB less memory for a larger
context (64k tokens and the vision and audio encoder in 6.4 GiB).

## Found with the update to vLLM v0.36.0 (2027-01-01, not caused by it)

The measurements are in the [changelog](changelog.md#vllm-v0360-2027-01-01).

- **Qwen4-35B-A3B was about 20 % slower than on 2026-12-23** in chats (6.8-7.5 instead of 9.0-9.2 t/s), with the same image
  and settings. Compare the SSD's read speed with that of December by the same test, and repeat without SteamVR.
- **The compiled models are not loaded from the cache**, but compiled again at every start, which takes 65-80 s of the
  2.5-3 min of Gemma 4's start and ~50 s of Qwen4's.
- **The direction of a moving square in a video** (`media_check`'s `video`) was wrong with both Gemma models: check
  whether the frames reach the model in the right order, or whether the models cannot tell.

## Optimizations

Since 2026-12-23: Gemma 4 drafts from the text while a request copies
([n-gram drafts](changelog.md#gemma-4-n-gram-drafts-while-a-request-copies-2026-12-23)): edits 57-77 % faster. Left:
drafts of more than 31 tokens (E4B gained ~5 % from 15 to 31), and drafting with a cost model as for Qwen4-35B-A3B.

The [profile](changelog.md#profile-of-a-decoding-step-2026-11-30) of 2026-11-30 showed that ~76 % of a decoding step is
reading the int4 weights at the speed the CPU cluster gets from DRAM. Done since: the int8 KV cache, the GEMMs and
attention of prompts on the GPU, and speculative decoding with the MTP drafter
([MTP](changelog.md#speculative-decoding-with-the-mtp-drafter-2026-12-01)), which made chat 66 % faster.

Since 2026-12-03 also: the two halves of each prompt chunk pipelined over the CPU and the GPU (prompts +15-19 %), a
faster Q @ K^T on the GPU, and ~3 ms less per speculative step
([Pipelined prompt chunks](changelog.md#pipelined-prompt-chunks-2026-12-03),
[3 drafted tokens](changelog.md#3-drafted-tokens-and-the-rest-of-a-speculative-step-2026-12-03)).

Since 2026-12-03's evening: the pipelined prompts in less memory (bf16 GEMM outputs, intermediates released early),
so **3 drafted tokens are the default**, and the temperature on the top-k logits only
([Memory of the pipelined prompts](changelog.md#memory-of-the-pipelined-prompts-2026-12-03)).

Since 2026-12-06: a GEMM micro-kernel for 8 rows of this repository ([kai8.h](vulkan_gemm/kai8.h); generation and
edits +8 %) and no long drafts beyond 24k tokens of context
([A GEMM micro-kernel for 8 rows](changelog.md#a-gemm-micro-kernel-for-8-rows-and-long-drafts-at-long-contexts-2026-12-06)).

Since 2026-12-05: up to 7 drafted tokens, with KleidiAI's micro-kernel called on cache-sized blocks of columns
for 5-8 rows and a second threshold for the 4th to 7th draft (E4B edits +21 %, E2B +40 %), and OpenMP in the Vulkan
extension (prompts +3-7 %) ([Up to 7 drafted tokens](changelog.md#up-to-7-drafted-tokens-and-openmp-in-the-vulkan-extension-2026-12-05)).

1. **Long drafts at long contexts**: the attention (~77 % of the CPU's peak) makes 5-8 verified rows and each drafted
   token cost more with the context, so they are capped at 24k tokens (E2B 8k, 2026-12-06). A cap that weighs the
   context against the drafter's confidence, rather than a fixed length, might keep some of them; E4B's crossing
   between 16k and 32k was not measured more finely.
2. **Prompt processing** (days): the pipelined prefill is bound by the GPU, which runs at its top clock (903 MHz)
   while it works (2026-12-05); since 2026-12-04 the CPU computes 25 % of the GPU's attention (47k: +7 %), and it
   still waits ~0.9 s of a 3.6-s chunk at 47k tokens. A fused attention would save at most 4-8 % of the attention
   ([Attention of prompts, again](changelog.md#attention-of-prompts-again-2026-12-04)); the attention passes and the
   GEMMs all run at ~2-2.5 TOPS of int8 dot products, ~40 % of the GPU's peak (~6 TOPS): the GEMM shader is bound by
   the latency of its shared-memory reads at the occupancy its accumulators allow (up to +30-45 % without them, as
   an upper bound), so only a different structure of the shader could gain much, e.g. fewer accumulators per thread
   with more threads, or subgroup operations instead of shared memory ([Headroom](vulkan_gemm/README.md#headroom-of-the-kernels-2026-12-05)). A CPU share of the GEMMs (10 %) was slower
   again with the multithreaded quantization (2026-12-05).

   vLLM v0.36.0 (2027-01-01) computes only the keys and values of the last layer that writes the KV cache in Gemma 4's
   fast prefill, but not with quantized KV caches, and so not here. `frame_prefill.py` could do the same with the int8
   cache: it would save the rest of that layer (its output and MLP) for all but the last tokens of a prompt.

### Qwen4-35B-A3B ([changelog](changelog.md#qwen4-35b-a3b-2026-12-06), 2026-12-06)

3. **Prompts** (2026-12-13, [changelog](changelog.md#qwen4-35b-a3b-verification-steps-prompts-the-ssds-reads-and-the-memory-2026-12-13): 4096-token prompts ~91 -> ~99 t/s with each token quantized once per
   layer for its experts and the hyper-connections' gates from a table, both bit-identical. Now per 1152-token chunk
   (~11.3-12.4 s): the experts 4.4-4.9 s (per call: gate/up 38 ms, down 22 ms, SiLU 6.8 ms with scalar `std::exp`,
   waiting for the SSD 10 ms; `kai8::tile` alone reaches ~500 GMAC/s; since 2026-12-14 the SiLU vectorized and
   12-row tiles, ~2 % each per call, ~+1.6 % in the server),
   the GPU's projections 2.1 s (the GPU idles while the CPU works: a GPU share of the experts, below), the
   hyper-connections ~1.6 s (their BF16 products 15 ms of 19.5 ms per call; int8 SMMLA products with the decoding
   steps' arithmetic were no faster, 2026-12-14, and 20 times less accurate; since 2026-12-15 on the GPU,
   `gemm_q8.comp`: 16.5 instead of 36.6 ms per 2304-row call, code context +10.6 %), `gdn_prefill` 1.3-1.8 s.
   Per 2304-token chunk with the GPU share (2026-12-15, before the hyper-connections on the GPU): the experts 4.6 s,
   the hyper-connections 3.3 s, `gdn_prefill` 2.9 s, the QSA attention 2.5 s at 16k, the rest ~6 s. Profiled on
   2026-12-16 ([changelog](changelog.md#qwen4-35b-a3b-the-rest-of-a-prompt-chunk-2026-12-16)): the CPU's share of the GPU's
   projections now with `kai_rows` (+4.6 %) and q, k and v as views of the convolution's output (+2 %). Left, each
   ~1 % or less (below what 2 x 2 servers resolve): the up product's halves mixed while the other is computed
   (~1.5 ms per call), 64-row tiles for the experts, a row-major convolution (5.9 vs 7.3 ms per layer, the same
   bytes), the experts' output in place. Since 2026-12-16
   ([changelog](changelog.md#qwen4-35b-a3b-gdn_prefill-in-bf16-the-routers-gate-2026-12-16)): `gdn_prefill` 83 -> 32 ms
   per layer of 2304 tokens (BF16 products as fla's GPU kernels, 16k code context +16 %), the router and the shared
   expert's gate as one product (the N=1 gate was 74 ms of PyTorch per chunk; the routers themselves already ran at
   ~300 GMAC/s). The compiled graph's Inductor kernels, 0.86 s per chunk: since 2026-12-17 the
   Gated DeltaNet's gated norm inside `gdn_prefill` (no zeroed buffer either; +0.6 %, within the noise, and closer to
   float64; [changelog](changelog.md#qwen4-35b-a3b-the-gated-norm-inside-gdn_prefill-2026-12-17)). Left, each below what a
   server A/B resolves: the float32 -> bf16 conversion of the Gated DeltaNet's input projection (~3.8 ms per layer;
   a bf16 output of the GPU would need vLLM's convolution to read strided rows), one float32 copy of the MoE input
   for the routed and the shared experts (~0.02 s per chunk), the hyper-connections' kernels (0.18 s; folding the
   attention's combination into `hc_mix` would save ~0.05 s). Making `mixed_qkv` contiguous in the graph, to save
   vLLM's copy of it (~0.07 s per chunk), measured -1.6 % (2 x 2, 2026-12-17), cause unknown; not kept.
   `FRAME_QWEN4_GDN_BF16=2` (q k^T and k k^T in BF16 too): no gain in the server. Before (see the
   [changelog](changelog.md#qwen4-35b-a3b-ssd-reads-lm_head-and-pipelined-prompts-2026-12-08)):
   per 1152-token chunk (~14 s), the experts ~5.5 s (~115 ms of products per layer at ~250 GMAC/s, KleidiAI's
   arithmetic, while ~150 experts per layer are read from the SSD, ~108 ms), the hyper-connections ~1.8 s, the Gated
   DeltaNet ~1.1 s (`gdn_prefill`, ~72 % of it float32 matrix products) and its convolution ~0.3 s, the QSA attention
   ~0.7 s, the compiled graph's projections on the GPU ~2.3 s. **The pipelined Gated DeltaNet layers**
   (`FRAME_QWEN4_GDN_PIPELINE_TOKENS=512`, off; no faster since the decoding ops, 2026-12-13) made prompts ~5 %
   faster but decoding ~8 % slower, because the layers then left the compiled graph for every batch (`torch.cond` cannot take vLLM's TorchScript objects). Keeping both
   would need the layers compiled inside the op for decoding (e.g. `torch.compile` per layer, compiled when the server
   starts) or separate graphs for prompts and decoding. **A GPU share of the experts** is possible without a second
   copy (the expert cache in a `memfd` shared with Turnip through `/dev/udmabuf`, tested on 2026-12-07) but needs those
   pipelined chunks. Reading the next layer's experts ahead did not pay with a code context either (2026-12-14, item 6).
4. **Decoding** (chat 9.4 t/s, edits 14.0 t/s at the unit's settings, 2026-12-13; whole-layer C++ ops,
   [changelog](changelog.md#qwen4-35b-a3b-the-read-ahead-after-the-awaited-reads-openmps-spin-2026-12-12)):
   the uncached experts with a router weight below 0.05 are skipped (`FRAME_QWEN4_SKIP_WEIGHT`; 0.15 cost 4x the noise
   floor's KL divergence in long answers). Per token (~86 ms without drafts): waiting for the experts' SSD reads ~13 ms
   (~0.3 ms per layer, ~500 us per expert waited for, 0.65 of them per layer; the SSD is busy ~60 % of the time, so
   the waits are single experts' latency: computing an expert's gate and up projections while its down projection is
   still being read could hide at most ~1 ms per token: 8 or 16 parallel parts per expert were no faster than 4, so
   the ~500 us are the transfer, not the latency (2026-12-13); io_uring would only save the I/O threads' wake-up), the Gated DeltaNet's input projection ~14 ms, the routed experts ~21 ms, the 81 hyper-connections
   ~13 ms (int8, memory-bound at ~27 GB/s), the lm_head ~8.5 ms in two stages, the PLE's BF16 projection 1.2-1.5 ms (in int8:
   0.4 ms less, but 17 % more KL in the replay; not kept). The
   ~24 C++ calls per token that start a parallel region wake the OpenMP threads in ~50-63 us each (libgomp sleeps
   after ~0.1-0.2 ms; a longer `GOMP_SPINCOUNT` gained nothing with drafts and slowed prompts 1-3 %): the attention
   layers and the PLE inside `decode_layers` would save ~1 ms per token (the QSA ops would have to become stages of
   the team instead of `at::parallel_for`; not done on 2026-12-15: ~1 % of a step, below the chat test's noise). Per step, the lm_head (9-10 ms), sampling (~2 ms) and the runner (~3 ms)
   come on top of `model.forward` (87-88 ms), ~100 ms per one-token step. The
   SSD's reads slow the products down (2026-12-08: 4 parallel `O_DIRECT` reads make them 38 % slower, as much as
   copying 16 GB/s; the UFS controller is not DMA-coherent; reads split into 16 parts per expert slow them less than
   whole experts, not tried in the server). Greedy outputs without drafts are identical from run to run since the
   whole-layer ops (the compiled graph summed the experts in the order their reads completed).
   **Energy and bandwidth** (2026-12-14, [changelog](changelog.md#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14)):
   the threads now wait with `wfe` (8 % less energy per token, 6-7 °C cooler, the same speed). A step reads ~2 GB at
   ~20 GB/s on average; the CPU cluster can read 42-43 GB/s, the GPU 55, both together ~56-62. More than the CPU's
   share needs the GPU, whose hand-offs (~0.1-0.5 ms) and idle clock rule out a per-layer split; the lm_head on GPU +
   CPU would gain at most ~3 ms per token, and only with the GPU's clock held up (`gpu_power.sh`, root).
   **Root-only, to try:** see [ROOT_LEVERS.md](ROOT_LEVERS.md) (a higher fan cap than Valve's 55: prompts lose ~6 %
   of their clocks at 95 °C; lower maximum clocks of the A720s while decoding; `gpu_power.sh`; the UFS controller's
   minimum clock).
6. **The prompts' experts** (done on 2026-12-14: a cache policy for prompts, 2304-token chunks and a GPU share,
   [changelog](changelog.md#qwen4-35b-a3b-a-cache-policy-for-prompts-2304-token-chunks-and-a-gpu-share-of-the-experts-2026-12-14);
   16k-token code context 91.4 -> 119.4 t/s). Left:
   - 3456- and 4608-token chunks were no faster (2026-12-15: the 16k code context 119 t/s with all three; README), so
     the SSD's ~92 ms of reads per layer of a 2304-token chunk no longer limit the prompts.
   - **Found on 2026-12-16: memory pressure** ([changelog](changelog.md#qwen4-35b-a3b-the-rest-of-a-prompt-chunk-2026-12-16)):
     with 1.1 GiB `MemAvailable` at the lowest (1.2 GB more in tmpfs), every test was 5-17 % slower, with 9x the
     major faults and 10-18x the swap-ins; the clean runs had 2.5 GiB. Earlier:
     one run of the GPU share took 79.3 instead of 119.4 t/s, and in the first full benchmark of the built image the
     long contexts and edits were 15-25 % slower than in the second (16k: 78.1 vs 102.0 t/s; not reproduced alone,
     in a row or after chat, at the same temperature and memory); the traced run's layers outside the experts were
     slower too. Whether those runs were short of memory as well was not recorded; if a slow run recurs with ~2.5 GiB
     available, run `/proc/vmstat` and the clocks alongside (not the interconnect's debugfs: the diagnostics cost
     decoding ~5 %). On 2026-12-16/17, runs with 1.6-2.5 GiB at the lowest were equally fast; nothing grows over a run
     (the engine's anonymous memory +0.4 GB during the 16k-token prompts, then back), and the start depends on the
     rest of the system ([changelog](changelog.md#qwen4-35b-a3b-the-gated-norm-inside-gdn_prefill-2026-12-17)). Samplers
     that call `podman` every few seconds made the prompts 20-27 % slower: none during benchmarks.
   - 64-row tiles for experts with more than ~56 rows (a second pipeline per phase; ~10 % less GPU time for 64-128
     rows; ~1 % of a chunk, estimated on 2026-12-16).
5. **Speculative decoding** (since 2026-12-09: adaptive n-gram drafts; step costs measured on 2026-12-12:
   chat +2-4 %, code context +7 %, measured with skip 0.15 and a 4.3 GB cache by mistake; edits 13.5 t/s at the
   unit's settings; measured again on 2026-12-22, nearly the same;
   better matches and up to 15 drafts since 2026-12-23: edits 19-20 t/s;
   [changelog](changelog.md#qwen4-35b-a3b-n-gram-step-costs-and-the-full-benchmark-2026-12-12)). A verification step costs
   1.5 / 2.7 / 3.6 times a decoding step for 2 / 5 / 8 tokens, as each token reads its own experts. Qwen's updated MTP drafter (2026-12-07, its shards downloaded) would draft in chats too, but at its
   ~61 % on the RTX 3090 it would gain ~9 % before its own cost (a layer with 256 more experts) and needs memory that
   the 32k context leaves no room for. A cheaper verification
   ([changelog](changelog.md#qwen4-35b-a3b-verification-steps-prompts-the-ssds-reads-and-the-memory-2026-12-13), 2026-12-13): an
   8-token step is ~4 times one token, nearly all of it the drafted tokens' own experts (31-33 distinct per layer)
   and their SSD reads; the shared experts with the GEMM kernel saved ~2.5 %. A higher skip weight for the drafted
   tokens (`FRAME_QWEN4_DRAFT_SKIP_WEIGHT=0.1`) made edits 9-10 % faster, but the replay through verification steps
   (`replay.py --drafts`, 2026-12-14) showed the quality loss (mean KL 0.085 vs 0.057, NLL 0.233 vs 0.202; 0.07:
   0.058 and 0.209 for no measurable gain): off.
7. **Long contexts** (since 2026-12-21: 131072 tokens with the NVFP4 K/V cache,
   [changelog](changelog.md#qwen4-35b-a3b-an-nvfp4-kv-cache-for-131072-tokens-2026-12-21); prompts 133-139 t/s,
   generation 7.6-7.9 t/s at 129.5k tokens of context since 2026-12-22). What still grows with the context:
   - the prompts' attention: its cost at depth was not the decoding into BF16 (as assumed until 2026-12-22) but the
     attention loop's reads of a packed copy of ~128 MiB per KV head in random order. Contiguous values per group,
     prefetches and huge pages halved it (2026-12-22); decoding the NVFP4 rows inside the loop instead would save at
     most 2-3 % of a chunk (estimated);
   - the indexer's compressed keys in FP8 instead of BF16, as on the T480 (64 -> 32 bytes per 4 tokens and layer,
     ~3 % more tokens; the scores would read half the bytes, but take < 1 % of a step since 2026-12-22);
   - a prefix-cache miss near the full context (README): one of six requests about a 121k-token context computed it
     again (2026-12-21), not reproduced in 24 more requests (2026-12-22). Log the cache's blocks per request (hits, evictions) at
     120-129k tokens, and try more KV memory (~22 MiB per 3840-token block) or a smaller `max-model-len`.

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
  not faster ([A faster GEMV](changelog.md#a-faster-gemv-2026-11-30)); at most ~15 % of the GEMVs are left to plain
  reads (44 GB/s).
- Signed int8 x int8 dot products in the shaders: slower with this Turnip (2026-12-01).
- The small per-layer GEMMs on the CPU, prefill chunks of 512 or 2048 tokens: slower (2026-12-01).
- Huge pages: `MADV_COLLAPSE` fails with `ENOMEM` for fragmented memory, does not apply to the Vulkan memory of the
  GPU path, and gave no speed when it worked (2026-12-01).
- 16-bit probabilities in the int8 attention (two `USMMLA`s): the kernel's error comes mostly from the int8 queries,
  and prefill was 10-30 % slower ([cpu_attn_quant](cpu_attn_quant/README.md#kernel-measurements)).

- Building vLLM's `cpu_gemm_wna16` for Arm (W4A16 instead of W4A8): it reads the same int4 weights, and decoding is
  bound by reading them ([Profile](changelog.md#profile-of-a-decoding-step-2026-11-30)).
- The small items of the profile (the attention's custom-op wrappers, the BF16 per-layer model projection, the norms):
  the gated GELU, the largest of them in the profile, gained nothing when split across the threads
  ([Gated GELU](changelog.md#gated-gelu-split-across-the-threads-2026-11-30)); the profiler inflates small kernels.
- int8 per-layer embeddings with a smaller KV cache (FP8, 0.5 GiB): they did not fit even while loading with a 1 GiB
  BF16 cache, and the int8 embedding alone made no measurable difference ([Embeddings](changelog.md#embeddings)).
- Dynamic scheduling of the threads (PyTorch and vLLM rebuilt) or several threads per big core, to use the little
  cores too: at most a few percent on prompts, nothing on generation (see
  [Using the little cores too](changelog.md#using-the-little-cores-too-2026-11-27) and
  [Offloading](changelog.md#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29)).
- The [vllm-vulkan](https://github.com/ericcurtin/vllm-vulkan) plugin: through vLLM it would offload only unquantized
  layers, one operation at a time, and its native engine does not support E4B or the Adreno's 128 MiB buffer limit
  (see [The vllm-vulkan plugin](changelog.md#the-vllm-vulkan-plugin-2026-11-29)).
