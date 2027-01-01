# Changelog: vLLM on the Steam Frame

The changes of this configuration with their measurements, newest first. The current configuration is in the
[README](README.md), the open work in the [TODO](TODO.md).

## The README's summary until 2026-12-22

The overview, the summary table and the summary of the README with the earlier results of each model, before they were
moved here.

vLLM for Gemma 4 E4B QAT (and E2B QAT, and Qwen4-35B-A3B with its experts on the SSD) on agx-frame, a Valve Steam
Frame VR headset (Snapdragon 8 Gen 3, 16 GB of unified LPDDR5X). vLLM has no backend for the Adreno 750 GPU (see
[Alternative inference engines](../llama-cpp-frame/README.md#alternative-inference-engines)), so this runs on the
CPU. It runs in rootless Podman as a Quadlet systemd user unit ([vllm.container](vllm.container)) from the image of
[Dockerfile](Dockerfile): vLLM's official arm64 CPU image (v0.35.0 since 2026-12-11, before that v0.34.0) with
[vllm-cpu.patch](vllm-cpu.patch).
The settings are in [config.yaml](config.yaml) (E4B), [config-gemma-4-e2b-qat.yaml](config-gemma-4-e2b-qat.yaml)
(E2B) and [config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml) (Qwen4-35B-A3B, with its own unit
[vllm-qwen4.container](vllm-qwen4.container)). Measured on 2026-11-27, 2026-11-29, 2026-11-30, 2026-12-01, 2026-12-02, 2026-12-03, 2026-12-04, 2026-12-05, 2026-12-06, 2026-12-07, 2026-12-08, 2026-12-09, 2026-12-10, 2026-12-11, 2026-12-12, 2026-12-13, 2026-12-14 to 2026-12-17, 2026-12-21 and 2026-12-22.
Since 2026-12-01, the matrix multiplications of prompts and the attention of their layers without a sliding window run
on the GPU through Vulkan shaders of this repository ([vulkan_gemm](vulkan_gemm/README.md)); decoding stays on the
CPU, with speculative decoding by Google's MTP drafter ([MTP](#speculative-decoding-with-the-mtp-drafter-2026-12-01)).
The int8 KV cache, the GPU prompts and MTP need the image built from this repository after 2026-12-01
(`ghcr.io/agenttix/agx-ai/vllm-frame` or a local build) and the drafter in `~/.cache/vllm-models` (see
[config.yaml](config.yaml)).

| Model | Context | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|
| Gemma 4 E4B QAT (int4 bit-exact from Google's Q4_0 GGUF, int4 embeddings, W4A8), MTP drafter with up to 7 tokens (fewer when it is unsure; since 2026-12-05), vision and audio towers (BF16; images, audio and video) | 49152 (0.5 GiB int8 KV cache, 55610 tokens) | 8.4-8.7 GiB (two Python processes; the GPU shares the weights; ~1.05-1.1 GiB `MemAvailable` left during a 47k-token prompt; 7.7 GiB without the towers) | 36.7 t/s (256 tokens), chat 18.3-18.4 t/s, edits 36.6-36.7 t/s, 15.3-15.4 t/s at 16k, 14.0 t/s at 32k and 12.3 t/s at 47k tokens of context (2026-12-06, up to 3 drafted tokens beyond 24k); with up to 3 drafted tokens 29.2-29.5 t/s, chat 18.3-18.6 t/s, edits 28.2-28.5 t/s, 14.2-14.3 t/s at 16k (on 2026-12-03's evening up to 31.2, 19.2, 30.4 and 16.2 t/s, and 17.6 t/s at 6.4k, 13.9 t/s at 40k) | **556-560 t/s** (2048 tokens, GPU, fast prefill, pipelined; [faster shaders](#faster-vulkan-shaders-2026-12-10) since 2026-12-10); 487-498 t/s at 16k, 413-419 t/s at 40k; an image (1280x960) 6.4 s, 30 s of audio ~1.2 s in the tower, a 16-frame video ~19 s | Faster than llama.cpp on the GPU ([../llama-cpp-frame](../llama-cpp-frame): chat 14.1 t/s, 133 t/s at 16k, an image 15 s), but **llama.cpp needs ~2 GiB less memory** (64k context and the vision and audio encoder in 6.4 GiB); retrieval 80-86/88 (llama.cpp 85) |
| Gemma 4 E2B QAT (Google's int4 compressed-tensors checkpoint, int8 embeddings, int4 lm_head, W4A8), MTP drafter with up to 7 tokens (2 before 2026-12-05), vision and audio towers ([config-gemma-4-e2b-qat.yaml](config-gemma-4-e2b-qat.yaml)) | 131072 (0.43 GiB int8 KV cache, 137696 tokens) | 8.6 GiB (~1.3 GiB `MemAvailable` left during a 129k-token prompt; int4 per-layer embeddings: 1.1-1.4 GiB less) | chat 28.1-28.2 t/s, edits 54.5 t/s, 23.5-23.9 t/s at 8k (2026-12-06; up to 3 drafted tokens beyond 8k: 22.7-23.0 t/s at 16k, 19.7 t/s at 32k; with 2 drafted tokens 26.8-27.1, 36.6-37.2 and 21.7-22.1 t/s at 16k); with 2 drafted tokens on 2026-12-02: 21.5 t/s at 6.4k, 15.3 t/s at 40k and 10.0 t/s at 129k tokens of context | 1574-1617 t/s (2048 tokens; [faster shaders](#faster-vulkan-shaders-2026-12-10) since 2026-12-10); 1285-1349 t/s at 16k; before the pipelining of 2026-12-03 711 t/s at 40k, 400 t/s for 129k; an image 5.2 s | 1.5x E4B's chat speed and 3x its prompt speed, but fewer correct retrieval answers (74-75/88) |
| Qwen4-35B-A3B ([processreap's GPTQ int4](https://huggingface.co/processreap/Qwen4-35B-A3B-W4A16), converted exactly to W4A8; int8 hyper-connections, the lm_head in int4 with the top 64 logits in int8), text only, adaptive n-gram drafts (up to 7; since 2026-12-09); the routed experts (18.4 GB) read from the SSD into a 5 GB cache (the uncached ones with a router weight below 0.05 skipped while decoding), the n-gram table (41 GB) and the embedding memory-mapped; decoding steps as whole-layer C++ ops (since 2026-12-11; the QSA layers too since 2026-12-12); prompts in 2304-token chunks with a cache policy for their experts and ~half of the experts on the GPU (since 2026-12-14), the hyper-connections' products of prompts on the GPU (since 2026-12-15), the CPU's share of the GPU's projections with `kai_rows` and the Gated DeltaNet's q, k and v read in place, `gdn_prefill` with BF16 products and the router and shared expert's gate as one product (since 2026-12-16), the gated norm inside `gdn_prefill` (since 2026-12-17), the QSA layers' K/V cache in Qwen4's QAT NVFP4 format (since 2026-12-21) ([config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml), [vllm-qwen4.container](vllm-qwen4.container); since 2026-12-06) | **131072** (1088 MiB NVFP4 KV cache, 137029 tokens; since 2026-12-21; with BF16: 32768, 1 GiB, 37941 tokens) | ~9.2-9.6 GiB (with the 5 GB expert cache, since 2026-12-14 pinned for the GPU; 1.6-2.5 GiB `MemAvailable` at the lowest during the benchmarks of 2026-12-16/17, all without the slow mode ([what holds it](#qwen4-35b-a3b-the-gated-norm-inside-gdn_prefill-2026-12-17)) (1.6 GiB on 2026-12-15 with ~0.6 GB of other files in tmpfs; with 1.1 GiB, all tests were 5-17 % slower: [the slow mode](#qwen4-35b-a3b-the-rest-of-a-prompt-chunk-2026-12-16)), the container's peak 11.2-11.3 GiB, 11.3 GB with a 30k-token prompt; [memory](#qwen4-35b-a3b-verification-steps-prompts-the-ssds-reads-and-the-memory-2026-12-13)); 2026-12-22 without SteamVR, NVFP4: 1.58 GiB at the lowest in the full benchmark, 1.65 GiB with a 129.5k-token context, 1.70 GiB at 120k | **chat 8.9 t/s**, **edits 13.4 t/s**, 8.1 / 7.7 t/s at 6.4k / 16k tokens of context, 9.5 t/s (generation test) (2026-12-22, NVFP4; BF16 back to back: 8.6, 13.6, 7.9 / 7.9, 10.4 t/s); 7.0 t/s at 129.5k (2026-12-22); 2026-12-16 (BF16, with SteamVR): chat 9.4, edits 14.3-14.4, 8.7-8.8 / 8.8-9.0 t/s at 6.4k / 16k | **175 t/s** (4096 tokens, 2026-12-22, NVFP4; BF16 back to back 178 t/s; 185-193 t/s on 2026-12-16/17 with SteamVR), 128 / 124 t/s at 6.4k / 16k, 112.6 t/s at 64k, **119 t/s over a 129.5k-token context** (18 min) | [Qwen4-35B-A3B](#qwen4-35b-a3b-2026-12-06), [faster experts and prompts](#qwen4-35b-a3b-faster-experts-and-prompts-2026-12-07), [BF16 matrix instructions and C++ kernels](#qwen4-35b-a3b-prompts-with-bf16-matrix-instructions-and-c-kernels-2026-12-07), [n-gram reads and hyper-connections](#qwen4-35b-a3b-n-gram-reads-and-hyper-connections-2026-12-07), [SSD reads, lm_head and pipelined prompts](#qwen4-35b-a3b-ssd-reads-lm_head-and-pipelined-prompts-2026-12-08), [skipped experts and n-gram drafts](#qwen4-35b-a3b-skipped-experts-and-n-gram-drafts-2026-12-09), [decoding steps without the compiled graph](#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11), [step costs](#qwen4-35b-a3b-n-gram-step-costs-and-the-full-benchmark-2026-12-12), [QSA, PLE and expert selection in C++](#qwen4-35b-a3b-hyper-connections-expert-selection-qsa-and-ple-in-the-decoding-ops-2026-12-12), [read-ahead and OpenMP spin](#qwen4-35b-a3b-the-read-ahead-after-the-awaited-reads-openmps-spin-2026-12-12), [verification steps, prompts, memory](#qwen4-35b-a3b-verification-steps-prompts-the-ssds-reads-and-the-memory-2026-12-13), [replay through verification steps](#qwen4-35b-a3b-the-replay-through-verification-steps-the-prompts-silu-and-tiles-2026-12-14), [the prompts' expert reads](#qwen4-35b-a3b-the-prompts-expert-reads-and-the-experts-gemms-on-the-gpu-2026-12-14), [cache policy, 2304-token chunks and the GPU share](#qwen4-35b-a3b-a-cache-policy-for-prompts-2304-token-chunks-and-a-gpu-share-of-the-experts-2026-12-14), [the hyper-connections on the GPU](#qwen4-35b-a3b-larger-chunks-and-the-hyper-connections-products-on-the-gpu-2026-12-15), [the rest of a prompt chunk](#qwen4-35b-a3b-the-rest-of-a-prompt-chunk-2026-12-16), [gdn_prefill in BF16](#qwen4-35b-a3b-gdn_prefill-in-bf16-the-routers-gate-2026-12-16), [the gated norm inside gdn_prefill](#qwen4-35b-a3b-the-gated-norm-inside-gdn_prefill-2026-12-17), [an NVFP4 KV cache for 131072 tokens](#qwen4-35b-a3b-an-nvfp4-kv-cache-for-131072-tokens-2026-12-21): vLLM has this model only for CUDA and ROCm, this is a CPU port of this repository; ~6x as fast (generation) as llama.cpp b12977 on the CPU with the GGUF memory-mapped (generation 1.9 t/s, chat 1.0-1.4 t/s, prompts 24 t/s); retrieval 80-83/88 at 8-16k (80/88 on 2026-12-12; 39/44 at 8k on 2026-12-14, 40/44 on 2026-12-15; 79/88 on 2026-12-06, as vLLM with the same checkpoint on a GPU) |

Measured with [bench_http.py](../agx_ai/benchmark/bench_http.py) (results in `../benchmark/results/agx-frame-vllm.jsonl`).
The memory is the drop of `MemAvailable` (~10.5-12.5 GiB without vLLM, with SteamVR running) when the server is up.

**Summary:**

- 2026-12-21/22 ([an NVFP4 KV cache for 131072 tokens](#qwen4-35b-a3b-an-nvfp4-kv-cache-for-131072-tokens-2026-12-21)):
  Qwen4-35B-A3B's QSA layers keep K and V in Qwen4's QAT NVFP4 format (288 instead of 1024 bytes per head and token,
  decoded exactly to BF16): 137029 instead of 37941 tokens in ~1 GiB, **131072 tokens of context instead of 32768**, at
  the same speed (chat 8.9 vs 8.6, edits 13.4 vs 13.6 t/s, back to back) and within the quality noise floor (mean KL
  0.030 vs 0.040 between two BF16 servers). Long prompts: the indexer's scores with BFMMLA (5.7x as fast at 131072
  tokens). `prefix-match-unit: 384` keeps prefix-cache hits fine-grained in the larger blocks (3840 tokens).
  Needs the image built from this repository after 2026-12-21.
- 2026-12-15 ([larger chunks, and the hyper-connections' products on the GPU](#qwen4-35b-a3b-larger-chunks-and-the-hyper-connections-products-on-the-gpu-2026-12-15)):
  Qwen4-35B-A3B's hyper-connections (81 low-rank product pairs per prompt chunk, at the CPU's BF16 limit) run on the
  GPU with an int8 GEMM shader that reads the weights from the memory where the CPU's decoding reads them: 4096-token
  prompts 153-160 instead of 130-135 t/s, the 16k-token code context 115-117 instead of 102 t/s in the full benchmark
  (130 vs 118 t/s alone), chat and edits as before, retrieval 40/44 at 8k. 3456- and 4608-token chunks gained
  nothing.
- 2026-12-14 ([a cache policy for prompts, 2304-token chunks and a GPU share of the experts](#qwen4-35b-a3b-a-cache-policy-for-prompts-2304-token-chunks-and-a-gpu-share-of-the-experts-2026-12-14)):
  Qwen4-35B-A3B's prompts keep each layer's most used experts in the cache (24 % hits instead of 0), run in
  2304-token chunks (91 instead of 224 expert reads per 1152 tokens of code) and give about half of their experts
  to the GPU, which reads them from the expert cache through dma-bufs: a 4096-token prompt 130-135 instead of
  97 t/s, a 16k-token code context 116-119 instead of 91 t/s alone (102 in the full benchmark), chat and edits as
  before, retrieval 39/44 at 8k.
- 2026-12-14 ([the prompts' expert reads and the experts on the GPU](#qwen4-35b-a3b-the-prompts-expert-reads-and-the-experts-gemms-on-the-gpu-2026-12-14)):
  Qwen4-35B-A3B's prompts read every expert from the SSD (the 5 GB cache hits 0 %; a 16k-token code context ~225
  of 256 experts per layer and chunk, the SSD busy ~100 ms per layer, as long as the products); reading the next
  layer's experts ahead did not pay (94.6 t/s off, 93.3 with its router, 91.2 with all experts). The experts' GEMMs
  on the GPU would take ~25 ms per layer instead of the CPU's 68 ms, unaffected by the SSD's reads; the speed then
  needs fewer reads per token (larger chunks, a cache that hits in prompts).
- 2026-12-14 ([energy, heat and the RAM bandwidth](#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14)):
  Qwen4-35B-A3B's decoding threads wait with `wfe` instead of `sched_yield` loops: 1-1.2 W and 8 % of the energy per
  token less, the CPU 6-7 °C cooler, the same speed. The RAM delivers ~55-60 GB/s of its 76.8 GB/s peak, the CPU
  cluster at most 42-43 GB/s (the GPU 55); decoding reads ~2 GB per token at ~20 GB/s on average.
- 2026-12-14 ([replay through verification steps](#qwen4-35b-a3b-the-replay-through-verification-steps-the-prompts-silu-and-tiles-2026-12-14)):
  Qwen4-35B-A3B's verification steps measured with the replay: at the noise floor, but a higher skip weight for the
  drafted tokens costs quality (0.1: KL 0.085 vs 0.057), so it stays off; the prompts' SiLU vectorized and 12-row
  tiles (~+1.6 %, within the noise).
- 2026-12-13 ([verification steps, prompts, memory](#qwen4-35b-a3b-verification-steps-prompts-the-ssds-reads-and-the-memory-2026-12-13)): Qwen4-35B-A3B's prompts ~8 % faster (4096 tokens 90.9 ->
  97.4 t/s, 16k 81.8 -> 88.1 t/s) with bit-identical results (each token quantized once per layer for its experts,
  the hyper-connections' gates from a table); verification steps profiled (8 tokens ~4 times one, nearly all their
  experts), their shared experts with the GEMM kernel; decoding as fast as before. A higher skip weight for drafted
  tokens makes edits 9-10 % faster but is off until its quality can be measured.
- 2026-12-12 ([read-ahead and OpenMP spin](#qwen4-35b-a3b-the-read-ahead-after-the-awaited-reads-openmps-spin-2026-12-12),
  [QSA, PLE and expert selection in C++](#qwen4-35b-a3b-hyper-connections-expert-selection-qsa-and-ple-in-the-decoding-ops-2026-12-12),
  [n-gram step costs](#qwen4-35b-a3b-n-gram-step-costs-and-the-full-benchmark-2026-12-12)) and 2026-12-11
  ([decoding steps without the compiled graph](#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11)):
  Qwen4-35B-A3B decodes with one C++ op per layer instead of the compiled graph's ~20 small ops (now also the QSA
  layers, without their Python), its n-gram drafts priced by the new step costs, and skips only experts below a router
  weight of 0.05 (0.15 had cost measurable quality in long answers), with a 5 GB expert cache (+0.7 GB); the experts' read-ahead
  now waits for the reads that a step waits for: chat 9.5 t/s,
  edits 13.7 t/s, 8.6 t/s at 16k tokens of context, at the quality noise floor. At the old skipping (0.15) and cache
  (4.3 GB) the decoding ops alone took chat 7.4 -> 10.2 t/s and edits 12.9 -> 18.9 t/s (measured so by mistake; the
  quality cost of 0.15 is why the unit no longer uses it).
- 2026-12-11 ([vLLM v0.35.0](#vllm-v0350-2026-12-11)): as fast as v0.34.0 with all three models, the same answers
  within the noise and the same memory, with `renderer-num-workers: 1` (v0.35.0's default of 4 takes ~0.2 GiB more).
  The Gemma rows of the table above are still from v0.34.0.
- 2026-12-10 ([Faster Vulkan shaders](#faster-vulkan-shaders-2026-12-10)): the GEMMs and the attention on the GPU take
  24-36 % less time: prompts 16-26 % faster with E4B (2048 tokens 557 vs 442 t/s, 40k 413-419 vs 346-350 t/s), 17-19 %
  with E2B, 4 % with Qwen4-35B-A3B.
- 2026-12-06 ([Qwen4-35B-A3B](#qwen4-35b-a3b-2026-12-06)): Qwen4-35B-A3B on the CPU, a port of vLLM's CUDA-only
  implementation, with its routed experts (18.4 GB in int4) read from the SSD into a cache of whole experts and its
  41 GB n-gram table memory-mapped: 7.4 t/s in chats and 12.9 t/s in edits (since 2026-12-09: lightly weighted
  experts that are not in the cache are skipped, and n-gram drafts where they pay), 81-89 t/s for prompts, 32k tokens
  of context, and the retrieval answers of the same checkpoint on a GPU.

- Since 2026-12-01 (MTP and the prompts on the GPU), vLLM chats faster than llama.cpp on the GPU (17.1-19.2 t/s with
  3 drafted tokens vs 14.1 t/s) and, since the fast prefill of 2026-12-02, processes prompts faster (16k tokens: 371
  vs 133 t/s; 2048 tokens 407 vs 216-228 t/s), but needs ~2 GiB more memory with the vision and audio towers (~1 GiB without them;
  ~3 GiB before 2026-12-02) for a smaller context (49k vs 64k tokens); it answers as many retrieval questions
  correctly (85-86 vs 85 of 88; 81-83 in earlier runs). [../llama-cpp-frame](../llama-cpp-frame) remains the
  choice next to VR games and for long contexts; this configuration is the faster one when the memory is free. Run
  only one of the two. Before MTP, vLLM generated 10.4 t/s (chat 9.6 t/s).
- It needed a checkpoint and two patches: vLLM's arm64 CPU build runs int4 weights only with KleidiAI's W4A8 kernel
  (int8 activations per token), quantized embeddings have no CPU lookup, and the repacked weights kept the memory of
  the unpacked ones. See [Getting it to run](#getting-it-to-run-2026-11-27).
- vLLM's prompt processing on the CPU (KleidiAI's int8 GEMMs) is 2.6x faster than llama.cpp's CPU backend (68.6 vs
  26 t/s), and for very long prompts on par with llama.cpp on the GPU, whose ubatch is limited to 128 to avoid GPU
  hangs (47.5k tokens at 51.5 t/s vs 64k at 41.6 t/s). With the GPU (2026-12-01), 47k tokens take 149 t/s.
- Memory is the limit: besides the weights (~4.6 GiB), the KV cache and the MTP drafter, the Python processes take
  ~1.5 GiB (two since 2026-12-02: the API server ~0.7 GiB, and the runtime of the engine core with the worker), while
  llama-server is a single C++ process. ~1.1 GiB of `MemAvailable` are left during a 47k-token prompt with SteamVR
  running and the vision and audio towers loaded (~2.2 GiB without them), less than the 3 GiB that the llama.cpp
  presets keep free. Do not run it with a VR game.
- 2026-12-02 ([Memory](#memory-of-the-python-processes-2026-12-02)): the processes use 1.3 GiB less (4.8 vs
  6.1 GiB) at the same speed: the API server held four copies of the 262k-token tokenizer (with its vocab and merges
  in Python, ~1.3 -> 0.7 GiB), the engine core one more that only structured outputs need, and the worker now runs in
  the engine core process (two processes instead of three, -0.5 GiB). Python 3.14 and free-threaded 3.14t would use
  more memory, not less. Structured outputs with MTP crashed the engine core; fixed.
- 2026-12-02 ([Fast prefill](#fast-prefill-of-the-kv-shared-layers-2026-12-02)): the 18 KV-shared layers of E4B
  skip the prompt tokens that are not sampled, as in llama.cpp (vLLM's `kv-sharing-fast-prefill`, allowed with MTP
  by vllm-cpu.patch): prompts 1.7-1.8x as fast (2048 tokens: 321 vs 191-195 t/s, 47k: 252 vs 137-150 t/s), now
  faster than llama.cpp on the GPU at all lengths; generation and memory unchanged, KL divergence well below the noise
  floor.
- 2026-12-03 ([Pipelined prompt chunks](#pipelined-prompt-chunks-2026-12-03)): the two halves of each prompt chunk
  are pipelined over the CPU and the GPU, so that the GPU computes one while the CPU prepares the other: prompts
  15-19 % faster (2048 tokens 380-386 vs 323 t/s, 47k 291 vs 255 t/s), KL divergence within the noise floor, ~0.2 GiB
  less headroom during long prompts. The GPU now quantizes the activations asymmetrically like KleidiAI, and its
  Q @ K^T is 24 % faster (transposed softmax reductions). 2048-token chunks were slower (a commented-out setting).
- 2026-12-03 ([3 drafted tokens](#3-drafted-tokens-and-the-rest-of-a-speculative-step-2026-12-03)): chat 7-10 % and
  edits 25 % faster than with 2, as fast at depth, but 0.11 GiB less headroom (0.80 GiB left during a 47k-token
  prompt): kept at 2, 3 as a commented-out setting. Rejection sampling on the top-k logits and a BF16 top token for
  the drafter save ~3 ms of ~130 ms per step; the lm_head on the GPU was slower in the server (the GPU idles at its
  lowest clock between the steps).
- 2026-12-03 ([Memory of the pipelined prompts](#memory-of-the-pipelined-prompts-2026-12-03)): the pipelined
  prompts' GEMMs write bf16 (the same values) and their intermediate tensors are released early: ~0.1-0.3 GiB more
  headroom during long prompts and prompts 4-6 % faster (16k: 371 vs 350 t/s). With that, **3 drafted tokens are the
  default** (1052-1112 MiB of `MemAvailable` left during a 47k-token prompt, more than 2 left before). The
  temperature on the top-k logits only and other tile sizes of P @ V on the GPU made no measurable difference. The
  lm_head on the GPU ([gpu_power.sh](#the-lm_head-on-the-gpu-2026-12-03)) needs the GPU's clock raised as root, and
  even then it was 1-3 % slower in the server with 3 drafted tokens (2026-12-04): off. With the clock raised, the GPU
  still reads the MLP's matrices more slowly than the CPU, so decoding stays on the CPU. Without the audio tower
  (`limit-mm-per-prompt: {"audio": 0}`, commented out in [config.yaml](config.yaml)), 0.45 GiB more `MemAvailable`
  is left during long prompts.
- 2026-12-06 ([A GEMM micro-kernel for 8 rows](#a-gemm-micro-kernel-for-8-rows-and-long-drafts-at-long-contexts-2026-12-06)):
  a NEON micro-kernel of this repository for tiles of 8 rows x 4 columns, bit-identical to KleidiAI's, issues 17 %
  fewer vector instructions: with up to 7 drafted tokens E4B generates and edits 8 % faster (36.7 t/s), chat 2 %
  (18.3-18.4 t/s, as fast as with up to 3 now), E2B edits 7 %. Beyond 24k tokens of context (E2B: 8k), long drafts
  are slower, as the attention of the verified rows and of the drafter grows with it, so they are capped there. The
  measured peaks: KleidiAI's GEMM ran at 53 % of the CPU's int8 peak, the int8 attention at 77 %, the GPU's GEMM
  shader at 40 % of its ~6 TOPS (both the peak and the suspected cause were wrong, see 2026-12-10).
- 2026-12-05 ([Up to 7 drafted tokens](#up-to-7-drafted-tokens-and-openmp-in-the-vulkan-extension-2026-12-05)):
  the verification of 5-8 rows calls KleidiAI's micro-kernel on blocks of columns that stay in the cache (5-8 rows
  25 % faster), and the drafter continues past 3 tokens only when it is very sure (`FRAME_MTP_LONG_THRESHOLD=0.85`):
  E4B with up to 7 drafted tokens generates 15-20 % faster, edits 21 %, at 16k 6 %, chat 2 % slower; E2B edits 40 %
  and chat 4 % faster. The Vulkan extension was built without OpenMP, so the quantization of the GPU's activations ran
  on one thread: prompts 3-4 % faster with E4B, 4-7 % with E2B. The lm_head on the GPU was 11 % slower with E2B too.
- 2026-12-02 ([E2B](#gemma-4-e2b-qat-2026-12-02)): a configuration for Gemma 4 E2B QAT with the whole 131k context:
  chat 23.9 t/s, prompts 998 t/s, in the same memory as E4B (its int8 per-layer embeddings; int4 ones save
  1.1-1.4 GiB at a small, measurable KL divergence). The int4 lm_head matches a BF16 one (88/88 identical answers)
  and is 17 % faster.
- 2026-12-02 ([Vision, audio and video](#vision-audio-and-video-2026-12-02)): the vision and audio towers are on, and
  video works through the vision tower (up to 32 frames of 70 tokens). PyTorch's BF16 attention made an image take
  6 minutes on this CPU; in FP32 it takes 6.4 s for 1280x960 (llama.cpp: 15 s). Audio requests crashed the engine
  core (a non-contiguous input to oneDNN); fixed. ~0.9 GiB more memory: ~1.1 GiB of `MemAvailable` are left during a
  47k-token prompt, the text speed is unchanged.
- 2026-11-29 ([Improvements](#improvements-2026-11-29)): vLLM's CPU sampler sorted all 262144 logits for every
  token (24 ms); applying the top-k first made chat 13 % faster (9.6 vs 8.5 t/s). An FP8 KV cache, ported to Arm
  ([cpu_attn_quant](cpu_attn_quant/README.md)), halves the KV memory at the same generation speed, but prompts were up to
  16 % slower and the quality slightly worse, so it is off. An int8 embedding, better rounding of the int4 ones,
  pinning the front end and huge pages changed nothing measurable.
- The little cores and the GPU cannot make decoding faster, even with custom code: the int4 weights are already read
  at about the speed the CPU cluster gets from DRAM (~37 GB/s of packed weights in the GEMVs, 44 GB/s for plain
  reads), and the GPU reads
  them only slightly faster; see [Offloading](#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29).
- 2026-11-30 ([Profile](#profile-of-a-decoding-step-2026-11-30)): ~76 % of a decoding step is the int4 GEMVs at the
  DRAM speed. Speculative decoding would be the one large gain (verifying 2-3 tokens costs the GEMVs no more than
  one), but it needs Triton on Arm: with `triton-cpu`'s aarch64 wheel vLLM switches to its regular runner, whose
  sampling kernels did not compile ([Speculative decoding](#speculative-decoding-with-triton-cpu-2026-11-30)). A gated
  GELU split across the threads did not help.
- 2026-11-30 ([int8 KV cache](#int8-kv-cache-2026-11-30)): an int8 KV cache with a scale per token and head (like
  llama.cpp's `q8_0`), with a new attention kernel using the CPU's int8 matrix instructions
  ([cpu_attn_quant](cpu_attn_quant/README.md)), is on: half the KV memory (~0.5 GiB less in all), generation 14 %
  faster at 40k tokens of context and 7 % at 16k, prompts 3-8 % faster, and a KL divergence at the noise floor. A
  prototype GEMV did not read the weights faster than KleidiAI's ([A faster GEMV](#a-faster-gemv-2026-11-30)).
- 2026-12-01 ([Prompt processing on the GPU](#prompt-processing-on-the-gpu-2026-12-01)): the int4 matrix
  multiplications of prompt chunks run on the Adreno 750 through Vulkan shaders of this repository, with int8 dot
  products, reading the same copy of the weights as the CPU (unified memory), while KleidiAI computes a fifth of the
  rows on the CPU: prompts 2.0-2.7x as fast (2048 tokens: 185 vs 69 t/s; 40k tokens: 116 vs 57 t/s), generation and
  memory unchanged, KL divergence 0.0027 against the CPU (noise floor 0.0021).
- 2026-12-01 ([Attention of prompts on the GPU](#attention-of-prompts-on-the-gpu-2026-12-01)): the attention of the
  7 layers without a sliding window also runs on the GPU, over the int8 KV cache, which is now in Vulkan memory, with
  30 % of the tokens on the CPU at the same time: long prompts 14-36 % faster (16k: 170 vs 149 t/s, 47k: 149 vs
  109 t/s), generation and memory unchanged.
- 2026-12-01 ([MTP](#speculative-decoding-with-the-mtp-drafter-2026-12-01)): speculative decoding with Google's
  MTP drafter, added to vLLM's standalone CPU model runner in PyTorch (no Triton needed): chat 66 % faster (15.9 vs
  9.6 t/s), generation 2.4x (23.9 vs 9.9 t/s), 1.6x at 47k tokens of context, with exact rejection sampling;
  ~0.65 GiB more memory. Double-buffered shaders made prompts 2-4 % faster
  ([again](#prompt-processing-and-smaller-questions-again-2026-12-01)); signed dot products, the small layers on the
  CPU and other prefill chunks did not help, the vision and audio towers did not fit yet (they do since 2026-12-02),
  and huge pages fail for fragmented memory.
- Not possible: decoding on the GPU (not faster, see
  [Offloading](#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29)), the NPU, int8 per-layer
  embeddings (not enough memory), and an int8 lm_head (no Arm kernel).

## vLLM v0.36.0 (2027-01-01)

v0.36.0 (2026-12-25) instead of v0.35.0, in the same image tag: the same speed, quality and memory, so no setting
changed. The official image has Python 3.14.11, transformers 5.27.1, and the same PyTorch (2.14.0) and GCC. The size of
our image grows from 4.11 to 4.38 GB.

**Comparison** (`bench_http.py` with one request per test and `quality_http.py` at 8k tokens, both images back to back;
quick runs, not comparable with the README's table; Qwen4 in the order old, new, old, new):

| Model | Test | v0.35.0 | v0.36.0 |
|---|---|---|---|
| E4B | Chat / edits | 20.6 / 58.7 t/s | 20.6 / 59.5 t/s |
| | 32k tokens of context: prompt / generation | 452 / 13.5 t/s | 451 / 13.5 t/s |
| | Image (1280x960), first token | 4.88 s | 4.91 s |
| | Retrieval | 42/44 | 42/44 (44/44 identical, mean KL divergence 0) |
| E2B | Chat / edits | 27.9 / 106.5 t/s | 28.2 / 106.4 t/s |
| | 32k tokens of context: prompt / generation | 1146 / 20.7 t/s | 1141 / 20.9 t/s |
| | Image, first token | 4.42 s | 4.40 s |
| | Retrieval | 39/44 | 39/44 (44/44 identical, 0) |
| Qwen4-35B-A3B | Chat | 7.0, 7.1 t/s | 7.0, 6.8 t/s |
| | Edits | 15.9, 17.4 t/s | 17.6, 18.6 t/s |
| | 30k tokens of context: prompt | 123, 119 t/s | 114, 126 t/s |
| | 30k tokens of context: generation (draft acceptance) | 6.4 (69 %), 6.8 t/s (42 %) | 7.8 (91 %), 6.4 t/s (54 %) |
| | Retrieval | 40/44, 40/44 | 40/44, 40/44 |

- Greedy continuations of prompts of 1-200 tokens are identical for all 200 lengths with E4B and E2B, and so are
  sampled answers with the same seed. Tool calls, structured outputs, images and audio work (E4B
  described one image in other words, as correctly), and prefix caching finds as many tokens. The KV caches hold as
  many tokens as before.
- Qwen4's continuations differ for 126 of the 200 lengths; all 200 of v0.36.0 were read, and none is garbled. It is not
  reproducible: compared with the first run of v0.35.0, its second run gave 38 of 44 identical answers (mean
  KL divergence 0.054), and the two of v0.36.0 39 (0.071) and 40 (0.034).
- vLLM cannot load its compiled models from the cache (`'function' object has no attribute 'finalize_loading'`) and
  compiles them again at every start, with both versions ([TODO](TODO.md)).
- A 20-s video of a moving square got its colour right, but its direction wrong, from both Gemma models with both
  versions.
- The tests of the kernels (`cpu_attn_quant`, `vulkan_gemm`, `qwen4`) give the same errors in both images, at the same
  speed.

**Memory.** Anonymous memory of the API server and the engine when idle, in MiB:

| Model | v0.35.0 | v0.36.0 |
|---|---|---|
| E4B | 1024 + 5324 | 1051 + 5349 |
| E2B | 1026 + 5880 | 1049 + 5873 |
| Qwen4-35B-A3B | 734 + 1627, 733 + 1616 | 752 + 1619, 752 + 1596 |

**Near the maximum context** (one prompt; the KV cache's pages are managed differently in v0.36.0), with the lowest
`MemAvailable` during it:

| Model | Version | Prompt | Generation (draft acceptance) | `MemAvailable` |
|---|---|---|---|---|
| E4B, 47k tokens | v0.36.0 | 420 t/s | 12.2 t/s | 2999 MiB |
| E2B, 129k tokens | v0.36.0 | 581 t/s | 9.6 t/s | 3473 MiB |
| Qwen4-35B-A3B, 129.5k tokens | v0.35.0 | 116 t/s | 8.4 t/s (89 %) | 2294 MiB |
| | v0.36.0 | 120 t/s | 6.9 t/s (56 %) | 2318 MiB |

Qwen4 was slower on this day than in the README (chat 6.8-7.1 instead of 9.0-9.2 t/s, 129.5k-token prompts 116-120 instead of
139 t/s), with both versions alike, so the cause is not the update. Chats with up to 512 tokens, as in the README's
runs, gave 7.3 and 7.5 t/s with v0.36.0. The same as on 2026-12-23: the image (the one of v0.35.0), the server's
configuration, the kernel, the clock limits and the draft acceptance (53 %). The cause is not known. The SSD is
suspected: four parallel `O_DIRECT` readers (`dd`, 2 MiB blocks) got 3.0 GB/s from the experts' files, against
3.8-4.2 GB/s in [a test of 2026-12-14](#qwen4-35b-a3b-the-prompts-expert-reads-and-the-experts-gemms-on-the-gpu-2026-12-14),
which read in another way. Gemma 4, which does not read the SSD, is as fast as before. SteamVR was running (~10 % of a core).
The generation speed of a single long request follows the draft acceptance, which differs from run to run.

**The port** of [vllm-cpu.patch](vllm-cpu.patch), the patches of [cpu_attn_quant](cpu_attn_quant/README.md) and the
modules of `agx_ai/vllm/frame`. What was not only a moved line:

- vLLM moved its NEON files to `csrc/cpu/neon/`. The image now has a variant of vLLM's C++ extension for SVE2 with
  128-bit vectors, which vLLM loads on this CPU instead of the NEON one. It replaces all of vLLM's own kernels in use (e.g. the
  convolutions, and the sampler for requests without a top-k); the extensions of this directory stay NEON.
- Gemma 4's fast prefill now computes only the keys and values of the last layer that writes the KV cache, but only
  with an unquantized cache. The pipelined prefill (`frame_prefill.py`) is used only without this split, as with our int8
  cache ([TODO](TODO.md)).
- The Gated DeltaNet rule gets two new arguments for checkpoints of its state, which the CPU version refuses. vLLM does
  not request them for this model.
- The ring of the QSA indexer's raw keys is now rounded up to a power of two: 32 instead of 20 tokens with 15 drafts. It
  divides the blocks of both KV cache types, so a BF16 cache no longer limits the drafts to 7.

## Gemma 4: n-gram drafts while a request copies (2026-12-23)

**Edits 57 % (E4B) and 77 % (E2B) faster**, about twice as fast after 32k tokens of code, chats the same. In an edit,
most of the output is a copy of the context, and the MTP drafter ran up to 7 times per step to guess it. Now, while a
request copies, the drafts are the tokens after the longest match of its last 2-8 tokens
([ngram_match](#qwen4-35b-a3b-better-n-gram-drafts-2026-12-23), as for Qwen4-35B-A3B): no drafter steps, more of the
drafts accepted (97 instead of 93 %), and up to 31 of them. Otherwise the drafter drafts up to 7 as before. The drafts
are verified as before, so they do not change the distribution of the output.

Each request checks what the lookup proposes against the tokens that follow, also in the drafter's steps, and keeps an
estimate p of their acceptance. It switches to the copy when at least `FRAME_MTP_NGRAM_MIN_DRAFTS` (12) tokens are all
right with a probability of `FRAME_MTP_NGRAM_CONFIDENCE` (0.5 in [vllm.container](vllm.container), 0: off), i.e. at p >=
0.944. `FRAME_MTP_MAX_DRAFTS=7` keeps the drafter's limit, and `num_speculative_tokens` is now the copy's.

Generation in t/s (one value per start, the image of c02015e, the new `cpu_mtp.py` mounted for the copies, with a
minimum of 4 drafts unless noted):

| Test | MTP only (before) | Copies up to 7 | Up to 15 | Up to 23 | **Up to 31** |
|---|---|---|---|---|---|
| E4B edit | 37.9 / 37.6 / 37.6 / 37.4 | 48.3 / 47.8 | 56.4 / 56.0 / 55.2 | 60.1 | **61.4 / 59.1 / 58.6 / 58.4** |
| E4B edit after 6400 tokens of code | 33.6 / 33.3 | 44.3 / 43.9 | 51.2 / 50.8 | 53.9 | **55.5** |
| E4B edit after 32000 tokens of code | 22.8 | | 39.3 | | **44.4 / 44.0** |
| E4B chat | 19.1 / 19.1 | 19.0 / 18.9 | 19.1 / 18.9 | | |
| E2B edit | 56.0 / 55.6 / 55.5 | | 93.9 / 93.3 / 92.7 | | **98.5 / 98.9 / 97.1** |
| E2B edit after 6400 tokens of code | 41.3 / 40.5 | | 83.9 / 83.4 | | **91.5** |
| E2B edit after 32000 tokens of code | 30.5 | | 57.1 | | **64.5 / 64.7** |
| E2B chat | 28.6 / 28.6 | | 28.5 / 28.2 | | |

**Questions about code** copy little, and there the first runs looked slower in E4B (16k tokens of context: 15.2 vs
15.8 t/s), so stricter minimums were compared (up to 31 tokens). The differences are noise, as the variants change
places between the context lengths; 12 costs nothing in edits, so it is the default:

| E4B | MTP only | Minimum 4 | Minimum 8 | **Minimum 12** |
|---|---|---|---|---|
| 6.4k-token code context | 15.9 | 17.1 | 16.5 | 16.5 |
| 16k-token code context | 15.3 / 15.8 | 14.9 / 15.2 / 15.3 | 15.4 | 16.5 |
| Edit | 37.4 | 58.4 | 59.2 | 58.8 |

E2B's 16k-token code context: 22.7 / 22.7 with up to 31, 23.8 with up to 15, 22.2 t/s with MTP only.

**The final configurations** (the image built from 5b767a7, without mounts; single runs, E2B's long tests with one
request each):

| Test | E4B | E2B | Qwen4-35B-A3B |
|---|---|---|---|
| Chat | 19.8 t/s | 29.3 t/s | 9.1 t/s |
| Prompt of 2048 tokens | 541.1 t/s | 1463.6 t/s | |
| 16k-token code context | prompt 480.5, generation 15.2 t/s | prompt 1288.8, generation 20.6 t/s | |
| Nearly full context (47025 / 129025 tokens) | prompt 397.7, generation 12.6 t/s | prompt 568.1, generation 11.2 t/s | |
| Edit | 57.9 t/s | 97.4 t/s | 19.6 t/s, after 6400 tokens of code 18.8 t/s |

A copy that runs into the end of the context (E4B with `max-model-len` 8192) stops at exactly 8192 tokens, and all of
it is right.

## Qwen4-35B-A3B: up to 15 n-gram drafts (2026-12-23)

**Edits 6-10 % faster** with up to 15 instead of 7 drafted tokens (`num_speculative_tokens: 15`), chats the same. The
better drafts below are nearly always right in edits, so the limit of 7 cut most copies short. The whole-layer decoding
ops now take up to 16 tokens (`kMaxRows` of `decode_step.h`, `MAX_VERIFY` of `spec.py`,
`FRAME_QWEN4_DECODE_TOKENS`).

The cost of a step (medians of 4315 steps in chats and edits with random draft lengths), now the default of
`FRAME_NGRAM_STEP_COSTS`:

| Tokens of the step | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| ms | 115 | 167 | 261 | 353 | 442 | 521 | 586 | 670 | 708 |
| Relative | 1 | 1.46 | 2.28 | 3.08 | 3.85 | 4.55 | 5.11 | 5.85 | 6.17 |

In the server (the image of 6859c3b with the changed files mounted, alternating, two starts each):

| Test | Up to 7 drafts | Up to 15 drafts |
|---|---|---|
| Edit | 18.5 / 18.2 t/s | **19.9 / 19.1 t/s** |
| Edit after 6400 tokens of code | 17.6 / 17.2 t/s | **19.2 / 18.9 t/s** |
| Chat | 9.0 / 9.0 t/s | 9.2 / 9.0 t/s |

99 % of the drafts were accepted in the edits in all runs. The simulation had promised 18-22 % for the edits; why the
server gains only about half of it was not examined.

**Quality:** the replay through verification steps, two runs each with the same library: with 15 drafts mean KL 0.0707 /
0.0726, NLL 0.2124 / 0.2117; with 7 drafts 0.0701 / 0.0671 and 0.2239 / 0.2027; earlier runs with the NVFP4 cache
0.067-0.072 and 0.202-0.221. The tests of the QSA ops now cover 16 rows and pass.

**The full benchmark** (the image built from c02015e, without mounts; its library passes the four tests of the QSA ops;
single runs, so differences of ~5 % to the 6859c3b image below are within the noise):

| Test | Prompt | Generation |
|---|---|---|
| Prompt of 4096 tokens | 187.3 t/s | |
| Chat (6 requests) | | 9.0 t/s (8.8-9.1) |
| 6.4k-token code context | 133.5 t/s | 8.3 t/s |
| 16k-token code context | 126.8 t/s | 8.5 t/s |
| 129.5k-token code context (one request) | 138.9 t/s | 7.6 t/s |
| Edit | 130.4 t/s | 19.2 t/s (18.8-19.7) |
| Edit after 6400 tokens of code | 130.3 t/s | 19.0 t/s (18.3-19.5) |

At least 1.4 GiB of `MemAvailable` at 129.5k tokens, 1.7 GiB in the other tests.

**Older images:** they keep the recurrent states of steps of up to 8 tokens only, so with 15 drafts, rejected tokens
would stay in the states without an error. The model now refuses more drafts than it can roll back. With a BF16 cache,
the indexer's ring (20 keys with 15 drafts) would not divide the 1152-token blocks: use up to 7 there (not tested).

## Qwen4-35B-A3B: better n-gram drafts (2026-12-23)

**Edits 14.4 -> 18.4 t/s (+27 %)**, 99 instead of 85 % of the drafts accepted, the same speed in chats. The output does
not change, only the guesses that the model verifies. Up to now, the proposer copied from the latest earlier occurrence
of the last 2-4 tokens, often the wrong one of several places in a file. Now:

- **The longest match of up to 8 tokens** (`prompt_lookup_max` 8 instead of 4), and
- **of equally long matches, the one nearest to where the last copy would go on**, so that a copy continues in place;
- the acceptance estimates move more slowly (`FRAME_NGRAM_RATE` 0.1 instead of 0.2);
- the lookup filters the candidates backwards from the last token instead of comparing windows once per length: 0.1-0.2
  ms at 130000 tokens for any length (4 tokens 0.2-0.4 ms before, 12 would have taken up to 3.7 ms).

The policies were compared **offline**: the server's tokens of 6 chats, 6 code contexts and 6 edits (1024 to 2239 tokens
each) recorded once, then each policy replayed on them with the measured step costs in seconds. Generation speed
relative to no drafts:

| Policy | Chats | Code contexts | Edits | Edits of 12 other files (synthetic) |
|---|---|---|---|---|
| Latest match of up to 4 tokens (before) | 1.018 | 1.018 | 1.82 | 1.62 |
| Latest of up to 12 tokens | 1.018 | 1.026 | 2.15 | 1.94 |
| Nearest of up to 4 tokens | 1.021 | 1.030 | 2.18 | 2.01 |
| **Nearest of up to 8 tokens, rate 0.1 (now)** | 1.022 | 1.035 | 2.17 | 2.02 |

So with n-gram drafts, chats and questions about code gain only 2-4 % over no drafts at all. Separate estimates for the
first and the later drafts, other priors, and minimum matches of 1 or 3 tokens changed less than 1 %.

In the server (the image of 6859c3b, the new `cpu_mtp.py` mounted, alternating):

| Test | Before | Now |
|---|---|---|
| Edit | 14.4 / 14.5 t/s, 84.8 % accepted | **18.4 / 18.4 t/s**, 99.0 % accepted |
| Chat | 9.3 / 9.1 t/s | 9.1 / 9.1 t/s |

## Qwen4-35B-A3B: the attention and the indexer at long contexts (2026-12-22)

Prompts and edits slowed down with the context since it grew to 131072 tokens. The kernels of the QSA layers
([qwen4_ops.cpp](qwen4/qwen4_ops.cpp), [decode_step.h](qwen4/decode_step.h)) now keep the prompt speed nearly constant
up to 102k tokens. `test_qsa_scores.py`, `test_qsa_scores_mmla.py`, `test_qsa_nvfp4.py` and `test_qsa_attention.py`
pass, the attention of NVFP4 rows still bit-identical to BF16 on the dequantized rows.

**In the server** (the published image against the new library mounted into it, the unit's settings, alternating
servers; a first run of the old library was discarded, as a type check ran next to it):

| Test | Old | New |
|---|---|---|
| Edit after 102k tokens: prompt | 119.3 t/s | **140.8 t/s** (+18 %) |
| Edit after 102k tokens: generation | 11.7 t/s (11.6-11.8) | **12.4 t/s** (12.3-12.6) |
| 16k-token code context: prompt | 136.4 / 137.6 t/s | 139.9 / 143.1 t/s |
| 16k-token code context: generation | 8.5 / 8.2 t/s | 8.2 / 8.3 t/s |
| Edit (2.3k tokens): generation | 14.1 / 14.3 t/s | 14.7 / 14.8 t/s |
| Edit (2.3k tokens): prompt | 139.0 / 130.2 t/s | 130.3 / 131.6 t/s |
| Chat | 8.8 / 9.0 t/s | 8.9 / 9.0 t/s |

At 102k tokens it is one server each with two requests; the others are two servers each. Chat and the generation at 16k
are unchanged within the noise.

**What changed** (test programs, 2304 query rows for prompts, NVFP4):

- **The prompts' attention read its packed copy in random order.** The loop over a query's 512 selected groups jumped
  through ~128 MiB per KV head, with the 8 value blocks of a group far apart. Now a group's values are contiguous (2
  KiB), the products run over blocks of 4 groups, the next groups are prefetched when more than 2048 are packed, and
  the copy is in transparent huge pages (~10 % of the gain). Per layer and chunk: 847 -> 416-426 ms at 126k tokens,
  768 -> 354 ms at 60k, 354 -> 214 ms at 18k, 130 -> 135 ms at 4.4k (all in the cache). Blocks of 8 or 16 groups were
  4-8 % slower at depth. The decoding of NVFP4 into BF16, suspected before, was not the cost.
- **`qsa_select`** compares only the groups above a threshold estimated from a sample of the scores: 116 -> 36-39 ms at
  32768 groups, 38 -> 28-30 ms at 8192, the same selection.
- **The indexer's scores while decoding** (`qsa_scores`) use BFMMLA with the queries rounded to bf16, as the prompts'
  do. Scores and selection of the 10 layers per step at 129k tokens: 6.9 -> 2.9 ms for 1 token, 48 -> 6.1 ms for 8.
- **Verification steps use the BFMMLA attention** (`FRAME_QWEN4_QSA_MMLA_MIN_ROWS` 2 instead of 9), with its pack
  buffers kept between the calls. Per step of 10 layers: 10.3 -> 7.4 ms for 2 tokens, 24.1 -> 7.4 for 5, 42.6 -> 10.7
  for 8. Single tokens stay on `attend_chunk` (5.5 ms against 7.2): the
  [comparison of 2026-12-21](#qwen4-35b-a3b-an-nvfp4-kv-cache-for-131072-tokens-2026-12-21) that turned BFMMLA off for
  all decoding had measured only those.

**The n-gram drafts' step costs again** (random draft lengths, 6000 steps in chats, 16k-token code contexts and edits):

| Tokens per step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| ms, median | 116 | 169 | 211 | 256 | 306 | 343 | 382 | 418 |
| Relative cost, now | 1 | 1.46 | 1.81 | 2.20 | 2.63 | 2.95 | 3.29 | 3.59 |
| Relative cost, 2026-12-12 | 1 | 1.49 | 1.85 | 2.45 | 2.74 | 3.06 | 3.17 | 3.59 |

These are whole steps (from one proposal to the next); the earlier ones were `model.forward` alone. The relative costs
are about the same at 16k tokens of context as in chats. The new values are the default of `FRAME_NGRAM_STEP_COSTS`. By
calculation they gain 1-7 % at a few acceptance rates and nothing at the others, so no speedup was measured or is
claimed.

**Quality: the replay through verification steps** ([qwen4/replay.py](qwen4/replay.py) `--drafts`, 2100 tokens, two
runs per server):

| Server | Mean KL | Top token changed | NLL of the reference |
|---|---|---|---|
| NVFP4, old kernels | 0.0700 / 0.0721 | 6.3 / 6.6 % | 0.2206 / 0.2161 |
| NVFP4, new kernels | 0.0711 / 0.0671 | 6.7 / 6.0 % | 0.2170 / 0.2019 |
| BF16, old kernels | 0.0579 / 0.0606 | 6.0 / 6.1 % | 0.2022 / 0.2016 |

- The new kernels cost nothing measurable.
- **The NVFP4 cache does move the distributions a little**, which the retrieval test of 2026-12-21 did not show. The
  reference is the BF16 model's own greedy text, so this is the distance from BF16, not a measure of worse answers. For
  comparison, skipping the drafted tokens' experts below a weight of 0.1, which was rejected, had a mean KL of 0.085.

**Quality: retrieval** (88 questions at 8k and 28k tokens, top-10 log-probabilities, the GPU share of the experts off):
old kernels 79 right; the new kernels against them 82 right, mean KL 0.0228, 8 top tokens changed; a second server with
the old kernels 82 right, 0.0223, 7. So the indexer's scores on bf16 queries are at the noise floor.

**The full benchmark** (2026-12-23, the image built from 6859c3b without mounts, whose library passes the four tests
above) against the last one. These are single runs a day apart, so the comparison at the top of this section is the
better evidence for the kernels:

| Test | 2026-12-22 | 2026-12-23 |
|---|---|---|
| Chat (12 requests) | 8.9 t/s | 9.2 t/s (8.8-9.7) |
| Prompt of 4096 tokens | 174.8 t/s | 178.7 t/s |
| 6.4k-token code context | prompt 128.3, generation 8.1 t/s | prompt 134.9, generation 8.4 t/s |
| 16k-token code context | prompt 123.8, generation 7.7 t/s | prompt 131.6, generation 8.3 t/s |
| 129.5k-token code context (one request) | prompt 119.2, generation 7.0 t/s | prompt 132.6, generation 7.9 t/s |
| Edit | 13.4 t/s | 14.7 t/s (14.3-15.1) |

At least 1.8 GiB of `MemAvailable` was left, also during the 129.5k-token request.

## Qwen4-35B-A3B: an NVFP4 KV cache for 131072 tokens (2026-12-21)

The K/V of the 10 QSA layers in Qwen4's QAT NVFP4 format instead of BF16 (`kv-cache-dtype: nvfp4` in
[config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml)): per head and token, 128 bytes of E2M1 pairs and 16 E4M3
scales (one per 16 values) for K and the same for V, 288 instead of 1024 bytes. This is the format the model was
trained with, and the one the T480 ([../vllm-t480](../vllm-t480/changelog.md#nvfp4-kv-cache-2026-12-20)) and the L14
([../vllm-l14](../vllm-l14/README.md)) use. **1088 MiB hold 137029 tokens** (BF16: 1 GiB held 37941), so
**`max-model-len` is 131072 instead of 32768**, for 64 MiB more memory.

**The cache** ([qwen4_ops.cpp](qwen4/qwen4_ops.cpp), [qsa.py](../agx_ai/vllm/frame/qwen4/qsa.py)):

- `qsa_prepare` writes the rows. They are bit-identical to vLLM's `_store_qat_row`, i.e. to the reference quantizer of
  [../tests/vllm/patches/test_vllm_qsa_nvfp4.py](../tests/vllm/patches/test_vllm_qsa_nvfp4.py), including all-zero, tiny, huge, infinite and NaN
  groups ([qwen4/test_qsa_nvfp4.py](qwen4/test_qsa_nvfp4.py)).
- The attention kernels decode the rows exactly: an E2M1 value (2 significant bits) times an E4M3 scale (4) fits in
  BF16 (8). The E2M1 codes go through a NEON table lookup (`vqtbl1q_s8`, the values x 2 as int8) and are then scaled.
  The BFMMLA kernel decodes when it packs the rows; the float32 one (`attend_chunk`) decodes per row. Both give results
  bit-identical to the BF16 kernels on the dequantized cache.
- **The block size.** vLLM sizes the hybrid block from the first attention backend in layer order, so that an
  attention page equals a page of the Gated DeltaNet's state (2.1 MB per layer). That backend was the indexer's cache,
  which counted NVFP4 rows as FP8 bytes (2176-token blocks, rejected by the ring of raw keys, which needs a multiple of
  12). Now the attention layer registers before its indexer's caches, and `Qwen4ExpCPUQSABackend.customize_spec` gives
  the NVFP4 page (288 bytes per head and token). The blocks are 3840 tokens (BF16: 1152). Consequences:
  - prefix-cache hits land on block boundaries, every 3840 instead of 1152 tokens (finer with `prefix-match-unit`,
    below);
  - the prompts' chunks alternate between 2304 and 1536 tokens;
  - `block-size: 4608` (two whole 2304-token chunks per block) needs 2 % more memory for 131072 tokens and was not
    measured.

  A first try with `MultipleOf(48)` kernel blocks (for the ring) made the BF16 blocks 1056 tokens, so BF16 prompts
  ran in chunks of 2112. `MultipleOf(16)` keeps vLLM's 128-token alignment: 1152 (BF16) and 3840 (NVFP4), both
  divisible by 12.
- The indexer's compressed keys stay BF16 (the T480 has them in FP8: a later step, ~3 % of the cache here).

**Long contexts.** The prompt chunks at depth showed costs that grow with the context, independent of the cache's type:

- **The indexer's scores** (the sum over 4 heads of `relu(q . key)` for every compressed key): a float32 einsum with a
  `[rows, heads, groups]` intermediate took 0.62-0.87 s per layer of a 2304-token chunk at 131072 tokens (32768
  groups), ~8 s per chunk. `qsa_scores_mmla` uses BFMMLA with the ReLU and the head sum in registers and writes only
  `[rows, groups]`: **0.11 s** (2304 queries x 32768 groups; 8192 groups 0.18 -> 0.03 s). The queries are rounded to
  bf16; the keys are already bf16 in the cache. Its sums equal float32 products of the rounded queries within 3e-7.
  Against float32 queries, 99.85 % of the selected groups are the same on random data
  ([qwen4/test_qsa_scores_mmla.py](qwen4/test_qsa_scores_mmla.py)); in the server, see the quality below.
- **`qsa_select`** (the 512 best groups per query): `nth_element` on 64-bit keys (the scores' float bits, which order
  as integers since they are >= 0, and the inverted group index for the ties) instead of comparing through the
  scores. 0.19 -> 0.145 s per layer at 32768 groups, the same selection (ties to the lower group).
- **The BFMMLA attention's pack:** it copied every group up to the highest one selected into BF16, the instructions'
  layout, for each layer and chunk. At depth the queries of a chunk select nearly all groups together (15199 of 15552
  at 60k tokens, from the debug output of `FRAME_QWEN4_DEBUG_TIMING`). It now packs only the selected groups and one
  KV head at a time: ~128 instead of ~256 MiB per call at 131072 tokens.
- **The RoPE table** (`max_model_len` rows of 64 floats) was converted to float32 once per QSA layer: one shared copy
  saves ~290 MiB at 131072 tokens (9 copies of 32 MiB).

**Decoding and verification steps with BFMMLA: not kept.** Steps of 1-8 query rows use `attend_chunk` (float32 FMAs,
each row reading its ~2051 selected rows). Since their selections are aligned groups of 4 tokens too, the BFMMLA kernel
can take them (`FRAME_QWEN4_QSA_MMLA_MIN_ROWS=1`; the default 9 keeps them on `attend_chunk`), packing the rows once for
all of them on all threads. In [qwen4/test_qsa_nvfp4.py](qwen4/test_qsa_nvfp4.py), per layer over 2051 tokens:

| Rows | BF16: `attend_chunk` | BF16: BFMMLA | NVFP4: `attend_chunk` | NVFP4: BFMMLA |
|---|---|---|---|---|
| 1 | 1.26 ms | 0.71 ms | 1.49 ms | 1.12 ms |
| 8 | 7.78 ms | 2.95 ms | 9.37 ms | 3.51 ms |

In the server, it was slower: generation in the full benchmark's code contexts was 17-20 % below BF16's, beyond what the
drafts' acceptance explained, so it was measured without drafts (a 16k-token code context, three contexts per server,
one after the other, without SteamVR):

| Server | Prompt | Generation |
|---|---|---|
| BF16, the image of cbf7b13 | 138.5 t/s | **7.9 t/s** (7.8-8.0) |
| NVFP4, `attend_chunk` (the default) | 139.3 t/s | **7.9 t/s** (7.7-8.1) |
| NVFP4, BFMMLA | 132.3 t/s | 7.2 t/s (7.1-7.3) (a first server of this arm was removed by the memory watchdog at 699 MiB `MemAvailable`, ~5 min after a server in the middle of a 121k-token prompt had been removed: a disturbed run of unknown cause, repeated) |
| NVFP4, BFMMLA with its pack buffers kept between calls (not zero-filled, ~2 MiB per head and layer while decoding) | 132.9 t/s | 7.6 t/s (7.3-7.9) |

So NVFP4 costs nothing per decoding step, and BFMMLA decoding stays off. The pack buffers' allocation explains about
half of the gap (with `TCMALLOC_AGGRESSIVE_DECOMMIT`, each call takes its memory from the system again); the rest was
not investigated (with one row, the attention itself runs on one thread per KV head).

**Speed** (16k-token code context, three contexts per server, the unit's settings, test servers on the image of
cbf7b13 with the new library and module mounted, one after the other):

| Server | Prompt | Generation (draft acceptance) |
|---|---|---|
| BF16, the image's code | 134.3 t/s | 7.3 t/s (41 %) |
| BF16, the new kernels with BFMMLA decoding | 138.3 t/s | 6.8 t/s (49 %) |
| NVFP4, the new kernels with BFMMLA decoding | 134.8 t/s | 6.4 t/s (36 %) |
| NVFP4, `attend_chunk` decoding and 3744-token blocks (`MultipleOf(48)`) | 126.4 / 135.6 t/s | 7.2 / 7.2 t/s (41 / 48 %) |

All generation speeds of this day were lower than on 2026-12-16/17 (16k: 8.6-9.0 t/s),
including the image's own code. SteamVR was running, and `MemAvailable` without vLLM was ~8.9 GiB instead of
10.5-12.5 GiB.

A 64k-token code context (NVFP4, with the scores in BFMMLA, before the faster `qsa_select` and the per-head pack,
`FRAME_QWEN4_DEBUG_TIMING` on, SteamVR running): prompt **112.6 t/s**, generation 6.8 t/s. The QSA attention's prompt
calls took 224 ms per layer at ~20k tokens and 326 ms at ~60k (the pack grows with the context), the scores 3-4 ms per
256-row run.

**Quality** (retrieval at 8k and 28k tokens, 88 questions, top-10 log-probabilities, the GPU share of the experts off,
test servers one after the other):

| Server | Right | Against | Mean KL | Top-token flips | Same answers |
|---|---|---|---|---|---|
| R0: BF16, the image's code | 80/88 | | | | |
| R1: BF16, the new kernels | 81/88 | R0 | 0.024 | 7 | 81/88 |
| R2: BF16, the new kernels, a second server | 80/88 | R1 | 0.040 (the noise floor) | 9 | 79/88 |
| R3: NVFP4, the new kernels | 79/88 | R1 | **0.030** | 10 | 78/88 |
| NVFP4 with `prefix-match-unit: 384` (8k only) | 38/44 | R1 | 0.048 (R2 at 8k: 0.065) | 6 | 38/44 |

R1-R3 ran with BFMMLA decoding (since not kept; the retrieval test's requests carry log-probabilities and get no
drafts, so their steps had one row each), so R3 against R1 is NVFP4 alone. NVFP4 moves the answers' distributions less
than a second BF16 server does (0.030 vs 0.040 mean KL, as many flips
and right answers), as on the T480 (0.039 against FP8, 2-3 times its noise floor) and the RTX A4000. (**Correction,
2026-12-22:** the replay test, which is more sensitive, does see NVFP4: mean KL 0.067-0.072 instead of 0.058-0.061
against the BF16 reference, [above](#qwen4-35b-a3b-the-attention-and-the-indexer-at-long-contexts-2026-12-22).) The new kernels
(the indexer's queries in bf16 in prompts, BFMMLA decoding) against the image's code: 0.024, also within the noise.

**Prefix caching.** The NVFP4 run took 737 / 1375 s for the 44 questions at 8k / 28k tokens instead of 348 / 629 s:
each question's context was reused only up to the last 3840-token block boundary, so ~2.5k tokens of it were computed
again (at 1152-token blocks ~600). vLLM v0.35.0's `prefix-match-unit` lets hits land on a finer grid inside a block,
and keeps the Gated DeltaNet's state at the prompt's last point of that grid. With `prefix-match-unit: 384`, the 8k
questions took 343 s, as with BF16, and the answers stayed within the noise floor (a wrong state from a hit inside a
block would have moved them far more: all but the first question start from such hits).

**Long contexts, end to end** (the committed configuration, the final code mounted, without SteamVR, 2026-12-22):

| Test | Result |
|---|---|
| One request with a 129537-token code context (`bench_http --tests depth --depth 129500 --long-requests 1`) | prompt **119.2 t/s** (18 min), generation **7.0 t/s**, lowest `MemAvailable` 1.65 GiB |
| Retrieval at 60437 tokens, 12 questions | **12/12**; each question after the first reused 60288 tokens (the 384-token grid), ~5 s each; 595 s in all |
| Retrieval at 120622 tokens, 20 questions, the image built from 4c49caf (no mounts, the unit's settings) | **20/20**; each question after the first reused 120576 tokens, ~4 s each; 1278 s in all; lowest `MemAvailable` 1.48 GiB |
| Retrieval at 120247 tokens, 6 questions | **5/6**; the questions reused 120192 tokens each (logged for three; the 1132 s in all leave no room for a recompute); lowest `MemAvailable` 1.70 GiB |

The prompt speed falls from ~125-130 t/s at 6-16k to ~119 t/s on average over 129.5k tokens; the BFMMLA attention's
pack grows with the context (see the [TODO](TODO.md)).

**A prefix-cache miss near the full context, not reproduced.** In a first retrieval run at 120k tokens (2026-12-21, 44
questions, with SteamVR and BFMMLA decoding), the cache's counters after six requests (483072 tokens hit = 4 x 120192
+ 2304) showed the first one computing the context, four reusing all of it, and the sixth reusing only its first 2304
tokens (one prompt chunk): it computed ~119k tokens again (>9 min). The
pool holds ~137k tokens (36 attention blocks of 3840), and a ~121k-token request takes 32 of them plus the Gated
DeltaNet's blocks, so a new request's blocks may evict a cached checkpoint of the context. The runs above had no miss
in 24 more requests (5 and 19 reuses of the whole context). If it shows again: more KV memory (~22 MiB per block of
3840 tokens) or a smaller `max-model-len` would leave more room.

**The image** built from 4c49caf (`podman build -t vllm-frame -f vllm-frame/Dockerfile .`), without mounts and with the
committed configuration: 137029 KV tokens in blocks of 3840, [qwen4/test_qsa_nvfp4.py](qwen4/test_qsa_nvfp4.py)
passes against its own library, chat 9.2 t/s, and the 120k retrieval above.

**The full benchmark** (`bench_http --tests generation prompt chat depth edit --repeat 2 --prompt-tokens 4096 --depth
6400 16000`, the unit's settings, the benchmark and the memory watchdog pinned to the little cores 0-2), the committed
configuration (the final code mounted into the image of cbf7b13) against the BF16 configuration on the image of cbf7b13,
back to back on 2026-12-22 without SteamVR:

| Test | BF16, 32768 tokens (image of cbf7b13) | **NVFP4, 131072 tokens** | 2026-12-17 (BF16, with SteamVR) |
|---|---|---|---|
| Generation, 256 tokens | 10.4 t/s | 9.5 t/s | |
| Prompt, 4096 tokens | 178.3 t/s | 174.8 t/s | 185.6 / 192.3 t/s |
| 6.4k-token code context: prompt / generation | 125.2 / 7.9 t/s | 128.3 / **8.1** t/s | 136.3 / 132.4, 8.7 / 9.1 t/s |
| 16k-token code context: prompt / generation | 125.4 / 7.9 t/s | 123.8 / **7.7** t/s | 134.9 / 130.4, 8.5 / 8.6 t/s |
| Chat | 8.6 t/s | **8.9** t/s | 9.3 / 9.4 t/s |
| Edits: prompt / generation | 121.5 / 13.6 t/s | 128.4 / **13.4** t/s | 130.7 / 126.2, 14.5 / 14.3 t/s |
| Lowest `MemAvailable` | 1.32 GiB | 1.58 GiB | 2.1 / 2.3 GiB |

The same within the noise. These servers ran one after the other without the cooling pauses (below 60 °C) of the
earlier sections, which may explain why the image of cbf7b13 measured less than on 2026-12-17 (chat 8.6 vs 9.3-9.4,
prompt 178 vs 185-192 t/s). On the evening before (with SteamVR, and BFMMLA decoding in the NVFP4 server) the same pair
measured chat 8.4 / 8.0, the code contexts' generation 8.5 / 6.8 and 8.1 / 6.7, edits 13.0 / 13.3 t/s: the lower
generation of that NVFP4 server was BFMMLA decoding (see above), which led to the no-draft comparison.

## Qwen4-35B-A3B: the gated norm inside gdn_prefill (2026-12-17)

The next tasks of the section below, each worth ~1 % or less of a prompt chunk.

**The Gated DeltaNet's gated RMSNorm inside `gdn_prefill`** (`gdn_prefill_norm` of
[qwen4_ops.cpp](qwen4/qwen4_ops.cpp), `forward_cpu_norm` and the op `frame_qwen4_gdn_attention_core_norm` of
[gdn.py](../agx_ai/vllm/frame/qwen4/gdn.py); `FRAME_QWEN4_GDN_NORM=0` restores vLLM's order): the norm of each head's
output row (rsqrt of the mean square, the weight, the sigmoid of `z`) on the float32 row while it is in the cache, written
straight into vLLM's output buffer, which then needs no zeroing (vLLM's copy into it becomes a copy onto the same
memory, which PyTorch skips). The compiled graph ran the norm as its own kernel, two passes over the bf16 output (6.5 ms
per layer of 2304 tokens), after zeroing the buffer. The op takes `z` as a view of the input projection's output and
vLLM's layer through the forward context; a thread-local job tells `chunk_gated_delta_rule_torch` which rows of the
buffer its prompt tokens are (batches with draft tokens and decoding steps get vLLM's norm afterwards).

| | Test program, 1152 tokens per layer | Against float64 (float32 / BF16 products) |
|---|---|---|
| `gdn_prefill`, then the norm (PyTorch eager; Inductor's kernel ~3.3 ms) | 16.3 + 10.2 ms | 2.33e-3 / 3.24e-3 |
| `gdn_prefill_norm` | 18.0 ms | **1.66e-3** (the bf16 rounding of the exact result) / **2.80e-3** |

The separate norm's input was the output rounded to bf16, so the fused one is more accurate. A reciprocal estimate with
two Newton steps instead of the division in the sigmoid was no faster (18.4 ms): the norm's cost is reading `z`, a
strided view.

In the server (16k-token code context, one request, test servers alternating, the extension and gdn.py mounted):

| Arm | Run 1 | Run 2 |
|---|---|---|
| The separate norm (`FRAME_QWEN4_GDN_NORM=0`) | 157.6 t/s | 155.0 t/s |
| The fused norm | 159.1 t/s | 155.2 t/s |
| The fused norm and q k^T, k k^T in BF16 too (`FRAME_QWEN4_GDN_BF16=2`) | 145.3 t/s | 155.8 t/s |

+0.6 %, within the noise (the expected ~1 %). `FRAME_QWEN4_GDN_BF16=2` gave nothing measurable in the server (28 vs
32 ms per layer in the test program) and stays off.

Retrieval at 8k (logprobs, the GPU share of the experts off, no skipped experts), against a server with the separate
norm: the same server again 0.0016 mean KL (1 top-token flip, 43/44 identical answers; more deterministic than on
2026-12-16), the fused norm 0.046 (5 flips, 39 vs 38/44 right). A change of the size of a bf16 rounding in the 30 Gated
DeltaNet layers moves the near-ties as much as the BF16 products did (0.045-0.057), here toward the more accurate
result.

**The full benchmark with the image built from cbf7b13** (the unit's settings, no mounts, two server starts from below
60 °C), against the image of 2026-12-16 (ee9849f):

| Test | 2026-12-16 | The fused norm |
|---|---|---|
| Prompt, 4096 tokens | 184.6 / 192.8 t/s | 185.6 / 192.3 t/s |
| 6.4k-token code context: prompt / generation | 133.4 / 136.0, 8.7 / 8.8 t/s | 136.3 / 132.4, 8.7 / 9.1 t/s |
| 16k-token code context: prompt / generation | 130.5 / 132.7, 9.0 / 8.8 t/s | 134.9 / 130.4, 8.5 / 8.6 t/s |
| Chat | 9.4 / 9.4 t/s | 9.3 / 9.4 t/s |
| Edits: prompt / generation | 126.6 / 128.9, 14.4 / 14.3 t/s | 130.7 / 126.2, 14.5 / 14.3 t/s |
| Lowest `MemAvailable` | 1.6 / 1.8 GiB | 2.1 / 2.3 GiB |

The same within the noise, as the A/B said.

**A disturbed first attempt:** with two extra samplers that ran `podman inspect` every 5 s and `podman top` every 30 s
(for the memory below), the prompts were 20-27 % slower (4096 tokens 150.9, 16k 96.5 t/s) at the same decoding speed
and with 2.2 GiB `MemAvailable` at the lowest. Short processes that land on the server's cores (3-7) stall the
OpenMP threads, which wait for each other; the benchmarks' own `podman inspect` every 2 s did not show such an effect.
Discarded.

**The memory at the lowest point** (`/proc/meminfo`, the container's cgroup and each process's `smaps_rollup`, from the
disturbed run; the memory itself was not affected): the container 11.2 GB, of it 7.3 GB shmem (the engine maps 4.8 GB:
the 5000 MB expert cache; the other ~2.5 GB no process maps, presumably the GPU's buffers), 3.0 GB anonymous memory
(the engine 1.6 GB after the start, up to 2.0 GB during the 16k-token tests and back to 1.7 GB after them; the API
server 0.74 GB) and 0.8 GB other files. Nothing grows over a run: the lowest `MemAvailable` comes during the long
prompts, ~0.7 GB below the start, and the start depends on the rest of the system (12.6-13.2 GiB available before a
server). The runs of 2026-12-16 with 1.6-1.8 GiB were as fast as those with 2.1-2.5 GiB; the slow mode came with
1.1 GiB.

**Not done:**

- The GPU's projections with a bf16 output for the Gated DeltaNet's input projection: the graph converts its float32
  output to bf16 in one pass (mixed_qkv and z, ~3.8 ms per layer), but vLLM's convolution then needs mixed_qkv
  contiguous and would copy it instead (`.contiguous()` in `_cpu_gdn_attention_nonspec`).
- The MoE block's input: since the fused gates, one bf16 copy (the router and the gate) and two float32 copies (the
  routed experts' op and the shared expert's GPU projection) of the same values; one float32 copy for both would save
  ~0.02 s per chunk but change the shared expert's activation to float32.

**Tried afterwards, not kept:** `mixed_qkv` made contiguous in `forward_cpu_norm` ([gdn.py](../agx_ai/vllm/frame/qwen4/gdn.py)).
The graph's conversion wrote it as a view with the row stride of the whole projection (12288), so vLLM's
`.contiguous()` copied it once more (2.3 ms per layer of 2304 tokens in a test program on cpu3-7, ~0.07 s per
chunk). With `.contiguous()` in the traced code, Inductor writes it contiguous in the same pass, and the graph differs
from before in nothing else. Still, the 16k-token code context (one request, the image `localhost/vllm-frame:norm`
with `gdn.py` mounted, base and changed alternating, each from below 60 °C) was slower: 158.5 / 158.6 t/s before,
155.9 / 156.1 t/s with it (-1.6 %). The cause is unknown. (The first run after the recompilation measured 142.2 t/s.)

**Not implemented: the hyper-connections' combinations in `hc_mix`.** Of the two kernels, the MLP's combination is
already fused with the next layer's PLE work (one Inductor kernel). The attention's combination
(`residual + out * inject`, 38 MB read and written per layer of 2304 tokens) could be folded into the MLP's `hc_mix`,
which reads the same rows for its norm: one read of 38 MB less per layer, ~0.05 s per chunk (~0.4 %). That is less
than the change above, which was predicted to gain more and measured a loss instead.

## Qwen4-35B-A3B: gdn_prefill in BF16, the router's gate (2026-12-16)

**`gdn_prefill`** (the Gated DeltaNet's prompt part, 2.8 s of a 2304-token chunk in the profile below), in a test
program with 2304 tokens on the server's 5 threads (`taskset -c 3-7`, [test_gdn_prefill.py](qwen4/test_gdn_prefill.py)
and `perf`):

| Change | ms per layer | Values |
|---|---|---|
| Before | 83 | |
| The products' zero triangles skipped (q k^T and k k^T only where j <= i, the intra-chunk product only up to the diagonal) | 78 | the same bytes |
| The forward substitution with 64 columns of a row in registers over all j (it loaded and stored the row for each j), k and its decayed copy transposed in 4 x 4 blocks instead of one float at a time | 68 | the same bytes |
| The products with the state (v_new = X - Y S, the output's q S and the update S += k^T v_new) and the output's intra-chunk product with BF16 operands (BFMMLA, packed per 8 rows / columns; float32 sums, the state stays float32) | 34 | see below |
| The decay factors with `exp4` instead of `std::exp`, the state's decay in the update's store | 32 | 1-2 ulp |
| Not the default (`FRAME_QWEN4_GDN_BF16=2`): q k^T and k k^T in BF16 too | 28 | the output's error 3.7e-3 |

Most of the float32 version's time was its products at ~70 % of the A720's FMA peak (the X4's single-thread rate is
1.4x an A720's), and the 32 heads spread well over the 5 unequal cores (their single-thread rates predict 65.6 ms for
the 68 measured). BFMMLA does 16 multiplications per instruction. vLLM's GPU backends (fla's chunked kernels) round
the same operands to BF16: q, k, `v_new` and the state for the products, float32 sums and state.

**Precision** against a float64 recurrence token by token (random q, k, v, 4096-8192 tokens in calls of 2048, decays
up to -0.03, -0.3 and -3 per token): the float32 products give the BF16 rounding of the exact output (1.7e-3 relative)
and a state within 5e-7; the BF16 products 2.9-3.4e-3 for the output and 2.4e-3 for the state, the same for the last
2048 of 8192 tokens as for all of them (no growth). Splitting the state into two BF16 parts (`hi + lo`, 44 ms) gave
the same output error: the rounded A operands (q, k scaled by the decays, `v_new`) dominate; a float32 update of the
state (52 ms) keeps the state within 5e-7, but the output's error stays 2.9e-3. Up to 8 tokens (verification steps)
use the float32 products at every level.

**Speed** (16k-token code context, test servers with the extension mounted, fresh and below 60 °C, alternating):
**157.4, 157.1 t/s** vs 138.3, 132.1 t/s (**+16 %**).

**Quality** (retrieval with log-probabilities, the GPU share of the experts off, against one reference server with
the float32 products; the server is not deterministic between runs, even with no skipped experts):

| Depth | Float32 servers (mean KL, top-token flips, answers) | BF16 servers |
|---|---|---|
| 8k | 0.0056 / 4 / 38, 0.028 / 7 / 36 of 44 | 0.047 / 6 / 40, 0.045 / 6 / 40, 0.057 / 6 / 41 (with the fused gates) |
| 8k, a float32 update of the state | | 0.038 / 5 / 39 |
| 28k (no skipped experts) | 0.014 / 3 / 41 | 0.034 / 3 / 42 |

The BF16 products move the log-probabilities ~2x as much as a second float32 server does, not more at 28k than at
8k, with as many flips and no fewer right answers. The largest differences are near-ties of the answers' form: whether
a two-step answer starts with "Based on the comment in ..." (the reference, then wrong after 32 tokens) or with the
region (the BF16 servers, right). Kept, as the GPU backends do; `FRAME_QWEN4_GDN_BF16=0` restores the float32
products.

**The router and the shared expert's gate as one product** (`fuse_gates` of
[moe.py](../agx_ai/vllm/frame/qwen4/moe.py)): the gate (2048 -> 1) was a BF16 product of its own, ~100 times slower
per multiplication than the router's (2304 rows: 1.3 ms vs 3.8 ms for the router's 256 columns), and the compiled
graph made a BF16 copy of the input for it. Its weight row is now the 257th of the router's (padded to 272), and the
parameters are views of that tensor: the same bytes, 2304 rows 5.1 -> 3.6 ms per layer (~0.06 s per chunk), 8 rows
0.19 -> 0.13 ms. Below what a server A/B resolves; kept for the same bytes in less time.

**The compiled graph's own kernels** (Inductor's C++, unnamed in the profile: matched in order to the calls of the
graph's code in the compile cache): 0.86 s per 2304-token chunk, of it

| Kernel | Per chunk |
|---|---|
| The Gated DeltaNet's gated RMSNorm (two passes over the BF16 output, float32 out) | 0.20 s (30 x 6.5 ms) |
| The MoE block's input in four copies (BF16 for the router and for the gate, float32 for the routed and the shared experts) | 0.15 s (40 x 3.7 ms) |
| The Gated DeltaNet's input split and the zeroed output buffer | 0.11 s |
| The hyper-connections' combinations (two kernels) | 0.18 s |
| The rest (softmax, SiLU, the QSA layers' norms) | 0.22 s |

All are memory-bound copies and element-wise work at 15-20 GB/s. The fused gates remove one of the MoE copies. Not
done: the norm inside `gdn_prefill` (on the float32 output while in the cache; ~0.15-0.2 s per chunk, but vLLM calls
`chunk_gated_delta_rule_cpu` without the layer, so `z` and the weight would need vLLM's `_cpu_gdn_attention_nonspec`
replaced), and the two float32 copies of the MoE input as one (the shared expert's output dtype would change,
~0.02 s).

**The full benchmark with the image built from ee9849f** (the unit's settings, no mounts, two server starts, each
from below 60 °C; `MemAvailable` 1.6 and 1.8 GiB at the lowest, with no sign of the slow mode: both runs agree within
4 %), against the image of 2026-12-16's first section ([below](#qwen4-35b-a3b-the-rest-of-a-prompt-chunk-2026-12-16)):

| Test | Before | gdn_prefill in BF16, fused gates |
|---|---|---|
| Prompt, 4096 tokens | 156.3 / 152.4 t/s | **184.6 / 192.8 t/s** (+21 %) |
| 6.4k-token code context: prompt / generation | 117.7 / 118.0, ~9 t/s | **133.4 / 136.0**, 8.7 / 8.8 t/s (+14 %) |
| 16k-token code context: prompt / generation | 118.3 / 114.5, ~9 t/s | **130.5 / 132.7**, 9.0 / 8.8 t/s (+13 %) |
| Generation, 256 tokens (n-gram drafts, 80-81 % accepted) | 10.7 / 10.8 t/s (with the diagnostics) | 12.2 / 12.3 t/s |
| Chat | 9.4 t/s (without the diagnostics) | 9.4 / 9.4 t/s |
| Edits: prompt / generation | 113.2 / 14.4 t/s (without the diagnostics) | 126.6 / 128.9, 14.4 / 14.3 t/s |

Chat and edits decode as fast as before (verification steps of up to 8 tokens keep the float32 products; the fused
gates save ~2.4 ms of a ~86 ms step). The single generation request is 14 % faster at the same acceptance, more than
the diagnostics (~5 %) and the gates explain; its answer is not the same text as before (the prompt's state comes
from the BF16 products), so this is probably that one answer's drafts, not faster decoding.

## Qwen4-35B-A3B: the rest of a prompt chunk (2026-12-16)

**The torch profile of a 2304-token chunk** (the first 2304 tokens of a 4096-token prompt, the GPU share of the experts
and of the hyper-connections, vLLM's torch profiler with shapes; 14.55 s under the profiler, the prompt 157.6 instead
of 164.4 t/s without it), by op, the self time on the engine core's thread:

| Op | Per chunk |
|---|---|
| The routed experts (`moe_experts_cached`, with the GPU's share) | 3.5 s |
| `gdn_prefill` (30 layers) | 2.8 s |
| The GPU's projections (`frame_vk::linear`), of which the CPU's 20 % of the rows (PyTorch's KleidiAI GEMM) | 2.25 s, 1.91 s |
| The hyper-connections (`hc_mix`, of it waiting in `hc_products_end` 0.76 s) | 1.65 s |
| The compiled graph's own code (Inductor's kernels and Python) | 1.0 s |
| The QSA attention (10 layers, 16k context) | 0.95 s |
| Copies (`aten::copy_`) / BF16 `aten::mm` (the routers 0.16 s, the shared experts and their gates) | 0.64 / 0.47 s |
| vLLM's convolution of the Gated DeltaNet (`causal_conv1d_fwd_cpu`) / the copy of its q, k and v (`aten::cat`) | 0.47 / 0.34 s |

The CPU's share of the GPU's projections took longer than the GPU's 80 %: the GPU waited little (the linear's own time
besides the share, quantizing and waiting, 0.28 s).

**Kept: the CPU's share with `kai_rows`** (frame_vk.cpp; `kai8::tile` on KleidiAI's packed weights, until now only for
5-127 rows): the same bytes as PyTorch's `_dyn_quant_matmul_4bit` (`compare_versions.py`: 264 cases, 0 differ), and
faster: 448 rows of the input projection (2048 x 13920) 25.4 instead of 34.0 ms, of the output projection (4096 x
2048) 9.0 instead of 10.4 ms. 16k-token code context (test servers, fresh and below 60 °C, alternating): **137.0,
133.7 t/s** vs 127.6, 131.1 t/s (+4.6 %); a 25 % share 133.6, 133.4 t/s, so 20 % stays. Gemma's prompts use it only
for chunks of 128-255 tokens (from 256 the pipelined prefill, without a CPU share): 26-51 rows of E4B's projections
20-170 % faster (e.g. 26 rows of qkv 0.5 instead of 1.3 ms), the same bytes.

**Kept: q, k and v as views of the convolution's output** (`rearrange_mixed_qkv_views` of
[gdn.py](../agx_ai/vllm/frame/qwen4/gdn.py)): vLLM concatenated them into one contiguous buffer before the recurrence
(~9 ms per layer); the convolution's output is already row-major [T, 8192], and `gdn_prefill` now reads strided token
rows (the same bytes, [test_gdn_prefill.py](qwen4/test_gdn_prefill.py)). Up to 8 rows (verification steps) as before.
**134.0, 135.3 t/s** vs 131.9, 132.3 t/s (+2 %).

**Quality**: both are the same bytes in the kernels' tests, but the server is not deterministic between runs (the
skipped uncached experts depend on the cache's history): retrieval at 8k with the GPU share of the experts off, the old
libraries against themselves (a second server) mean KL 0.032, 6 flips; `kai_rows` 0.033, 7 flips; with the views too
0.036, 7 flips, all 37-38/44. The lower generation speed and draft acceptance of the views' runs in the A/B
(8.5-9.4 vs 9.2-9.7 t/s) follow the generated text, which differs from run to run.

A second profile with the stacks (with both): the chunk 13.35 s instead of 14.55 s under the profiler, the 4096-token
prompt 171.1 t/s without it (164.4 before).

**Not kept** (each below what an A/B of 2 x 2 servers resolves, ~3 % between runs of the same arm):

- **A row-major convolution** (`conv_prefill`: 32 channels x 128 tokens per item, BFDOT on the packed weight's tap
  pairs, SiLU with `fexp_u20` as vLLM's kernel: the same bytes, also the states): 5.9 instead of 7.3 ms per layer of
  2304 tokens in a test program. In the server's profile vLLM's op took 15.7 ms per layer (the other threads' work,
  not explained); at most ~0.04-0.1 s per chunk, not measured in the server.
- **The experts' output written in place** (`moe_experts_cached_into`: zeroed in parallel in the op's output buffer,
  instead of `at::zeros` and a copy, ~5.6 ms per layer in the profile): 134.4, 129.7 vs 132.9, 134.3 t/s.
- **Not tried**, estimated: mixing the first half of the hyper-connections' rows while the GPU computes the second
  half's up product (~1.5 ms of ~17 ms per call, ~0.12 s per chunk, ~1 %); 64-row tiles for the experts with more
  than ~56 rows (in 2304-token chunks an expert has ~72 rows on average; 64-row tiles take ~10 % less GPU time for
  64-128 rows, so the experts' stage would gain a few percent of the GPU's share, ~1 % of a chunk). Both would need
  more pairs of servers to measure.

**Left**: `gdn_prefill` (2.8 s, now the largest op after the experts; ~72 % of it float32 matrix products, see
[TODO](TODO.md)), the compiled graph's own 1.0 s (Inductor's kernels: the norms, residuals and the hyper-connections'
combine; `TORCHINDUCTOR_CPP_ENABLE_KERNEL_PROFILE=1` would name them), and the routers' and shared experts' BF16
products (0.47 s).

The root-only levers (a higher fan cap, lower A720 clocks while decoding, `gpu_power.sh`, the UFS controller's
minimum clock) are in [ROOT_LEVERS.md](ROOT_LEVERS.md), with the commands to apply, undo and measure them.

**The full benchmark with the image built from 6a87f62** (the unit's settings, no mounts), twice, with diagnostics
running (`power_sample.sh`, `/proc/vmstat`, `perf stat` per second and the interconnect's debugfs), and chat and edits
once more without them:

| | 2026-12-15 (two runs) | 2026-12-16, first run | Second run | Without the diagnostics |
|---|---|---|---|---|
| Generation (256 tokens; n-gram drafts) | 10.3 / 10.8 t/s | 10.7 t/s | 10.8 t/s | |
| Prompt, 4096 tokens | 160.4 / 152.7 t/s | 156.3 t/s | 152.4 t/s | |
| Chat (draft acceptance) | 9.4 / 9.4 t/s (43 %) | 8.8 t/s (46 %) | 8.9 t/s (43 %) | **9.4 t/s** (42 %) |
| 6.4k-token code context: prompt | 118.3 / 118.0 t/s | 117.7 t/s | 118.0 t/s | |
| 16k-token code context: prompt | 115.4 / 116.9 t/s | 118.3 t/s | 114.5 t/s | |
| Edits: prompt / generation (86 %) | 113.7 / 14.5, 108.1 / 14.2 t/s | 113.9 / 13.8 t/s | 112.7 / 13.8 t/s | 113.2 / **14.4** t/s |
| Lowest `MemAvailable` | 1.64 / 1.63 GiB | 2.52 GiB | 2.45 GiB | |

The prompts are the same as on 2026-12-15 within the noise: the +4.6 % and +2 % of the A/B (one long request per
server, `--long-requests 1`) do not show in the full benchmark's three requests per test, whose numbers vary by
~3 % between runs. **The diagnostics cost decoding ~5 %** (chat 8.8-8.9 vs 9.4 t/s, edits 13.8 vs 14.4 t/s at the
same draft acceptance); reading the interconnect's debugfs every second is the likeliest culprit, not isolated.

**The slow mode is memory pressure** (TODO item 6). A first run of the same image, with ~1.2 GB more in tmpfs (files
of these tests in `/tmp`; discarded), was slower in every test: the 4096-token prompt 133.1 t/s, 6.4k / 16k
111.4 / 108.7 t/s, chat 8.9 t/s, edits 108.2 / 13.0 t/s. Its lowest `MemAvailable` was 1.14 GiB instead of
2.45-2.52 GiB, and over its 47 minutes it had 85.7k major faults instead of 9-10k, 45.8k pages swapped in instead of
2.5-4.6k and twice the page cache's refaults (1.06 M vs 0.45-0.53 M); the clocks (2.9-3.1 GHz), temperatures
(87-92 °C), power (~15 W) and the compute cores' instructions per cycle (A720s 1.52, the X4 1.94 on average over the run; the
clean runs 1.52-1.53 and 1.94-1.95) were as in the clean runs, and the
DDR's bandwidth votes in debugfs stay constant (9.6 / 50 GB/s), so they tell nothing. With ~1.6 GiB left on
2026-12-14/15 (other files in tmpfs then too), the occasional slow runs fit this: keep ~2.5 GiB available (nothing
large in `/tmp`, which is RAM, and no other large processes) for the numbers of the table.

## Qwen4-35B-A3B: larger chunks, and the hyper-connections' products on the GPU (2026-12-15)

**Where a prompt chunk's time goes now** (the GPU share, a 16k-token code context, `FRAME_QWEN4_DEBUG_TIMING`, per
2304-token chunk of ~19.4 s): the hyper-connections 81 x ~41 ms = 3.3 s, the experts 40 x ~115 ms = 4.6 s, the Gated
DeltaNet (`gdn_prefill`) 30 x ~95 ms = 2.9 s, the QSA attention 10 x ~250 ms = 2.5 s (growing with the context), the
rest (the GPU's projections and PyTorch's ops) ~6 s.

**Not kept: larger chunks** (2026-12-15, the GPU share, test servers with the library mounted, fresh and below 60 °C,
alternating). The first try failed at the warm-up: `moe_submit` checked a batch's size only after adding every expert
that was ready, so one batch could take more rows than a buffer holds (128 MiB: 16384 rows of 2048 floats; a layer of a
2304-token chunk has 18432). Fixed: a batch is submitted before an expert would make it too large;
[test_moe_gpu.py](qwen4/test_moe_gpu.py) now has a 2304-token case, which the old library fails. Then:

| Chunk | 16k-token code context | 30k-token context (one request) | Container's peak at 30k | Lowest `MemAvailable` at 30k |
|---|---|---|---|---|
| 2304 (kept) | 119.5, 118.3 t/s | 114.5 t/s | 11.3 GB | 2.0 GiB |
| 3456 | 119.6, 118.5 t/s | 116.3 t/s | 12.0 GB | 1.8 GiB |
| 4608 | 114.3, 119.1 t/s | 111.8 t/s | 12.1 GB | 1.7 GiB |

With the GPU taking half of the experts, the SSD no longer limits the prompts, so fewer reads per token gain nothing,
while larger chunks take more memory and cause 20-45 % more file refaults.

**The hyper-connections' products on the GPU** (`FRAME_QWEN4_GPU_HC=1`, set in the unit). `hc_mix` of 2304 rows took
36.6-38.3 ms: the two low-rank products (8192 -> 256 -> 8192, int8 weights dequantized to BF16 for oneDNN) 15.4 + 14.3
ms, i.e. ~627 GFLOPS, about what the CPU's BF16 matrix instructions can do, and the per-stream norm 2.2, the mix 3.2,
the injection weights 2.3, SiLU 1.1 and the dequantization 0.6 ms. On the CPU only those ~10 ms were left: computing
the injection weights in the norm's pass (saving a pass over the 38 MB of normed rows) gained nothing (37.1-37.8 vs
36.7-37.2 ms; not kept). On the GPU, the existing int4 shader took 2.7 + 3.2 ms for these shapes (`bench_shaders.py
--case hc_down hc_up`; 6.0 + 4.1 ms with quantizing the input and reading the output), so:

- **Quality first:** the GPU quantizes the activations per row to uint8 (the CPU's decoding steps use int8 in groups
  of 32 here; int8 products on the CPU had 20 times the BF16 version's error, 2026-12-14). With the hyper-connections'
  activations rounded that way before the BF16 products (an experiment, since removed): retrieval at 8k 40/44, mean
  KL divergence 0.047 against the reference of 2026-12-12 with 5 top-token flips, within the GPU share's own 0.056 (6
  flips) and the CPU's 0.042.
- **[gemm_q8.comp](vulkan_gemm/gemm_q8.comp)**: `gemm_q4.comp`'s structure for int8 weights as the CPU has them
  (row-major [N, K], float32 scales per group of 32, row sums for the zero points), so there is one copy:
  `frame_vk.q8_adopt` moves them into Vulkan memory (coherent and cached, as the projections' weights), where the
  decoding steps read them too. 128 x 128 tiles: 4.4 ms for the down product, 4.3 ms for the up product of 2304 rows
  (64 x 128: 5.3 and 4.3 ms; 32-row, 64 x 64, 4 x 8 and 8 x 4 tiles slower; 512 threads per workgroup ten times as
  slow).
- **`hc_products_begin` / `_end`** (frame_vk): the normed rows quantized per row, the down product, SiLU (rounded to
  BF16 as the CPU's version) and quantized per row on the CPU, the up product with BF16 output, in two parts of the
  rows so that the CPU's quantizing overlaps the GPU's products; `hc_mix` computes the injection weights between begin
  and end. **16.5 instead of 36.6 ms per call** (8.6 vs 18.0 ms for 1151 rows); the error of the products against
  float32 1.1e-2 (BF16 on the CPU: 3.9e-3), the mix 9.3e-3 from the CPU's, the injection weights identical
  ([qwen4/test_hc_gpu.py](qwen4/test_hc_gpu.py)).

In the server (16k-token code context, fresh servers below 60 °C, alternating): **130.7, 130.3 t/s** vs 117.6, 118.5
t/s without (+10.6 %; the first version without the overlap and with 64-row tiles 130.7, 123.9 vs 119.7, 118.1);
generation 9.9 / 9.1 vs 9.0 / 9.0 t/s.

**Retrieval at 8k with the built image**: 40/44, mean KL divergence 0.057 against the reference of 2026-12-12 with 5
top-token flips, as the GPU share alone (0.056, 6 flips).

**The full benchmark with the image built from 16c9df9** (the unit's settings, no mounts; as on 2026-12-14), twice:

| | 2026-12-14 (second run) | First run | Second run |
|---|---|---|---|
| Generation (256 tokens; n-gram drafts) | 10.5 t/s | 10.3 t/s | 10.8 t/s |
| Prompt, 4096 tokens | 134.7 t/s | **160.4 t/s** | **152.7 t/s** |
| Chat | 9.5 t/s | 9.4 t/s | 9.4 t/s |
| 6.4k-token code context: prompt / generation | 105.0 / 9.0 t/s | 118.3 / 9.1 t/s | 118.0 / 8.6 t/s |
| 16k-token code context: prompt / generation | 102.0 / 9.0 t/s | 115.4 / 8.6 t/s | 116.9 / 8.5 t/s |
| Edits: prompt / generation | 104.3 / 14.5 t/s | 113.7 / 14.5 t/s | 108.1 / 14.2 t/s |
| Lowest `MemAvailable`; the container's peak | 1.67 GiB; 11.2 GiB | 1.64 GiB; 11.3 GiB | 1.63 GiB; 11.2 GiB |

**Not done: merging the decoding threads' wake-ups** (TODO item 4): the ~24 C++ calls per token that start a
parallel region cost ~50-63 us each to wake the threads, of which moving the attention layers and the PLE into
`decode_layers` would save ~1 ms of ~100 ms per step, below the chat test's noise (9.4-9.6 t/s), and it needs the QSA
ops rewritten as stages of the decoding team.

## Qwen4-35B-A3B: a cache policy for prompts, 2304-token chunks and a GPU share of the experts (2026-12-14)

Following the measurements above. Test servers at the unit's settings with the image of d365179 and the new
libraries mounted, the 16k-token code context of `bench_http --tests depth`, one request per server start.

**A cache policy for prompts** (`FRAME_QWEN4_PROMPT_STREAM_SLOTS`, default 600; 0: the old plain LRU). Prompts read
their missing experts into 600 slots, and the remaining ~2190 slots (~54 per layer) keep each layer's experts with
the most rows in its recent prompts (a score per expert, halved every 1152 tokens of prompts; chunks below 256 tokens
change nothing). Decoding still replaces any slot (LRU). Chosen with a simulation over the traced calls: this policy
got 22 % hits, a static per-layer top 69 of the whole prompt (an oracle) 31 %, LRU 0 %. In the server: **23.7 % hits**
(171 instead of 223 reads per layer of a 1152-token chunk), the SSD busy 93 instead of 101 ms per layer; the prompt
speed within the noise (92.7 / 91.9 traced vs 91.4 t/s), as the reads overlapped the products already.

**Chunks of 2304 tokens** (`max-num-batched-tokens: 2304`, was 2048, i.e. 1152-token chunks): a layer reads each of its
experts once per chunk, and a 2304-token chunk of code uses ~208 instead of 2 x 224. With the policy: **91 reads per
1152 tokens** (224 before), the SSD busy 51 ms, the waits 3.3 instead of 16 ms per layer:

| Configuration | 16k code context | `prompt` test, 8192 tokens | Chat / edits | 30k-token context |
|---|---|---|---|---|
| As shipped (1152-token chunks, plain LRU) | 91.4 t/s | 99.4 t/s | 9.4 / 14.0 t/s | |
| The policy | 92.7 (91.9 traced) | | | |
| 2304-token chunks | 99.2 | | | |
| Both | 100.7 (99.4 traced), 101.1-101.4 | 106.5 | 9.2 / 14.0 | 95.8 t/s, the container's peak 11.95 of 14 GiB, no OOM |

The 2304-token chunks had been no faster on 2026-12-07 with the `prompt` test only, whose repeated paragraph reads
2.4 times fewer experts. Prefix caching reuses as much as before: a repeated 3420-token prompt took 11.5 s the second
time (11.8 s with 1152-token chunks; vLLM keeps the states at the 1152-token blocks). The lowest `MemAvailable` during
the 30k-token prompt: 2.6 GiB. Retrieval at 8k: 39/44, KL divergence 0.042 against the reference of 2026-12-12 (6 flips; 0.039 and 4
flips for the library of 160f882).

**A GPU share of the experts** (`FRAME_QWEN4_GPU_EXPERTS=3`, [qwen4/README.md](qwen4/README.md)):

- **Memory that the SSD and the GPU share.** `O_DIRECT` into memory that Vulkan allocated fails with EFAULT (its
  mapping has no struct pages), and Turnip has no `VK_EXT_external_memory_host`. So the expert cache is a memfd: the
  CPU maps it and reads the experts into it with `O_DIRECT`, and /dev/udmabuf makes dma-bufs of it (at most 512 MB
  each here: 10 for the 4.8 GB), which Vulkan imports with `VK_EXT_external_memory_dma_buf` and the shaders read
  through buffer device addresses. The pages are pinned at the start. **The GPU does not see what the CPU wrote but
  has not written back** (also with the dma-buf imported as the cached, coherent memory type): with experts copied
  in by the CPU, the first products were wrong until the CPU's caches were evicted. The SSD's DMA writes the memory
  directly, so the cache is correct, but on tmpfs (where `O_DIRECT` is a CPU copy) it is not:
  [test_moe_gpu.py](qwen4/test_moe_gpu.py) must run on a disk.
- **The shaders** ([gemm_q4.comp](vulkan_gemm/gemm_q4.comp) with `GROUPED`, [moe_act.comp](vulkan_gemm/moe_act.comp),
  [moe_sum.comp](vulkan_gemm/moe_sum.comp)): the GEMM shader of the Gemma prompts with a table per row of workgroups
  (an expert's weight address and its rows) and 32-row tiles; for gate/up its rows of X are gathered from the layer's
  input, quantized once per token by `moe_begin`. Then SiLU(gate) x up quantized per row as `quantize_rows` does, the
  down products, and per token the router-weighted sum of its rows added to a sum that `moe_finish` adds to the
  CPU's output. The non-grouped shader is unchanged (`compare_versions.py`: 264 cases, 0 differ).
- **The split:** each expert, cached or as its read completes, goes to the CPU (in batches of 16, as before) or to the
  GPU (batches of 16 or 8192 rows, up to 2 in flight), wherever it would be done first by the rows on each side and the
  GPU's relative speed (3; 32-row tiles counted whole).
- **Exactness** (test_moe_gpu.py, 16 random experts with real row sums): the GPU's output differs from the CPU's by
  1e-7 to 2.5e-4 (relative RMS), and both differ from float32 (dequantized weights, unquantized activations) by the
  same 1.75-1.81 %, the int8 activations' error.

In the server (2304-token chunks and the policy in both arms; the same day, alternating):

| | 16k-token code context | Per layer of a 2304-token chunk (trace) |
|---|---|---|
| CPU | 101.1, 101.2, 101.4 t/s | 180 ms of experts |
| GPU share, ratio 3 | **119.4, 119.3, 119.4 t/s** (one run 79.3, unexplained; 102.2 traced) | 115 ms: 100 of 204 experts and 73 % of the rows on the GPU, the GPU's last batch waited for 3.3 ms, the SSD 33 ms |
| Ratio 5 | 119.4 t/s | |

With the GPU, the stage waits for the SSD again (92 ms busy per 2304 tokens). The traced run lost part of the gain
between the layers (the trace's router, and the rest of the layer slower for some layers), and file refaults during a
run were 10 times as many (136-150k vs 12-14k): the 4.8 GB of pinned pages leave the page cache less room for the
memory-mapped weights. The full set with the GPU share: the `prompt` test **141.7 t/s** (106.5 without), chat 9.3,
edits 14.2 t/s (prompt 99.3, a single chunk), the lowest `MemAvailable` 1.95 GiB. Retrieval at 8k: 39/44, KL
divergence 0.056 against the reference of 2026-12-12 (6 flips; 0.042 for the CPU): as the kernels' errors are the
same, this is how far a difference of 1e-4 grows through 40 layers, not a loss of accuracy.

The config sets 2304-token chunks, the policy is on by default, and the unit sets `FRAME_QWEN4_GPU_EXPERTS=3` and
`AddDevice=/dev/udmabuf`.

**The full benchmark with the image built from c9f813e** (no mounted libraries, the unit's environment and devices;
`bench_http` with the defaults and `--prompt-tokens 4096 --depth 6400 16000`, as on 2026-12-13), run twice:

| | 2026-12-13 | First run | Second run |
|---|---|---|---|
| Generation (256 tokens; n-gram drafts) | 11.4 t/s | 14.4 t/s (93 % accepted) | 10.5 t/s (41 %) |
| Prompt, 4096 tokens | 97.4 t/s | **129.9 t/s** | **134.7 t/s** |
| Chat | 9.4 t/s | 9.6 t/s | 9.5 t/s |
| 6.4k-token code context: prompt / generation | 90.7 / 8.7 t/s | 87.4 / 9.0 t/s | 105.0 / 9.0 t/s |
| 16k-token code context: prompt / generation | 88.1 / 8.6 t/s | 78.1 / 8.6 t/s | 102.0 / 9.0 t/s |
| Edits: prompt / generation | 94.3 / 14.0 t/s | 89.7 / 14.3 t/s | 104.3 / 14.5 t/s |
| Lowest `MemAvailable`; the container's peak | | 1.60 GiB; 11.0 GiB | 1.67 GiB; 11.2 GiB |

In the first run the long contexts and the edits were 15-25 % slower than in the second, after the `prompt` test had
been as fast. It did not come back: the same image gave 116.4 t/s for the 16k context alone (three requests), 122.5 /
109.2 t/s for the 6.4k and 16k contexts in a row, and 103.1 t/s traced after 12 chat requests, with the same reads,
waits and GPU share per layer as on a fresh server. The temperatures (80-95 °C) and `MemAvailable` were the same,
and the journal shows nothing else running. With the single 79.3 t/s run above, a server sometimes runs its prompts
~25-30 % slower for a while; the cause is open ([TODO.md](TODO.md)). In the full runs the long contexts are slower
than alone (102-105 vs 109-122 t/s), with the device hot from 25 minutes of chat.

**Energy** (2026-12-15, the built image, [power_sample.sh](power_sample.sh) at 1 s; per server start three 16k-token
code contexts with 4 generated tokens, alternating; the window from the warm-up to the last answer, so the energies
per token are slightly high):

| | Prompt | Whole device (vph) | GPU rail | CPU rails (apc0-2) | GPU clock | Energy per prompt token |
|---|---|---|---|---|---|---|
| GPU share (ratio 3) | 113.2, 117.5 t/s | 15.2, 15.4 W | 0.71, 0.73 W | 6.91, 6.95 W | 652, 670 MHz | **0.136, 0.132 J** |
| CPU only (`FRAME_QWEN4_GPU_EXPERTS=0`) | 99.9, 99.8 t/s | 15.1, 15.2 W | 0.31, 0.32 W | 7.49, 7.49 W | 464, 468 MHz | 0.153, 0.153 J |

The GPU's experts cost ~0.4 W on its rail and save ~0.55 W on the CPUs' (the CPUs stay at the same clocks, so they
wait more), so the device draws the same and the 13-18 % shorter prompts are **11-14 % less energy per token**. The
GPU stays at 62-64 °C, the CPUs at 89-90 °C.

## Qwen4-35B-A3B: the prompts' expert reads, and the experts' GEMMs on the GPU (2026-12-14)

Measurements for a GPU share of the prompts' experts ([TODO.md](TODO.md)). `FRAME_QWEN4_MOE_TRACE=FILE` (new) makes
`moe_experts_cached` write a JSON line per prompt call: the layer's distinct experts, those read from the SSD, the
waits, the products, the time with a read in flight, the rows per expert, and how many of the experts the next layer's
router on this layer's input had named (moe.py then passes that prediction; the op only records it, unless it reads
ahead). Test servers at the unit's settings with the image of d365179 and the new library mounted:

| Per layer of a 1152-token chunk | `prompt` test, 8192 tokens (one paragraph repeated) | `depth` test, 16k-token code context |
|---|---|---|
| Distinct experts (of 256) | 85-97 (154 in the first chunk) | 220-229 |
| Read from the SSD | all after the first chunk (hit rate 0.00) | all (0.00) |
| SSD busy (1.79 MB per expert) | 40-45 ms (~3.9 GB/s) | 95-104 ms (~4.1 GB/s) |
| Products (CPU) | 83 ms | 92 ms |
| Waiting for reads | 9-11 ms | 13-20 ms |
| The experts in all | 92-95 ms, 3.7-3.8 s of an ~11 s chunk | 106-112 ms, 4.2-4.5 s of a 12-13.5 s chunk |
| Rows per expert | median 30, mean 93, at most 1149 | median 20, mean 41, 90 % at most 99 |
| The next layer's experts named by its router on this layer's input | 72 % (precision 80 %) | 89 % (precision 95 %) |

- **The cache never hits in prompts.** A chunk uses 40 x 90-225 experts, more than the 2787 experts of 5 GB, so the
  least recently used one is always the one needed next. The prompts also leave nothing of the decoding's working set.
- **The `prompt` test reads 2.4 times fewer experts than real text**, as its repeated paragraph sends up to all
  tokens of a chunk to the same experts. Its 97-100 t/s overstate prompts with fewer repeats.
- **With code, the SSD is as busy as the products** (~100 vs ~92 ms per layer), so faster products alone would leave
  the stage waiting for the SSD. But the SSD idles the other ~200 ms of each ~310 ms layer.

**The read-ahead for prompts: not kept** (`FRAME_QWEN4_PROMPT_PREFETCH`, off). `router`: the next layer's router
(BF16) on this layer's input, as for decoding, its experts read while this layer's products and the next layer's
attention run; `all`: all of the next layer's experts for chunks of at least 512 tokens, without a router. Server
starts one after another, one request each:

| 16k-token code context | Prompt speed | Per layer (trace) |
|---|---|---|
| With the trace (its router on every layer): off | 90.4, 91.0 t/s | 223 experts read, waits 12-13 ms, products 92.0 ms, 106 ms in all |
| With the trace: `router` | 93.2, 93.2 t/s | 30 read, waits 0.6 ms, products 92.7 ms, 95 ms |
| Without the trace: off | **94.6 t/s** | |
| Without the trace: `router` | 93.3 t/s | |
| Without the trace: `all` | 91.2 t/s | |

The `router` mode hides the waits, but its router for 1152 rows costs about as much as it saves (the trace's runs
paid it in both arms, which made it look +2.7 %); `all` reads ~12 % more and slows the rest. With the `prompt` test:
off 99.8 / 98.2, `router` 100.3 / 98.2 (with the trace's library), `all` 99.1 / 96.9 t/s. On 2026-12-07 it had been
rejected with the `prompt` test only. The reads cost the CPU time wherever they overlap its work (the UFS controller
is not DMA-coherent, [2026-12-08](#qwen4-35b-a3b-ssd-reads-lm_head-and-pipelined-prompts-2026-12-08)).

The CPU's stages per call (`FRAME_QWEN4_DEBUG_TIMING`, code): the gate/up GEMMs 42 ms, the down GEMMs 26 ms, the
packing of the activations 4.3 ms, SiLU 5.5 ms; the remaining ~14 ms of the 92 gather the rows and sum the outputs.

**The experts' GEMMs on the GPU** ([bench_shaders.py](vulkan_gemm/bench_shaders.py), new cases `moe_gu*` and
`moe_down*`): the GEMM shader of the Gemma prompts takes KleidiAI's layout, the same as the expert cache's. A GEMM
of m rows over 64 experts' weights side by side (N = 64 x 1024 or 64 x 2048, 76 / 39 MB) gives each workgroup the
work of a grouped GEMM with m rows per expert; only X is shared by the experts and stays cached, so it is a lower
bound. GPU timestamps, medians of 2 rounds; the control (Gemma's gate + up) took 14.47 ms as on 2026-12-10. The tile
variants were compiled with glslang 16.2 of another image and give the same outputs:

| ms per 64 experts (gate/up + down) | 8 rows | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| Tiles of 64 x 128 (the image's) | 4.62 + 2.37 | 4.63 + 2.39 | 4.65 + 2.46 | **4.71 + 2.56** | 9.43 + 5.18 | 18.66 + 10.22 |
| 32 x 128 | **2.63 + 1.34** | **2.64 + 1.36** | **2.66 + 1.43** | 5.26 + 2.83 | 10.43 + 5.62 | 20.83 + 11.32 |
| 16 x 128 | 2.34 + 1.20 | 2.34 + 1.22 | 4.56 + 2.38 | 9.01 + 4.71 | 17.93 + 9.37 | 35.77 + 19.16 |
| 32 x 64 | 4.04 + 2.10 | 4.04 + 2.11 | 4.06 + 2.14 | 8.03 + 4.25 | 15.98 + 8.44 | 31.90 + 16.90 |
| 64 x 128 beside 3.8-4.2 GB/s of `O_DIRECT` reads | 4.63 + 2.39 | 4.64 + 2.41 | 4.66 + 2.47 | 4.72 + 2.58 | 9.39 + 5.19 | 18.65 + 10.18 |

- Full tiles run at 3.3-3.7 TOPS (1.65-1.85 TMAC/s), ~3.5 times the CPU's ~0.5 TMAC/s of `kai8` tiles; a tile of 64 rows costs as much for
  8 rows as for 64. Tiles of 16 rows are slower per row (1.8-1.9 TOPS).
- **The SSD's reads do not slow the GPU** (unlike the CPU's products, [2026-12-08](#qwen4-35b-a3b-ssd-reads-lm_head-and-pipelined-prompts-2026-12-08)).
- With the traced rows per expert and the better of the 64- and 32-row tiles per expert: **~25.5 ms per layer**
  for the code context (33.4 ms with 64-row tiles only, 26.6 with 32-row tiles only), 20.6 ms for the `prompt` test,
  against 68 ms of the CPU's GEMMs.
- How it was run: the image has no glslang, so the variants were compiled in another image and the script's worker
  was called directly in the vLLM image (`bench_shaders.py --worker --ext .../_C_frame_vk.abi3.so --case moe_gu8 ...
  --out DIR` with `FRAME_VK_TIMESTAMPS=1`, `FRAME_VK_SHADER_DIR` set to the compiled `gemm_q4_bf16.spv` and
  `FRAME_VK_GEMM_BM`/`_BN` to its tile, on CPUs 3-7). The reads beside it came from [bench_ssd_read.c](bench_ssd_read.c)
  (new): 16 threads on CPUs 0-2 reading random 448 KiB parts of the expert files with `O_DIRECT`. The GPU's power
  for these shapes was not measured.

**What this means for the GPU share.** The GPU would take ~25 ms per layer where the CPU's GEMMs take 68, and the
CPU would keep the packing, the SiLU between the two GEMMs and the sums (~24 ms). With code, however, the layer's
~225 reads keep the SSD busy ~100 ms, which the CPU's products now overlap: the stage would then take
max(~100 ms of reads, ~50 ms of products) instead of ~106 ms, little faster, with ~70 % less CPU work in the experts
(cooler, [below](#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14)). Reading ahead did not pay (below).
The speed has to come from fewer reads per token:

- **Larger chunks:** a layer reads each of its ~225-240 experts once per chunk, so chunks of 2304 tokens would read
  ~half as much per token, while the products per token stay the same. On the CPU, 2304-token chunks were no faster
  (the config's comment), as the products then dominate; with the GPU's ~50 ms per 1152 tokens, a 2304-token chunk's
  layer would take ~max(~110 ms of reads, ~100 ms of products) instead of ~2 x 106 ms. Needs the memory for the
  larger chunk's activations (the 14 GiB container).
- **A cache that hits in prompts:** any fixed ~70 experts per layer (the 5 GB) would serve ~30 % of the reads,
  instead of 0 %.

Needed for the GPU share itself:

- the expert cache in Vulkan memory: it is 5 GB, more than Turnip's 128 MiB `maxStorageBufferRange`, so the shader
  needs a table of per-expert addresses (`VK_KHR_buffer_device_address`) or a descriptor per 128 MiB;
- a grouped GEMM shader: per workgroup an expert, its weight address and its rows (the rows of each expert gathered
  into one quantized buffer by the packing stage, which exists), and the 64- and 32-row tiles;
- the outputs of gate/up back to the CPU for the SiLU and the requantization (or a shader for them), then down.

## Qwen4-35B-A3B: energy, heat and the RAM bandwidth (2026-12-14)

**What can be measured without root.** Three MAX34417 power monitors report the supplies of the CPU clusters
(`apc0`: CPUs 0-1 and probably the cluster's shared logic, `apc1`: CPUs 5-7, `apc2`: CPUs 2-4, found by loading each
core set), the GPU (`gfx`) and the whole device (`vph`, behind the charger), as averages that update every ~2 s. With
the CPUs' clocks (`cpuinfo_cur_freq`), the thermal zones and the fan, [power_sample.sh](power_sample.sh) samples them
once per second. The fan is driven by Valve's `deckard-fan-control` (`/usr/share/deckard-fan-control`), which ramps
its PWM from 30 to at most **55** (`fan_max_speed`) with the temperature and the device's power, and logs a warning
above 95 °C.

**Heat and clocks** (the unit's settings, the image of d365179; means of the 1-s samples during each test; idle 3.2 W):

| Test | Device | CPU rails | Hottest CPU (mean) | Clocks (share of the maximum) | Fan |
|---|---|---|---|---|---|
| Prompts (4096 tokens) | 15.2 W | 7.5 W (`gfx` 0.3 W) | 90 °C, 95-98 °C peaks | 0.93-0.94 | at its cap of 55 after ~30 s |
| Chat (old wait) | 15.7-15.9 W | 6.7-6.9 W | 91-93 °C | 0.94-0.99 | at its cap |
| Edit (old wait) | 16.2 W | 6.9 W | 93 °C | 0.91-0.95 | at its cap |

The CPU reaches 95 °C within ~6 s of a prompt and stays there with the fan at its cap, and loses ~6 % of its clock
(less: the governor also lowers the clocks while the threads wait). So the heat costs prompts at most ~6 % here;
decoding, which is bound by the memory and the SSD, loses less. More cooling (the fan's cap, root) could give back at
most that.

**Kept: waiting with `wfe` in the decoding steps.** Between the stages of a layer and while an expert is read from the
SSD (~13 ms per token), the decoding threads spun with `isb` for ~0.2-0.25 ms (20000 spins) and then called
`sched_yield` in a loop. Five waiting cores (a test program, the whole device): `isb` 5.6 W, **`sched_yield` 11.2 W**
(the CPU at 92 °C), `wfe` 3.5 W, against 3.2 W idle; a wake-up 0.34, 0.77 and 0.55 us. Now the threads spin with
`isb` for ~20-25 us (`FRAME_QWEN4_SPINS`, 2000) and then wait with `wfe` on the barrier's or the read's counter
(`wait_until` of [qwen4/qwen4_ops.cpp](qwen4/qwen4_ops.cpp); `FRAME_QWEN4_WAIT=yield` for the old wait). The same
library alternately with the old and the new wait (the second run started warmer):

| Test | Old wait | `wfe` |
|---|---|---|
| Chat | 9.3 t/s, 15.9 W (1.71 J/token), 91 °C, clocks 0.96-0.99 | 9.5 t/s, 14.9 W (**1.57 J/token**), **85 °C**, clocks 1.00 |
| Edit | 14.1 t/s, 16.2 W (1.15 J/token), 93 °C, clocks 0.91-0.95 | 14.2 t/s, 15.0 W (**1.06 J/token**), **86 °C**, clocks 0.99 |

About 1-1.2 W and 8 % of the energy per token less, the CPU 6-7 °C cooler and no longer throttled while decoding, at
the same speed (one pair of runs; the clocks gave back at most 1-2 %: decoding is not bound by them).

**Not kept: decoding on five A720s** (`VLLM_CPU_OMP_THREADS_BIND=2-6`, the I/O threads on CPUs 0, 1 and 7 instead of
the X4 on the compute threads, with `wfe`): 13.8 instead of 14.9 W in chats, 79 °C, but chat 9.1 vs 9.5 t/s, edits
13.8 vs 14.2 t/s, prompts 96.7 vs ~99 t/s: 3 % less energy per token for 2-4 % less speed.

**The RAM bandwidth.** The LPDDR5X of the Snapdragon 8 Gen 3 (up to 4800 MHz, 64 bits) has a theoretical peak of
76.8 GB/s. Measured ([bench_read_bandwidth.c](bench_read_bandwidth.c); the GPU with the GEMV of
[vulkan_gemm](vulkan_gemm/README.md) on a 380 MB weight):

| Reader | Read speed | Device power (idle 3.3 W) |
|---|---|---|
| The X4 alone / an A720 / an A520 | 32.7 / 28.9 / 12.7 GB/s | |
| Any 2-8 CPU cores (plain, non-temporal, prefetched or 4 interleaved streams: 39.7-42.9) | **42-43 GB/s** | 10.8 W (2 cores), 12.3 W (5) |
| The GPU | **55.5 GB/s** | 11.8 W (`gfx` 3.3 W) |
| GPU and CPU together (2 A520s / 2 A720s / 5 big cores) | 62 / 57 / 56 GB/s | |

So the memory delivers ~55-60 GB/s in all (~75 % of the peak), the CPU cluster alone at most 42-43 GB/s (~55 %),
reached with two cores, and the GPU reads faster and with less energy per byte (6.5 vs 4.5-5.4 GB/s per added watt).
After 30-120 ms of idle, the memory bus lowers its clock (a 380 MB GEMV on the CPU 15.5-15.9 instead of 7.9 ms); gaps
of 0.5-3 ms between layers did not slow the experts' GEMVs (below), and a decoding step never idles that long.

A decoding step reads ~2 GB (the 8 routed and the shared expert of 40 layers ~0.64 GB, the Gated DeltaNet's
projections ~0.52 GB, the hyper-connections ~0.35 GB, the lm_head ~0.29 GB, the attention layers and the rest
~0.2 GB; an estimate from the shapes) in ~100 ms: **~20 GB/s on average**, half of what the CPU can read. The
streaming stages themselves run at 27-37 GB/s (experts ~30, the Gated DeltaNet's input projection ~37, the
hyper-connections ~27, the lm_head ~35); the other ~35 ms are the waits for the SSD (~13 ms), the attention, the
recurrences and the small operations between them.

- **The experts' GEMVs alone** (KleidiAI's GEMV, 40 layers x 8 experts from DRAM, one token, a test program): 28.6 GB/s
  on the X4, 27.8 on X4 + A720, 32.3 on 3 cores, 35.4-36.0 on 4 and 34-35 on 5, i.e. ~85 % of the cluster's plain
  reads; blocks of 2-8 x 32 columns per counter increment instead of 1 gained 0-2 %. In the server, the SSD's
  concurrent reads slow them to ~30 GB/s. A better kernel could gain at most ~15 % of these stages
  ([earlier](#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29): a prototype did not).
- **More bandwidth needs the GPU, but not per layer**: each hand-off costs a submission and a fence (~0.1-0.5 ms), and
  between the steps the GPU drops to 231 MHz and suspends after 66 ms. The lm_head (one GEMV per step,
  `frame_vk.linear` takes its KleidiAI layout) on GPU and CPU together: 7.2-7.7 vs 7.6-9.3 ms back to back for 380 MB,
  but 16.5-16.7 vs 15.5-15.9 ms after 60-120 ms of idle, as between the steps of the server: slower without
  [gpu_power.sh](gpu_power.sh) (root), as for Gemma ([the lm_head on the GPU](#the-lm_head-on-the-gpu-2026-12-03)).
  At most ~3 ms per token (~3 %) with it. Not done.

**A GPU share of the prompts' experts** would move the work to the more efficient device: the GPU's int8 GEMMs run at
~2-2.5 TOPS for ~3-4 W, the CPU's `kai8` tiles at ~0.5 TMAC/s for ~7 W of CPU rails, so per operation the GPU needs
roughly a quarter of the energy. It would lower the CPU's heat during prompts (and so the ~6 % of clock it loses), but
not the SSD's reads of the layer's uncached experts, which the products now hide (10 ms of waiting per 1152-token
call); without reading them a layer earlier, the experts' stage would then wait for the SSD instead. (Measured
[above](#qwen4-35b-a3b-the-prompts-expert-reads-and-the-experts-gemms-on-the-gpu-2026-12-14): with code, the SSD is
busy ~100 ms per layer, and reading ahead did not pay; full GPU tiles run at 3.3-3.7 TOPS.) It needs the
expert cache in a `memfd` shared with Turnip through `/dev/udmabuf`
([tested](#qwen4-35b-a3b-n-gram-reads-and-hyper-connections-2026-12-07)), a gathered GEMM shader for the experts'
shapes and the layer split between the devices: a larger project, in [TODO.md](TODO.md).

## Qwen4-35B-A3B: the replay through verification steps, the prompts' SiLU and tiles (2026-12-14)

**The replay through verification steps** ([qwen4/replay.py](qwen4/replay.py) `--drafts`, with `FRAME_TRACE_DUMP` of
[cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py)): requests with log-probabilities get no drafts, so in this test mode
the n-gram proposer drafts the reference's next 7 tokens for requests with `trace_decode_token_ids`, all of them are
accepted, and the server writes the top-20 log-probabilities of every row of each step to a file, which the replay
reads instead of the response. So each position is computed in an 8-token step (or a shorter one at the recurrent
states' block boundaries), as in an edit whose drafts are all accepted, and 1824 of the 2100 positions follow
drafted tokens. The image of d365179 with the unit's settings; the reference of 2026-12-11 (no drafts):

| `FRAME_QWEN4_DRAFT_SKIP_WEIGHT` | ms per token | Mean KL | Top token changed | NLL of the reference |
|---|---|---|---|---|
| 0.05 (as the first token, the default) | 53.6 / 54.0 | 0.0566 / 0.0569 | 5.6 / 5.6 % | 0.2026 / 0.2021 |
| 0.07 | 54.0 | 0.0582 | 5.9 % | 0.2086 |
| 0.1 | 47.2 / 47.7 | 0.0854 / 0.0854 | 6.7 / 6.5 % | 0.2336 / 0.2329 |

(no drafts, 2026-12-13: 0.0582, 5.9 %, 0.2019). The verification steps themselves are at the noise floor, and a
repeated run differs by less than 0.0005. **A higher skip weight for the drafted tokens stays off**: 0.1 costs nearly as
much as 0.1 for every token did (0.094, 7.8 %, 0.244), also at the steps' first rows (mean KL 0.077 vs 0.046-0.048), whose
states come from the drafted ones; 0.07 already raises the NLL by 3 % and saved nothing here. The ms per token include
writing the dump and the steps' fixed size; they are not chat speeds.

**Prompts** (per expert call of a 1152-token chunk, `FRAME_QWEN4_DEBUG_TIMING`, 128 random experts in
[qwen4/test_moe_prompt.py](qwen4/test_moe_prompt.py)'s setup):

- **Kept: the SiLU of the experts vectorized** (`exp4`, a NEON exp with a polynomial of degree 6, 1-2 ulp; glibc 2.35
  of the image has no vector `expf` for aarch64): the SiLU stage (with the packing of its output) 2.2-2.6 ms in this
  test (6.8 ms in the server before, not measured in the same setup); 16 experts: 80.7 -> 77.9 ms per call (medians).
  The layer's output differs from the old library's by a relative RMS of 5e-9 (1 % of the values in the last bits).
- **Kept: tiles of 12 rows in `gemm_cols32`** (`kai8::tile<3>`, the rest in 8 and 4; `FRAME_QWEN4_TILE_ROWS=8` for
  the old ones): gate/up 42.5-43.0 -> 41.8-41.9 ms, down 26.8-27.0 -> 26.2-26.4 ms, bit-identical (each row's sums
  do not depend on the tile). Less than the tile benchmark's 5-8 %. Decoding is unchanged (at most 8 rows).
- In the server (the unit's config and settings, alternately, best of 2): 4096-token prompts 100.1 / 97.3 t/s
  (old) vs 100.2 / 101.1 t/s (new); the mean of all four runs per side 97.9 vs 99.4 t/s, +1.6 %, within the noise.
- **Not kept: `hc_mix`'s prompt products in int8 with `smmla`** (the decoding steps' arithmetic: the rows quantized in
  groups of 32, the weights' group-32 scales; blocks of 4 rows x 8 columns): ~330-440 GMAC/s, about oneDNN's BF16
  (~325), and packing the weights and rows in pairs cost ~2 ms more per call: 29-30 vs 26-28 ms per 1152-row call in
  [qwen4/test_hc_mix.py](qwen4/test_hc_mix.py), with 20 times the error against the BF16 reference (7.9e-3 vs
  3.7e-4). Larger blocks do not fit the 32 NEON registers with a float32 accumulator per group; packing the weights
  once would take ~320 MB.
- In a chat test with the new library (6 prompts x 2, the unit's settings): 9.2 t/s (median 9.3), as before.
- With the new library and the committed `cpu_mtp.py` mounted (no trace mode): edits 14.0 t/s (13.8-14.2, 85.8 %
  accepted, prompt 95.7 t/s), as on 2026-12-13; the retrieval test at 8k 39/44 correct, as the reference of
  2026-12-12 (whole-layer decoding ops), answers identical 40/44, mean KL divergence 0.039 with 4 flipped top tokens
  over 291 positions (the prompts' changes of 2026-12-13 and these in it).

**The memory dips** of 2026-12-12/13 (single 5-s samples ~1 GiB below the steady level): `MemAvailable` sampled every
second through the four prompt runs and the chat test above, with the largest processes logged below 3 GiB, never went
below 3.15 GiB (steady 3.2-3.4 GiB). Not reproduced; their cause remains unknown.

## Qwen4-35B-A3B: verification steps, prompts, the SSD's reads and the memory (2026-12-13)

**Where a token's time goes, end to end.** The trace of the test server (no drafts, chats): `model.forward` 87-88 ms
per one-token step (the C++ stages ~85 ms of it), `compute_logits` (the lm_head) 9-10 ms, sampling ~2 ms, the
runner's other work ~3 ms: ~100 ms per step, i.e. the ~10 t/s of the chat test without drafts. The lm_head is outside
the decoding ops, which is why the profile's ~88 ms per token looked faster than the benchmark.

**What a verification step costs** (`FRAME_QWEN4_DEBUG_TIMING` now prints the stage times and the experts per step
size, `decode_step.h T=n`; drafts forced with `FRAME_NGRAM_STEP_COSTS=1,...,1`, 6-8 chats): 8 tokens take 323-353 ms
against 87-88 ms for one. Per layer:

| Stage (us per layer) | 1 token | 8 tokens |
|---|---|---|
| Routed experts: gate and up projections | 292 | 1635-1753 |
| Routed experts: down projections | 193 | 938-1018 |
| Waiting for the SSD | 350-420 (0.6-0.8 experts) | 1450-3600 (1.8-3.9 experts) |
| Gated DeltaNet input projection | 343 | 567-585 |
| Hyper-connections (mix) | 319 | 743-760 |
| Experts per layer (distinct / token pairs) | 8 / 8 | 31-33 / 64 |

So the extra cost of the drafted tokens is their experts: ~4 times as many distinct experts to read from memory and
from the SSD, at ~80 instead of ~60 us per expert (the products are slowed by the SSD's concurrent reads, see
[below](#qwen4-35b-a3b-ssd-reads-lm_head-and-pipelined-prompts-2026-12-08)). The dense layers cost little more.

- **Kept: the experts that several tokens of a step share with the GEMM kernel** (`kai8::tile`, which reads a block of
  the weight once for 4 rows; the GEMV once per row): 46 of the 64 pairs belong to the ~14 experts shared by 3 or
  more tokens. Gate and up 1753 -> 1604 and 1751 -> 1609 us per layer, down 1018 -> 950 and 1009 -> 950 us (two
  alternating pairs of runs), ~2.5 % of an 8-token step (353 -> 348 ms). `FRAME_QWEN4_EXPERT_GEMM_ROWS` (default 3,
  as the dense projections; 100: off). The decode check against the compiled graph
  (`FRAME_DECODE_CHECK`, 8-token steps) differed as much with it as without it (largest KL per step 0.11 vs 0.21 on
  average, the same rollback differences), and three of the four runs of the A/B (6 forced-draft chats each, GEMM off
and on) made exactly the same steps (863 one-token and 123 eight-token steps, etc.), so the answers did not change.
One-token steps are unchanged.
- **Kept: an expert that an earlier token of the step reads anyway is not skipped** for a later one (the skip
  weight only saves reads; before, a drafted token could leave out an expert that was being read for another).
- **Not on by default: a higher skip weight for the drafted tokens** (`FRAME_QWEN4_DRAFT_SKIP_WEIGHT`, default
  `FRAME_QWEN4_SKIP_WEIGHT`). With 0.1, alternately 0.05 / 0.1 / 0.05 / 0.1:

| Test | 0.05 (as the first token) | 0.1 for the drafted tokens |
|---|---|---|
| Chat (6 requests) | 9.6 / 9.5 t/s | 9.6 / 9.6 t/s |
| Edit | 13.5 / 13.4 t/s (85.8 % accepted) | **14.7 / 14.8 t/s** (85.8 % accepted) |

  But the accepted tokens' states and the logits that accept them then use fewer experts, and in an edit most of the
  output comes from drafted positions. The replay cannot measure it (requests with log-probabilities get no
  drafts); skipping at 0.1 for every token cost 1.6 times the noise floor's KL divergence (0.094 vs 0.060,
  [below](#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11)), which bounds it from above. Off
  until it can be measured (measured on 2026-12-14 with the replay through verification steps, [above](#qwen4-35b-a3b-the-replay-through-verification-steps-the-prompts-silu-and-tiles-2026-12-14): it costs
  quality, stays off).
- **The SSD's reads in more parts** (`FRAME_QWEN4_READ_PARTS`, default 4; no drafts, 4 chats each, alternately):
  4 parts 101.1-103.5 ms per token (wait 304-360 us per layer), 8 parts 102.4-103.1 ms (293-343 us), 16 parts
  105.0 ms (365 us). No gain: an expert's ~500 us is its transfer at the SSD's speed, not the latency of a queue.
  So reading the gate and up projections first, to compute them while the down projection is read, could save at
  most their ~40 us per waited expert (~1 ms per token); not done.
- **Not done: the attention layers and the PLE inside `decode_layers`** (to save the ~24 wake-ups of the OpenMP
  threads per token, ~1 ms). `decode_attn` calls the QSA ops, which open their own parallel regions
  (`at::parallel_for`); they would have to become stages of the team. ~1 % of a token, which the benchmark cannot
  resolve (the longer spin, which saved as much, measured nothing).
- **The rest of a token** is at the memory's speed: the Gated DeltaNet's input projection (12.6 MB in 343 us,
  ~37 GB/s), the lm_head (254 MB of int4 in ~7.3 ms), the hyper-connections (int8, ~27 GB/s; int4 cost quality on
  the T480). Nothing changed.

**Prompts.** Where a 1152-token chunk (~12.4 s, 4096-token prompts) goes, from the op trace and the torch profiler
of one chunk: the routed experts `moe_experts_cached` 4.4-4.9 s (40 %), the GPU's projections 2.1 s (`frame_vk::linear`,
of which its 20 % CPU share 1.0 s: the GPU is otherwise idle while the CPU works), the 80 hyper-connections' mixes
1.9-2.0 s, `gdn_prefill` 1.3-1.8 s, the QSA attention 0.3-1.0 s. The experts' stages per call
(`compute_experts_gemm`, `FRAME_QWEN4_DEBUG_TIMING`, the average over the chunks): packing 16 ms, gate and up 38 ms,
SiLU 11.5 ms, down 22 ms, waiting for the SSD 10 ms. `kai8::tile` itself reaches 475-515 GMAC/s on these shapes in a
benchmark (tiles of 12 rows 5-8 % faster than 8 there, 16 slower; not tried in the server), while the experts got ~250
GMAC/s in the server: the rest was the overhead around it.

- **Kept: each prompt token quantized once per layer** (`pack_all_rows4`), and each expert's tiles gathered from
  those rows (a row's int8 bytes do not depend on the other rows of its tile), instead of quantizing a token again
  for each of its 8 experts; the packing and SiLU stages now take the experts one by one from a shared counter (they
  were split statically over the 5 unequal cores): packing 16 -> 3.9 ms, SiLU 11.5 -> 6.8 ms per call. **The
  same bytes**: the layer's output was bit-identical to the old code's in a test with 16 random experts and 1152
  tokens.
- **Kept: the hyper-connections' gates from a table** of all 65536 BF16 values (sigmoid of the BF16 up projection,
  computed once with the same code): `hc_mix` 22.2 -> 19.5 ms per 1152 rows (the mix 4.4 -> 1.7 ms), bit-identical.
  Its two BF16 products (7.6 + 7.1 ms, ~325 GMAC/s with oneDNN) are most of the rest; an int8 product with SMMLA would
  be ~2 times as fast but quantizes the activations (the decoding steps already do), not tried.
- **Not kept: the down projection in blocks of 8 columns** (`FRAME_QWEN4_DOWN_COLS`, default 32): 22.6 -> 25.7 ms,
  as each block reads every expert's activations again.
- **Not kept: the pipelined Gated DeltaNet layers** (`FRAME_QWEN4_GDN_PIPELINE_TOKENS=512`, off since 2026-12-08 for
  slowing decoding, which no longer uses the compiled graph): 92.2 vs 91.9 t/s, no gain now.

Prompts, old against new (the decoding changes above in both; the unit's config and settings, alternately):

| Test | Before | Packed once, gate table |
|---|---|---|
| Prompt, 4096 tokens | 92.5 / 90.7 t/s | **99.7 / 98.5 t/s** |
| Code context of 6.4k tokens: prompt | 85.2 / 84.6 t/s | **87.7 / 89.0 t/s** |
| Chat (6 requests) | 9.4 / 9.4 t/s | 9.3 / 9.4 t/s |

**The full benchmark** (`bench_http.py --repeat 2`, the unit's config and settings, the final build of this section;
against the run of [the section below](#qwen4-35b-a3b-the-read-ahead-after-the-awaited-reads-openmps-spin-2026-12-12),
which had the OpenMP spin that was then dropped):

| Test | 2026-12-12 | 2026-12-13 |
|---|---|---|
| Generation (256 tokens, repeated text) | 11.5 t/s | 11.4 t/s (82 % accepted) |
| Chat (12 requests, up to 512 tokens) | 9.5 t/s | 9.4 t/s (8.7-10.2, 43 % accepted) |
| Code context of 6.4k tokens | prompt 83.1, generation 8.6 t/s | prompt **90.7**, generation 8.7 t/s |
| Code context of 16k tokens | prompt 81.8, generation 8.6 t/s | prompt **88.1**, generation 8.6 t/s |
| Edit | 13.7 t/s | **14.0 t/s** (13.8-14.1, 86 % accepted; prompt 94.3 t/s) |
| Prompt | 90.9 t/s | **97.4 t/s** (4096 tokens) |

  `MemAvailable` stayed at 3.1-3.4 GiB, with one sample of 2.31 GiB (below). The prompt changes give the same
  values and the one-token steps are unchanged: the replay of the final build below.

**Tools added:** [qwen4/replay.py](qwen4/replay.py), the replay test (until now a script outside the repository; with
its reference of 2026-12-11, it gave the same values for the final build: mean KL 0.0582, 123 top tokens changed,
NLL 0.2019, 111.6 ms per token), [qwen4/test_moe_prompt.py](qwen4/test_moe_prompt.py) (the prompts' experts with and
without the shared packing, bit-identical for 13, 678 and 1152 tokens), [qwen4/test_hc_mix.py](qwen4/test_hc_mix.py)
(hc_mix against PyTorch, relative error 4-6e-4) and [qwen4/bench_kai8_tiles.cpp](qwen4/bench_kai8_tiles.cpp) (the
tile benchmark above). The Gemma 4 E4B configuration was smoke-tested with the type-checked `cpu_mtp.py` and
`frame_prefill.py` mounted (2048-token prompt 558.7 t/s, chat 20.1 t/s with MTP). The benchmarks of this section ran
with the extension and modules mounted into the published image, not a rebuilt image.

**The memory** (`MemAvailable` every 5 s through this session's runs, the unit's settings): 11.4-12.7 GiB before a
start (what else ran differed through the day), ~3.5 GiB once the server is up (most of the drop during its warm-up,
without a dip below that), and a steady 3.1-3.4 GiB during chats, edits, prompts and the 16k contexts of the full
benchmark. So the server takes ~8-9.5 GiB, depending on the starting point. The full benchmark's least value, 2.31
GiB, was a single sample ~1 GiB below the steady level during the chat test (the samples before and after it 3.38
and 3.39 GiB); the 2.21 GiB of 2026-12-12 may be the same kind of short dip. Its cause (a transient allocation of the
server or of another program) was not found. The 1.0-1.28 GiB of the earlier run of 2026-12-12 started from a lower
level: 2.5 GiB at its first sample, against 4.6-5.2 GiB in the later runs.

## Qwen4-35B-A3B: the read-ahead after the awaited reads, OpenMP's spin (2026-12-12)

A profile with the expert cache's counters (per layer of a steady chat without drafts, `FRAME_QWEN4_DEBUG_TIMING`):
0.96 experts missing, of which 0.65 waited for (~440 us), 1.2 experts read ahead for the next layer, 0.81 of them
used; the SSD had a read in flight for ~1.3 of the layer's ~2.2 ms. So it is not saturated: the waits are the latency
of single experts (~690 us each). Changed:

- **The read-ahead waits for the step's own reads** (`ExpertCache::prefetch(..., after_demand)`, decoding steps only):
  it was started ~60 us after the layer's missing experts and shared the SSD with them. Now its reads start when the
  reads that the step waits for are done: ~500 instead of ~690 us per expert waited for (the same 0.65-0.68 per layer),
  the wait per layer 443 -> 293-345 us in the steady chats. `FRAME_QWEN4_PREFETCH_AFTER=0` restores the old order.
  Prompts are unchanged (each chunk's ~150 reads per layer).
- **The 12 us of the Gated DeltaNet layers' first stage** (TODO.md): the stage times now count the first stage of each
  parallel region apart. Inside a region it takes 0.9 us; the ~12 C++ calls per token that start with a Gated DeltaNet
  layer (after an attention layer or the PLE) took 49-51 us there, and the ~12 starts of `decode_attn` 62-65 us: the
  OpenMP threads had gone to sleep, as libgomp spins only 300k iterations (~0.1-0.2 ms here) before it sleeps.
  `GOMP_SPINCOUNT=10000000` (~3-6 ms): 8-15 us, ~1 ms per token in the profile (85.4 instead of 86.2 ms per step;
  `infinite` 7-10 us). **Not kept:** with drafts, the A/B below shows no gain beyond the noise, and the prompts were
  1-3 % slower (the GPU's prompt projections, while the CPU threads spin). Idle, the server used 11 ticks of CPU time
  in 10 s with it (10 without).
- **Not kept: the PLE's projection in int8** (groups of 32, FP16 scales, the SDOT kernel of the hyper-connections):
  1.55 -> 1.13 ms per token, but the replay's mean KL 0.0582 -> 0.0681 (top token changed 123 -> 126 of 2100, NLL
  0.2019 -> 0.2021; the replay is deterministic, so this is the int8's). On random data, most of its error was the
  weights' (0.63 of 0.79 %), not the activations'.

Quality: the deferred read-ahead and the spin change no arithmetic; the replay with the final code (and the spin)
gave the same values as the code before (mean KL 0.0582, 123 top tokens changed, NLL 0.2019).

**Old against new** (the same code, `FRAME_QWEN4_PREFETCH_AFTER` 0 / 1 alternately, without the spin; the unit's
config and settings; `bench_http.py` chat, edit, a 6.4k-token code context):

| Test | Read-ahead at once | After the awaited reads |
|---|---|---|
| Chat (6 requests) | 9.2 / 9.2 t/s | **9.4 / 9.4 t/s** |
| Edit | 13.4 / 13.4 t/s | **13.8 / 13.9 t/s** |
| Code context of 6.4k tokens | 8.4 / 8.7 t/s (49 / 45 % accepted) | 10.3 / 9.4 t/s (84 / 69 % accepted: not comparable) |

**The spin** (the final code, `GOMP_SPINCOUNT` alternately libgomp's default 300000 and 10000000, also `prompt`):

| Test | 300000 | 10000000 |
|---|---|---|
| Chat (6 requests) | 9.1 / 9.2 t/s | 9.3 / 9.2 t/s |
| Edit | 13.2 / 13.7 t/s | 13.4 / 13.6 t/s |
| Prompt (4096 tokens) | 91.7 / 91.3 t/s | 91.3 / 90.7 t/s |
| Prompts of the edit / the 6.4k code context | 89.4 / 90.2, 86.1 / 86.4 t/s | 87.1 / 87.0, 85.5 / 85.0 t/s |

**The full benchmark** (`bench_http.py --repeat 2`, the unit's config and settings, back to back with nothing else;
compared with the run of the section below). It ran with the spin of 10000000, which was then dropped (decoding the
same within the noise, prompts 1-3 % faster without it):

| Test | Earlier on 2026-12-12 | Now |
|---|---|---|
| Generation (256 tokens, repeated text) | 10.8 t/s | **11.5 t/s** (82 % accepted) |
| Chat (12 requests, up to 512 tokens) | 9.2 t/s | **9.5 t/s** (9.1-10.2, 43 % accepted) |
| Code context of 6.4k tokens | 84.2 / 8.4 t/s | prompt 83.1, generation **8.6 t/s** (8.3-8.9) |
| Code context of 16k tokens | 83.3 / 8.4 t/s | prompt 81.8, generation **8.6 t/s** (8.4-8.9) |
| Edit | 13.5 t/s | **13.7 t/s** (13.5-14.0, 86 % accepted) |
| Prompt | 89.2 t/s | **90.9 t/s** (4096 tokens) |

  The least `MemAvailable` during the run (5 s samples) was 2.21 GiB (4.5 GiB at the first sample; the run of the section below:
  1.0-1.28 GiB). This run had no retrieval test after the speed tests.

## Qwen4-35B-A3B: hyper-connections, expert selection, QSA and PLE in the decoding ops (2026-12-12)

A profile of the decoding steps (`FRAME_QWEN4_DEBUG_TIMING`: the time from barrier to barrier of each stage of
[qwen4/decode_step.h](qwen4/decode_step.h); timers around the Python of
[decode.py](../agx_ai/vllm/frame/qwen4/decode.py); no drafts, 4 chats of 256 tokens, the unit's settings) put ~85 of
~88 ms per token in the C++ stages. The largest: the experts' SSD reads waited for (~430 us per layer, 17 ms per token),
the Gated DeltaNet's input projection (14 ms), the routed experts (21 ms), the 81 hyper-connections (13 ms), the
lm_head (8.5 ms, outside the step). Changed:

- **The next layer's router, read twice** (for the read-ahead of its experts, from this layer's input, and for its
  own choice): the guess now uses an int4 copy of it (KleidiAI, [quant.py](../agx_ai/vllm/frame/qwen4/quant.py)'s
  `pack_int4`, 0.3 instead of 1 MB per layer, ~12 MB in all) on the already quantized activations, computed beside the
  shared expert while thread 0 chooses the experts. The read-ahead found about as many experts (0.65 vs 0.61 per layer
  waited for).
- **The expert selection** (thread 0, while the others compute the shared expert): most of its ~76 us per layer was
  starting the reads, `condition_variable::notify_all` waking all 16 I/O threads for each expert (a notify_one per
  read was slower still: 122-132 us). Now the reads of a call are queued together and one `FUTEX_WAKE` wakes as many
  threads as there are reads: the choice 44 us (34 of it the cache and the wake-up), the read-ahead 38 us after the
  shared expert. A spinning I/O thread instead of the wake-up (24 us) started 3 of each expert's 4 reads one wake-up
  later, from a small core: 60 us more waiting per layer, not kept. A step waits for an expert's read by spinning
  instead of sleeping in a condition variable.
- **The QSA layers' Python:** `_attend` took ~0.6 ms per layer around ~0.21 ms of ops (~20 PyTorch calls for slices,
  conversions and the selection). One op per layer (`decode_attn`) now calls the projections, `qsa_prepare`,
  `qsa_select`, `qsa_attention` and the output with the MoE half from C++; the indexer's scores beyond 2048 tokens
  are a C++ kernel too (`qsa_scores`: the same values to 3e-7, 0.43 instead of 2.7 ms for 8192 groups in a test, i.e.
  per QSA layer at a 32k context; [test_qsa_scores.py](qwen4/test_qsa_scores.py)). The 10 QSA layers 25.7 -> 22.8 ms
  per token.
- **The PLE's n-gram reads** (16 rows of 256 bytes per token from the SSD) start before the first layer
  (`read_rows_start`; their ids depend only on the tokens) and go before the queued expert reads: 0.5-0.7 ms of
  waiting per token -> 0.06 ms.
- **The hyper-connections**: the int8 projections' scales in FP16 (the largest relative rounding error 6e-4, a few of
  them subnormal; the int8 step is 8e-3), blocks of 8 rows / 32 values for the uneven cores: 84 + 80 -> 80 + 80 us per
  mix. They read ~2.1 MB per projection at ~27 GB/s (the int4 GEMVs of the larger projections 32-33 GB/s, as their
  stages are longer): memory-bound, as is most of the rest.

Per layer and stage (us, the second profile's steady chats; `decode_step.h` lines moved):

| Stage | Before | After |
|---|---|---|
| Hyper-connection: down / up projection (x 2 per layer) | 84.3 / 80.2 | 80.1 / 79.6 |
| Router, shared gate, activations | 62.1 | 32.9 |
| Expert choice (thread 0) and the shared expert's first half | 80.3 | 60.1 |
| Waiting for the SSD | 428 | 460 (run-to-run spread ~430-500) |
| First stage of a Gated DeltaNet layer | 7.8 | 19.7 (not explained) |
| QSA layers (per token, from Python) | 25.7 ms | 22.8 ms |
| PLE (per token) | 2.1 ms | 1.8 ms |

- **Quality** (the replay of 2100 tokens of 7 reference answers, the unit's settings, back to back): mean KL 0.0596 ->
  0.0582, top token changed 5.5 -> 5.9 %, NLL of the reference text 0.198 -> 0.202, at the noise floor (0.059, 5.8 %,
  0.197 for the old code against itself); 120.9 -> 116.8 ms per token there (without drafts, incl. prompts). The
  layer-by-layer comparison with the compiled graph (`FRAME_DECODE_CHECK` of the test setup) and a 6036-token prompt
  (the indexer's scores) as before.
- **Old against new** (the image's code against the new code, the unit's config and settings, `bench_http.py` chat,
  edit and a 6.4k-token code context, alternately old, new, old, new):

| Test | Old | New |
|---|---|---|
| Chat (6 requests) | 8.8 / 8.8 t/s, 47 % accepted | **9.2 / 9.2 t/s**, 47 % accepted |
| Edit | 12.9 / 12.6 t/s | **13.0 / 13.2 t/s** |
| Code context of 6.4k tokens | 8.3 / 8.2 t/s | **8.7 / 9.6 t/s** |

- **The full benchmark** of the new code with the unit's config and settings (`bench_http.py --repeat 2`, the code
  contexts 3 requests each; the first at these settings since the decoding ops):

| Test | 2026-12-12 |
|---|---|
| Generation (256 tokens, repeated text) | **10.8 t/s** (82 % accepted) |
| Chat (12 requests, up to 512 tokens) | **9.2 t/s** (8.8-9.9, 43 % accepted) |
| Code context of 6.4k tokens | prompt 84.2, generation **8.4 t/s** (8.3-8.6) |
| Code context of 16k tokens | prompt 83.3, generation **8.4 t/s** (7.2-9.9) |
| Edit | **13.5 t/s** (86 % accepted) |
| Prompt | 89.2 t/s (4096 tokens) |
| Retrieval at 8k / 16k | 32+7 / 32+9 = **80/88** (39/44 answers at 8k identical to v0.35.0's quick run of 2026-12-11, mean KLD 0.027) |

  At least 1.28 GiB of `MemAvailable` was left during the run (5 s samples), 1.0 GiB in the first 2 minutes after the
  server's start; with the 4.3 GB cache of the run in the section below, 1.93 GiB.

## Qwen4-35B-A3B: n-gram step costs and the full benchmark (2026-12-12)

The n-gram proposer drafts only as many tokens as maximize the expected tokens per cost of the verification step
(`FRAME_NGRAM_STEP_COSTS`, [skipped experts and n-gram drafts](#qwen4-35b-a3b-skipped-experts-and-n-gram-drafts-2026-12-09)).
Its costs were measured with the compiled graph; the whole-layer ops made one-token steps much cheaper than
verification steps of several tokens, as those still read every token's experts.

- **The costs again:** the published image with the unit's settings, 6 chats of 256 tokens per run with the drafts
  capped at 1, 2, ... 6 tokens (and once uncapped, for 8-token steps), the median duration of each step size
  (`model.forward`, 100-2500 steps each):

| Tokens per step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| ms (2026-12-12) | 96 | 143 | 178 | 235 | 263 | 294 | 304 | 345 |
| Relative cost, now | 1 | 1.49 | 1.85 | 2.45 | 2.74 | 3.06 | 3.17 | 3.59 |
| Relative cost before (compiled graph, 2026-12-08) | 1 | 1.81 | 2.03 | 2.19 | 2.47 | 2.59 | 2.81 | 3.13 |

  One drafted token now pays from an acceptance estimate of 0.49 (before 0.81), long drafts a little less.
- **Old against new costs** (`bench_http.py` chat, a 6.4k-token code context and an edit, alternately old, new, old,
  new; **by mistake with the unit's old settings**, experts below 0.15 skipped and a 4.3 GB cache: the test server's
  script still had them):

| Test | Old costs | New costs (now the default) |
|---|---|---|
| Chat (6 requests) | 10.0 / 10.1 t/s, 29 / 36 % accepted | **10.2 / 10.5 t/s**, 42 / 42 % accepted |
| Code context of 6.4k tokens | 9.0 / 8.9 t/s | **9.7 / 9.5 t/s** |
| Edit | 17.8 / 19.0 t/s | **18.4 / 19.2 t/s** |

- **The full benchmark** (the published image, the new costs; `bench_http.py --repeat 2`, the code contexts 3 requests
  each) against the last one of 2026-12-09 / 2026-12-10. **Both with experts below 0.15 skipped and a 4.3 GB cache**
  (for 2026-12-12 by mistake, as above), so this compares the decoding ops, not the unit's configuration; at the
  unit's settings (0.05, 5 GB) the same code gives chat 8.8 and edits ~12.8 t/s, see
  [the section above](#qwen4-35b-a3b-hyper-connections-expert-selection-qsa-and-ple-in-the-decoding-ops-2026-12-12):

| Test | 2026-12-09/10 (compiled graph, skip 0.15, 4.3 GB) | 2026-12-12 (whole-layer ops, skip 0.15, 4.3 GB) |
|---|---|---|
| Generation (256 tokens, repeated text) | 7.8 t/s | 11.9 t/s (83 % accepted) |
| Chat (12 requests, up to 512 tokens) | 7.4 t/s | 10.2 t/s (9.8-10.5, 42 % accepted) |
| Code context of 6.4k tokens | prompt 81-83, generation 6.7 t/s | prompt 82.1, generation 8.9 t/s |
| Code context of 16k tokens | prompt 81-83, generation 6.4 t/s | prompt 80.6, generation 9.0 t/s (8.3-10.2) |
| Edit | 12.9 t/s | 18.9 t/s (86 % accepted) |
| Prompt | 90.5 t/s (2048 tokens) | 89.7 t/s (4096 tokens) |
| Retrieval at 8k / 16k | 82-83/88 | 32+7 / 32+11 = 82/88 |

  At least 1.93 GiB of `MemAvailable` was left during the run (5 s samples); the server took ~8.9 GiB of the 11.4 GiB
  available before it started. The retrieval answers at 8k were 40/44 identical to v0.35.0's quick run of 2026-12-11
  (still with skip 0.15), mean KLD 0.039 (4 top tokens changed of 277).

## Qwen4-35B-A3B: decoding steps without the compiled graph (2026-12-11)

**Profile.** A wall-clock trace of the decoding steps (each custom op and the gaps between them, no drafts) put
~46 of 130 ms per token in the compiled graph *between* the large ops. torch.compile ran a layer as ~20 small
operations, each its own OpenMP parallel region with conversions, for very little data (e.g. 193 us per layer for the
shared expert's two small GEMVs and a residual add). The 30 Gated DeltaNet layers took 1.36 ms each, the largest item,
of which vLLM's recurrent kernel 0.18 ms (it walks the 64 KB float32 state of a head twice for every 8 columns).

**The decoding ops** ([qwen4/decode_step.h](qwen4/decode_step.h),
[decode.py](../agx_ai/vllm/frame/qwen4/decode.py)): for steps of one request with up to 8 tokens (decoding and
verification steps), the model bypasses the compiled graph. A run of Gated DeltaNet layers is one op, each layer one
parallel region whose stages (hyper-connection, projections, convolution, recurrence, gated norm, MoE with the shared
and routed experts) take blocks from a counter between spinning barriers. The attention layers keep qsa.py's ops between
two such ops, the PLE layer has one. The weights are registered once. Verification steps keep their recurrent
states and inputs, and `decode_rollback` recomputes the accepted tokens.

- **Exactness:** layer by layer from the same input, the convolution states are bit-identical, and the outputs differ
  at the BF16 rounding of the hyper-connection streams, except at exact ties of the router's 8th and 9th logits
  (BF16). The recurrent states differ by ~1e-3: vLLM's kernel computes beta = 1 / (1 + exp(-b)) in BF16 (`std::exp` of
  a `c10::BFloat16` returns one, and `1 + ...` and `1 / ...` stay BF16). With that rounding imitated, it matches a
  float64 reference to 4e-8; this path keeps beta in float32. The rollback restores the first layer exactly; later
  layers differ only through the rounding of 1 vs several query rows in the existing QSA op. Without drafts, greedy
  outputs are identical from run to run (the compiled path summed the experts in the order their reads completed).
- **The quality of skipped experts, measured properly.** `bench_http`-style retrieval answers are short. Replaying
  2100 tokens of 7 greedy reference answers (old code, nothing skipped) through decoding steps
  (`--enable-trace-replay`, `/inference/v1/generate` with `trace_decode_token_ids`, top-20 log-probabilities):

| Configuration | ms per token | Mean KL | Top token changed | NLL of the reference |
|---|---|---|---|---|
| Old code, nothing skipped, again (noise floor) | 158.6 | 0.059 | 5.8 % | 0.197 |
| Old code, skip 0.15, 4.3 GB (production until now) | 137.5 | 0.234 | 11.3 % | 0.386 |
| New ops, nothing skipped, 4.3 GB | 127.0 | 0.061 | 6.0 % | 0.200 |
| New ops, nothing skipped, 5 GB | 125.9 | 0.062 | 6.0 % | 0.202 |
| New ops, nothing skipped, 5 GB, 12 read ahead | 129.8 | 0.061 | 6.0 % | 0.200 |
| **New ops, skip 0.05, 5 GB (now)** | **122.7** | **0.060** | **5.5 %** | **0.198** |
| New ops, skip 0.1, 5 GB | 112.9 | 0.094 | 7.8 % | 0.244 |
| New ops, skip 0.15, 5 GB | 103.1 | 0.192 | 10.6 % | 0.361 |
| New ops, skip 0.15, 4 read ahead, 4.3 GB | 110.1 | 0.281 | 13.1 % | 0.460 |

  The skipping at 0.15 (2026-12-09) cost 4 times the noise floor's KL divergence and doubled the NLL of the reference
  text, which the retrieval test (within its noise) had not shown. Now 0.05 with a 5 GB cache
  ([vllm-qwen4.container](vllm-qwen4.container)): 11 % faster than production was, at the noise floor. Without the
  skipping, ~0.9-1.1 ms per layer are spent waiting for the SSD (`FRAME_QWEN4_DEBUG_TIMING` prints the stages).
- **Where the time goes now** (per layer, no drafts): the int4 projections at 26-32 GB/s (KleidiAI's GEMV reads 37.5-39.5
  GB/s alone; the SSD's reads and the rest of the system cost the difference), the hyper-connections 2 x ~180 us, the
  recurrence 77 us (was 179). A verification step of 2 / 3 tokens costs 1.25 / 1.76 times one token (before 1.81 /
  2.03); 8 tokens ~4.2 times, as each token reads its own experts.
- **Smoke test** of the built image with [config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml) (n-gram drafts) and the
  unit's settings: chats 9.5 t/s (105.5 ms per token; 7.3 t/s on 2026-12-11 before this), a 30k-token prompt 77.8 t/s
  and 6.6 t/s after it, at least 2.0 GiB of `MemAvailable` left. The full benchmark and the step costs of the n-gram
  drafting: [the section above](#qwen4-35b-a3b-n-gram-step-costs-and-the-full-benchmark-2026-12-12).

## vLLM v0.35.0 (2026-12-11)

v0.35.0 (2026-12-08) instead of v0.34.0, in the same image tag. The official image has Python 3.14 instead of 3.12, and
the same PyTorch (2.14.0) and GCC. The size of the image grows from 3.98 to 4.10 GB.

**Comparison** (`bench_http.py` with one request per test and `quality_http.py` at 8k tokens, both images back to back;
quick runs on a warm device, not comparable with the table at the start):

| Model | Test | v0.34.0 | v0.35.0 |
|---|---|---|---|
| E4B | Chat / edits | 20.8 / 38.6 t/s | 20.8 / 38.3 t/s |
| | 32k tokens of context: prompt / generation | 456 / 13.7 t/s | 454 / 13.6 t/s |
| | 47k tokens: prompt / generation | 423 / 12.7 t/s | 426 / 12.6 t/s |
| | Image (1280x960), whole request | 6.16 s | 6.28 s |
| | Retrieval | 42/44 | 42/44 (44/44 identical, mean KL divergence 0.0003, no top token changed) |
| E2B | Chat / edits | 28.5 / 57.9 t/s | 28.6 / 57.6 t/s |
| | 32k tokens of context: prompt / generation | 1151 / 21.3 t/s | 1131 / 20.9 t/s |
| | Image, whole request | 5.19 s | 5.20 s |
| | Retrieval | 39/44 | 39/44 (44/44 identical, 0.0007, none changed) |
| Qwen4-35B-A3B | Chat / edits | 7.3 / 12.5 t/s | 7.3 / 12.4 t/s |
| | 30k tokens of context, 2 servers each: prompt / generation (5 questions) | 75 / 6.0 t/s | 78-79 / 6.0 t/s |
| | Retrieval | 40/44, again 39/44 | 39/44 |

- Greedy continuations of prompts of 1-200 tokens are identical for all 200 lengths with E4B and E2B. Tool calls,
  structured outputs, images, audio and video work. The KV caches hold as many tokens as before.
- Qwen4 is not reproducible: v0.35.0 gave 39 of v0.34.0's 44 answers (mean KL divergence 0.043, 5 top tokens changed), a
  second run of v0.34.0 40 (0.048, 4 changed). A single request at 30k tokens had generated only 5.8 instead of 6.6 t/s:
  another text, in which the n-gram drafts found less (25 instead of 75 % accepted). With 5 questions on 2 servers each,
  there is no difference.

**Memory.** v0.35.0 starts 4 renderer threads by default (`renderer-num-workers`; 1 before), each with a deep copy of
the tokenizer: the API server took 882 instead of 667 MiB with Qwen4, and 1189 instead of 990 MiB with Gemma 4. With one
request at a time, the configurations now set 1. Anonymous memory (with swap) of the two processes when idle, in MiB:

| Model | v0.34.0: API server + engine | v0.35.0, 1 renderer thread |
|---|---|---|
| E4B | 990 + 5398 | 1018 + 5315 |
| E2B | 995 + 5937 | 1024 + 5860 |
| Qwen4-35B-A3B | 667 + 4343-4395 | 733 + 4469 |

During a 47k-token prompt of E4B, `MemAvailable` fell by 9.5 GiB with both versions (to 1.9-2.2 GiB; `/tmp`, a RAM disk,
was nearly empty). Python 3.14 itself costs at most ~30-70 MiB in the API server.

**The port** of [vllm-cpu.patch](vllm-cpu.patch) and the modules of `agx_ai/vllm/frame`. What a merge without conflicts
did not show:

- vLLM restructured the KV cache specifications: `get_kv_cache_spec` is now `get_kv_cache_config`, which returns a
  `KVCacheLayerConfig` (the cache manager's parameters and the layout).
- The Gated DeltaNet metadata reads the number of state blocks for drafted tokens from the configuration instead of the
  specification, where this port had set it to 0: it would have read past the block table. The patch makes
  `get_mamba_num_speculative_blocks` return 0 on the CPU.
- `SpeculativeConfig.use_gemma4_mtp` was removed; the patch adds it again.
- v0.35.0 has a C++ top-k and top-p kernel for Arm, which would have replaced the patch's sampler. It is far faster than
  the full sort of v0.34.0 (24 ms), but the patch's `topk` is faster still when a request has a top-k (0.6 vs 1.5 ms for
  262k logits), so it goes first.
- v0.35.0 splits the last span of the CPU attention between the threads (vLLM's pull request 66855); the extension of
  [cpu_attn_quant](cpu_attn_quant/README.md) is built from the same source, so it has this too.

## Faster Vulkan shaders (2026-12-10)

The GEMM shader and the two large attention shaders take 24-36 % less GPU time
([vulkan_gemm](vulkan_gemm/README.md#the-gemm-shader-again-2026-12-10) has the analysis: too many loads from the GPU's
shared memory, avoidable instructions, and operands in conflicting registers). In the server, old and new shaders in the
same image and alternating (two runs each for E4B and Qwen4, one for E2B):

| Prompt | Before | Now | |
|---|---|---|---|
| E4B, 2048 tokens | 441-442 t/s | 556-558 t/s | +26 % |
| E4B, 16k | 401 t/s | 493-494 t/s | +23 % |
| E4B, 40k | 346-350 t/s | 401-408 t/s | +16 % |
| E2B, 2048 tokens | 1363 t/s | 1617 t/s | +19 % |
| E2B, 16k | 1156 t/s | 1349 t/s | +17 % |
| Qwen4-35B-A3B, 4096 tokens | 85.5-87.0 t/s | 89.9-90.1 t/s | +4 % |

Qwen4 gains little, as the GPU computes only the projections outside its experts. Decoding does not use the GPU.

**The CPU's share of the attention** (`FRAME_VK_PIPELINE_ATTN_CPU_SHARE`, E4B at 40k tokens): 25 % 401-408 t/s, 15 %
419, 10 % 411-416, 5 % 412, 0 % 409; no difference at 2048 and 16k tokens. Now 15 % by default; the gain is close to the
noise (the final run had 413 t/s).

**Quality** (retrieval at 8k and 30k tokens, without MTP): 82/88 correct, 81/88 with the old shaders, 84/88 answers
identical, mean KL divergence 0.0047 with 4 changed top tokens of 621. The old shaders repeated gave exactly the same
probabilities (KL divergence 0), so the difference does come from the shaders. The GEMMs are bit-identical (also at 224
combinations of odd sizes, [compare_versions.py](vulkan_gemm/compare_versions.py)), so it comes from the attention,
whose sums are rounded in another order (at most 4e-5 relative RMS). Its error against fp32 attention is unchanged
in all 12 test cases (1.3-1.5 %), so this is another rounding rather than a larger error; changes of the configuration that
should not matter gave 0.0021-0.0035 before. Most of it comes from a few positions (median 4e-6).

**Final runs** of the image: E4B generation 39.2 t/s, chat 19.5 t/s, edits 38.1 t/s, prompts 557 / 487 / 413 t/s
(2048 / 16k / 40k tokens), 990 MiB of `MemAvailable` left at the lowest; E2B chat 29.5 t/s, prompts 1574 / 1285 t/s
(2048 / 16k; lower than in the comparison above, not examined); Qwen4-35B-A3B chat 7.3 t/s, 2048-token prompt 90.5 t/s.

## Qwen4-35B-A3B: skipped experts and n-gram drafts (2026-12-09)

Measured on test servers (2026-12-08 and 2026-12-09) with the stage timers, then with the image of
[Dockerfile](Dockerfile).

**Uncached experts with a small router weight skipped** (`FRAME_QWEN4_SKIP_WEIGHT` in
[vllm-qwen4.container](vllm-qwen4.container), `moe_experts_cached` of [qwen4/qwen4_ops.cpp](qwen4/qwen4_ops.cpp);
lossy, 0: off). For batches of up to `gemv_max_rows` tokens (decoding and verification steps), the experts that are
neither in the cache nor being read into it, and whose router weight is below the threshold, are left out; the weights
of the others are scaled to the same sum. The SSD's reads cost the most per token, and most of the 1.7-1.85 experts
read per layer turned out to be the 6th-8th choices:

| Threshold | Experts read per layer | ms per token | Retrieval (8k + 16k) | Same answers / mean KL divergence / top tokens changed |
|---|---|---|---|---|
| 0 (before) | 1.7-1.85 | 180-203 | 83/88 | (the reference) |
| 0.05 | | barely any skipped: the missed experts' weights are mostly 0.05-0.1 | | |
| 0.1 | 1.0 | 166-174 | 82/88 | 81/88 / 0.021 / 7 |
| **0.15** | 0.38 | 149-156 | 82/88 | 84/88 / 0.020 / 4 |
| 0.2 | | 147-152 | 83/88 | 85/88 / 0.021 / 3 |

All within the noise floor of two equivalent builds (0.061, 12 changed). The retrieval test's answers are short, so
it checks few decoded tokens, where the skipping applies; prompts are not affected (their batches are larger). 0.15 is
the default. With it, the cache's contents decide which experts a token uses, so outputs are no longer reproducible
from run to run (they were not exactly before either, see below).

**Speculative decoding with n-gram drafts** ([config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml): `"method":
"ngram"`, up to 7 drafted tokens). The Gemma MTP path of the CPU runner ([vllm-cpu.patch](vllm-cpu.patch),
[cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py)) with a second proposer, `CPUNgramProposer`, and what a model with
recurrent states needs:

- **Rollback** ([qwen4/spec.py](../agx_ai/vllm/frame/qwen4/spec.py)): vLLM's speculative path keeps a Gated DeltaNet
  state per drafted token, which the CPU runner does not support. Here a verification step (one request of 2-8 tokens)
  runs as a short prompt chunk; each Gated DeltaNet layer keeps its state and convolution history from before the
  step and the step's inputs, and when drafts are rejected, the runner calls the model's `frame_spec_rollback`: the
  states are restored and the accepted tokens computed again (a recurrence over 1-7 tokens per layer). The PLE
  layers' convolution history is rolled back the same way; the QSA caches are indexed by position and need nothing.
  The recurrent states need no extra blocks per draft (vLLM would reserve 0.24 GiB more of the KV cache for 4
  drafts, which did not fit with 32k tokens), and the drafts stop at the blocks of 1152 tokens whose states prefix
  caching keeps.
- **The scheduler's placeholders:** a new request with a single token left to compute (all of its prompt but the last
  token from the prefix cache) was padded to 1 + 7 tokens with drafts of `-1`, for CUDA graphs; the CPU runner took
  them as tokens and the engine died. vllm-cpu.patch drops that padding on the CPU (this could also hit Gemma's MTP).
- **Correctness:** the greedy 300 tokens of an edit were identical with and without drafts (with and without the
  skipped experts; ~20 rejected drafts rolled back).
- **How many drafts:** a verification step costs much more than a decoding step, as each token reads its own experts
  (after a 2304-token prefix, 1-8 tokens: 160, 290, 324, 351, 395, 415, 450, 501 ms). With a fixed 4 drafts, edits
  were faster (300 tokens 47.1 -> 36.3 s) but a chat 16 % and a numbered list 43 % slower, from coincidental matches
  of 2 tokens. So the proposer checks every proposal against the tokens that follow, drafted or not, which gives each
  request an estimate p of the chance that a proposed token is right (per match length of 2-4 tokens, from 0.5, each
  check weighted 0.2) at no cost, and drafts the d tokens that maximize (1 + p + ... + p^d) / cost(1 + d), none if
  that is below 1 (`FRAME_NGRAM_STEP_COSTS`, `FRAME_NGRAM_PRIOR`, `FRAME_NGRAM_RATE`). Requests with logprobs get no
  drafts.

| Test (`bench_http.py`, skipped experts 0.15) | No drafts (2 runs) | One estimate per request from 0.8 (2 runs) | **Per match length from 0.5** (1 run) |
|---|---|---|---|
| Chat | 7.6 t/s | 7.4 t/s (34 % of the drafts accepted) | 7.5 t/s (37 %) |
| Code context of 6.4k tokens | 6.9 t/s | 6.5 t/s (30 %) | 6.8 t/s (41 %) |
| Code context of 16k tokens | 6.6 t/s | 6.2 t/s (25 %) | |
| Edit | 7.2 t/s | 12.9 t/s (84 %) | 12.9 t/s (84 %) |
| Generation (repeated text, temperature 0) | 8.0 t/s | 9.1 t/s (73 %) | |

**Not tried: Qwen's MTP drafter.** Qwen updated the MTP head on 2026-12-07 (see
[../vllm-rtx3090-qwen4](../vllm-rtx3090/changelog.md#the-updated-mtp-head-2026-12-08); its 3 shards are in the
Hugging Face cache here). It accepts ~61 % of 2 drafts in chats on the RTX 3090, where n-gram drafts find little:
with the step costs above, 2 drafts at that rate would give (1 + 1.22) / 2.03 = 1.09 times the tokens per time before
the drafter's own cost (a layer with its own 256 experts, read from the SSD as well, for each drafted token), and it
needs memory that is not there (`MemAvailable` ~1.3 GiB at the end of a 31k-token prompt).

**Not reproducible:** with or without drafts and without the skipped experts, the same prompt gave different
first-token log-probabilities in the first request after startup than in later ones ('One' -0.63 vs -0.47), and greedy
decoding chose 'one' while the logprobs request ranked 'One' first. Not investigated; it is presumably part of the
noise floor between equivalent builds of the quality tests.

**Result** (`bench_http.py --repeat 2`, the image of [Dockerfile](Dockerfile) with
[vllm-qwen4.container](vllm-qwen4.container)'s settings and [config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml)):

| Test | 2026-12-08 (section below) | No drafts, skipped experts (test server) | **2026-12-09 (this section)** |
|---|---|---|---|
| Generation, 256 tokens | 6.2 t/s | 8.0 t/s | 7.8 t/s (48 % of the drafts accepted) |
| Prompt, 2048 tokens | 84.0 t/s | 86.5 t/s | 88.7 t/s |
| Chat | 5.7 t/s | 7.6 t/s | 7.4 t/s (40 %) |
| Code context of 6.4k tokens | prompt 76.4 t/s, generation 5.2 t/s | prompt 82.7, generation 6.9 t/s | prompt 83.1 t/s, generation 6.7 t/s (37 %) |
| Code context of 16k tokens | prompt 74.2 t/s, generation 5.0 t/s | prompt 81.0, generation 6.6 t/s | prompt 82.2 t/s, generation 6.4 t/s (30 %) |
| Edit (2235 tokens copied) | prompt 80.7 t/s, generation 5.1 t/s | prompt 86.2, generation 7.2 t/s | prompt 88.7 t/s, **generation 12.9 t/s** (84 %) |
| Prompt, 31268 tokens | 74.5 t/s | | 80.8 t/s |
| Lowest `MemAvailable` | 1.32 GiB | | 2.56 GiB (11.6 GiB before the server; SteamVR not running) |

The skipped experts make decoding 25-35 % faster than on 2026-12-08, and the drafts make edits 1.8 times as fast;
chat and the code contexts came out ~3 % below the run without drafts, at the edge of the noise (the single run with
the per-length estimates had them within 1-2 %). The prompts' 3-8 % over 2026-12-08 are presumably the noise of the
runs (prompts do not skip experts or draft).

## Qwen4-35B-A3B: SSD reads, lm_head and pipelined prompts (2026-12-08)

The items of [TODO.md](TODO.md) after the section below, measured on test servers with the stage timers
(`FRAME_QWEN4_DEBUG_TIMING`) and microbenchmarks in the image.

**Why the decoding experts' products are slow.** The cached experts' products took ~0.15 ms per expert in the
server (0.09-0.10 in this session's runs) against 0.06 in a benchmark. Not from swapping (the engine had no memory in
zram and ~0 major faults while decoding), the clocks (the cores stayed at 2.96-3.15 GHz) or the SSD's interrupts
(all on core 0). The SSD's reads: in the benchmark (7 random cached experts of 4 layers per call, no reads of its
own), `O_DIRECT` reads of other experts on cores 0-2 slowed the products by 38 % with 4 reader threads (0.058 ->
0.081 ms per expert) and by 10 % with one; a `memcpy` of 16 GB/s on cores 0-2 slowed them as much as the ~3 GB/s of
the 4 readers. Each byte from the SSD costs the compute cores ~10 times what a byte copied by the CPU does; the UFS
controller is not DMA-coherent (no `dma-coherent` in its device tree node), so the kernel maintains the caches over
each read's buffer, presumably what the other cores pay for. So only reading less helps:

| Change | Measured |
|---|---|
| Not kept: 4 instead of 8 predicted experts read ahead | 74 % instead of 63 % of the experts read ahead used, but the hit rate 0.80 -> 0.76 and waiting 0.90 -> 1.11 ms per layer; 181-194 vs 188-194 ms per token, within the noise |
| Not kept: only the predicted experts with a probability of at least 0.05 read ahead | nearly none are (the next layer's router on this layer's input is not that sure): hit rate 0.74, waiting 1.17 ms per layer |
| Not tried again: other cache policies | simulated on 2026-12-07 ([below](#qwen4-35b-a3b-faster-experts-and-prompts-2026-12-07)): LRU is as good as the others |

**lm_head in two stages** (`TwoStageLMHead` of `quant.py`, `FRAME_QWEN4_LM_HEAD_CANDIDATES`, default 64; 0: the int8
lm_head): an int4 copy (KleidiAI, groups of 32, 288 MB, made from the int8 values when loading) gives all 248320
logits, then the 64 largest of each row are computed again from the int8 values, exactly as before. The int8 rows are
read from the checkpoint's file (`read_rows`, through the page cache) instead of being kept in memory, so the engine
needs ~200 MB less (RSS 7.97 -> 7.75 GB). The 16 largest logits are exactly the int8 ones, the argmax the same
([qwen4/test_lm_head.py](qwen4/test_lm_head.py)). Per token in the server: the int4 logits 7.3 ms, the top 64 1.6 ms
with `torch.topk` (one thread) -> 0.34 ms over 32 slices of the row, the int8 candidates 1.1 ms (0.27 ms when their
rows are in the page cache); 14.1 -> 8.1 ms in the test. Quality (`quality_http.py --tests retrieval --depth 8000
16000 --logprobs 10`, against the run of 2026-12-07 b): 83/88 answers (82 before), a mean KL divergence of 0.047
with 6 changed top tokens, less than the noise floor between two equivalent builds (0.061, 12 changed).

**The rest of decoding.** A native profile (`py-spy --native`) puts the Gated DeltaNet's convolution update at 0.7 %
of a token, mostly OpenMP's barrier (the Python profile's 3.5 % was misattributed), and the QSA layers' work is in
C++ since 2026-12-07; the rest is reading the weights. Not changed.

**Prompts.**

| Change | Measured (8192-token prompts, 2 runs each) |
|---|---|
| `FRAME_VK_CPU_SHARE` (the CPU's share of the rows of the GPU's projections) 10 / 20 / 30 % | 75.3-75.4 / 75.6-76.6 / 75.7-75.9 t/s: 20 % stays |
| `gdn_prefill`: each decay factor `exp(cum_i - cum_j)` computed once | 46.2 -> 44.9 ms per layer for 1152 tokens, the same values; kept |
| Off by default (`FRAME_QWEN4_GDN_PIPELINE_TOKENS=512`): the Gated DeltaNet layers of a prompt chunk in two halves pipelined over the GPU and the CPU (`pipelined_forward` of `gdn.py`: the GPU computes the second half's input projection while the CPU computes the first half's convolution and recurrence, then the first half's output projection while the CPU computes the second half's; split at a multiple of 64 tokens, so the CPU's work is the same) | prompts 75.5-76.1 -> 79.1-80.1 t/s, the same 24 greedy tokens (log-probabilities within 0.009), but decoding 185-196 -> 200-210 ms per token: the layers become ops opaque to torch.compile for every batch, and their small operations run one by one while decoding |
| Not kept: the whole model eagerly for prompt chunks, with or without the pipelined layers (decoding stays compiled) | 72.5-73.0 t/s eagerly, 75.5-75.8 with the pipelined layers: torch.compile's gain is as large as the pipeline's |
| Not possible: `torch.cond` on the number of tokens (both branches in the compiled graph) | Dynamo cannot pass vLLM's TorchScript objects (the packed weights' handles) into its branches |

`gdn_prefill` spends ~72 % of its time in its float32 matrix products (`perf`; ~84 GMAC/s). BF16 matrix instructions
would speed those up, but several of them feed the recurrent state, which carries their rounding errors from chunk to
chunk across a long prompt, for at most ~4 % of a prompt: not tried. (Done on 2026-12-16, +16 % at a 16k code
context: the state's error does not grow with the length, see
[above](#qwen4-35b-a3b-gdn_prefill-in-bf16-the-routers-gate-2026-12-16).) A GPU share of the experts (TODO.md) would need
the pipelined chunks above, and still waits for the SSD.

**Result** (`bench_http.py --repeat 2`, the image of [Dockerfile](Dockerfile),
[vllm-qwen4.container](vllm-qwen4.container)'s settings, now with a 4300 MB expert cache):

| Test | 2026-12-07 (section below) | 2026-12-08 (this section) |
|---|---|---|
| Generation, 256 tokens | 6.5 t/s | 6.2 t/s |
| Prompt, 2048 tokens | 84.1 t/s | 84.0 t/s |
| Chat | 5.7 t/s | 5.7 t/s |
| Code context of 6.4k tokens | prompt 74.8 t/s, generation 5.0 t/s | prompt 76.4 t/s, generation 5.2 t/s |
| Code context of 16k tokens | prompt 72.6 t/s, generation 4.8 t/s | prompt 74.2 t/s, generation 5.0 t/s |
| Edit (2235 tokens copied) | prompt 77.9 t/s, generation 4.9 t/s | prompt 80.7 t/s, generation 5.1 t/s |
| Prompt, 31268 tokens | 71.3 t/s | 74.5 t/s |
| Lowest `MemAvailable` | 1.33 GiB | 1.32 GiB (with the 0.3 GB larger expert cache) |

Generation at depth and in edits ~4 % faster, the long prompts 2-4 %; the generation test came out 5 % slower,
within this session's noise (the same build decoded at 182-199 ms per token, ±4 %), as the section below's 4-6 % in
the other direction. The quality of the two-stage lm_head is the retrieval run above; the rest gives the same values.

## Qwen4-35B-A3B: n-gram reads and hyper-connections (2026-12-07)

The remaining items of [TODO.md](TODO.md), investigated with the ops' timers and py-spy profiles of an 8192-token
prompt (per 1152-token chunk then: the experts ~38 %, the hyper-connections ~18-21 %, the compiled graph's
projections on the GPU ~15 %, the Gated DeltaNet ~14 %, the PLE's n-gram lookup ~7 %, the QSA layers ~9 %).

| Change | Measured |
|---|---|
| The PLE's n-gram rows (18432 random rows of 256 bytes per chunk from the 41 GB table) with `pread` on the 16 I/O threads (`read_rows` of [qwen4/qwen4_ops.cpp](qwen4/qwen4_ops.cpp), `POSIX_FADV_RANDOM`), instead of page faults on the memory map after `posix_fadvise(WILLNEED)` per page | the SSD served ~14k rows/s through the faults, ~110k/s to `pread` from 16 threads (as many as `O_DIRECT` 4 KiB reads: 110-145k/s with 16-32 in flight): ~1.3 -> 0.18 s per chunk; the same bytes; 8192 tokens 64.7 -> 73.7 t/s, generation 182 -> 177 ms per token |
| `hc_mix` for prompts: the int8 weights dequantized to BF16 in one pass, oneDNN's BF16 outputs used as they are (they were converted to float32 and back), the down projection (8192 -> 256) as `W @ normed^T` (oneDNN: 8.1 vs 10.2 ms for `normed @ W^T`) | 1152 rows 28.8 -> 22.1 ms per call, bit-identical outputs; 8192 tokens 73.7 -> 80.6 t/s |
| Not kept: the next layer's experts read ahead for prompts too (its router on this layer's input, as for decoding) | waiting per layer 7.5 -> 2.3 ms, but the products 84 -> 88 ms (the concurrent reads): 77.6 vs 76.8 t/s (with a code context no better either, [2026-12-14](#qwen4-35b-a3b-the-prompts-expert-reads-and-the-experts-gemms-on-the-gpu-2026-12-14)) |
| Not kept: `OMP_WAIT_POLICY=ACTIVE` | 185-187 vs 189-191 ms per token, within the noise |
| Not kept (earlier the same day): the Gated DeltaNet's decoding step in C++ | vLLM's `fused_sigmoid_gating_delta_rule_update_cpu` 0.19-0.21 ms per layer, the C++ version no faster with BF16 states |

**Decoding**, per layer: the experts ~2.1 ms (prep 0.12, products of the ~6.5 cached ones 0.96, waiting for the SSD
0.8, the read ones 0.21 ms; ~1.5 of 8 read, hit rate 82 %). The products take ~0.15 ms per expert against 0.06 in a
benchmark, also without the read-ahead (0.82 ms for ~5.7 cached experts with `FRAME_QWEN4_PREFETCH_K=0`, hit rate
72 %, 182-186 ms per token). Not from TLB misses: `perf` counts ~1.7M page-table walks per second on the A720s, mostly
in Python and libtorch, 7 % in the ops. The SSD reads one expert (1.8 MB) in ~1 ms at best (4 parallel parts; 8 or 16
were slower), two in ~1.6-1.8 ms, so the waiting is the SSD's.

**A GPU share of the experts** (TODO.md): Turnip has no `VK_EXT_external_memory_host`, and `O_DIRECT` cannot read into
a Vulkan mapping, but a `memfd` can be both: `O_DIRECT` reads into it, `/dev/udmabuf` (group `video`) turns it into a
dma-buf, and `VK_EXT_external_memory_dma_buf` imports that; the GPU saw each new read (128 MiB copied in ~9 ms). Not
built: with ~150 experts read per layer and chunk (~108 ms of the SSD), the experts would be bound by the reads unless
they come a layer earlier, which slowed the products as much as it saved.

**Result** (`bench_http.py --repeat 2`, the image of [Dockerfile](Dockerfile), [vllm-qwen4.container](vllm-qwen4.container)'s settings):

| Test | 2026-12-07 (section below) | 2026-12-07 (this section) |
|---|---|---|
| Generation, 256 tokens | 6.2 t/s | 6.5 t/s |
| Prompt, 2048 tokens | 77.8 t/s | 84.1 t/s |
| Chat | 5.8 t/s | 5.7 t/s |
| Code context of 6.4k tokens | prompt 67.9 t/s, generation 5.3 t/s | prompt 74.8 t/s, generation 5.0 t/s |
| Code context of 16k tokens | prompt 66.1 t/s, generation 5.0 t/s | prompt 72.6 t/s, generation 4.8 t/s |
| Edit (2235 tokens copied) | prompt 73.0 t/s, generation 5.1 t/s | prompt 77.9 t/s, generation 4.9 t/s |
| Prompt, 31268 tokens | 71.1 t/s | 71.3 t/s |
| Lowest `MemAvailable` | 1.29 GiB | 1.33 GiB |

Prompts are 6-10 % faster up to 16k tokens; at 31k the attention dominates. Generation at depth and in edits came
out 4-6 % lower in this run although nothing changed in its path except the n-gram reads (the generation test, also
decoding, was 5 % faster): the session's runs varied by ±4 % (177-191 ms per token with the same build), so within the
noise. Both changes give the same bytes and values as before (checked), so the quality is unchanged and was not
measured again.

## Qwen4-35B-A3B: prompts with BF16 matrix instructions and C++ kernels (2026-12-07)

The remaining items of the section below, in [qwen4/qwen4_ops.cpp](qwen4/qwen4_ops.cpp) (described in
[qwen4/README.md](qwen4/README.md)), and what profiling found along the way.

| Change (prompts) | Measured |
|---|---|
| `qsa_attention` with BF16 matrix instructions (BFMMLA) on bf16 queries and probabilities for more than 8 queries: the 8 query heads of a KV head are the instruction's 2 x 4 operand; the indexer selects aligned groups of 4 tokens, so each request's keys and values are first copied into the instructions' layouts | 256 queries x 2051 tokens 88 -> 24 ms (49 -> 179 GMAC/s); relative error 1.3-2.1e-3 against float64 (the float32 kernel ~1e-6), the level of the bf16 rounding of its output; per chunk ~4.6 -> ~0.8 s |
| `gdn_prefill`: the Gated DeltaNet's chunked prefill in C++ (float32 NEON, transformers' algorithm, a value head of a sequence per thread) instead of PyTorch ([gdn.py](../agx_ai/vllm/frame/qwen4/gdn.py), ~40 % of its time in copies of transposed slices) | 108 -> 40-45 ms per layer for 1152 tokens; outputs within 4e-5 (bf16), states within 1e-6 |
| `hc_mix`: the RMSNorm, the sigmoid and the mean over the streams vectorized, the normed input kept in BF16 (PyTorch rounds it there too), so that oneDNN takes it as it is | 1152 rows 37 -> 28-30 ms (alone), 46 -> 35 ms in the server; decoding unchanged |
| `qsa_select`: the indexer's top-512 groups per query in C++ (the scores stay PyTorch's matrix product) | 256 queries 2.3 ms; the same tokens as the Python version on 300 queries |
| All of these, 8192-token prompts | 44.0-44.1 -> 61.6-62.8 t/s |
| Not kept: 2304-token chunks (`max-num-batched-tokens` 2304) | 59.2-61.4 t/s: per layer and chunk, the experts take ~115 ms of products (~250 GMAC/s, KleidiAI's arithmetic) and ~18 ms of waiting for ~150 reads, so they are not bound by the SSD (with code, which reads more experts, and the cache policy: kept since [2026-12-14](#qwen4-35b-a3b-a-cache-policy-for-prompts-2304-token-chunks-and-a-gpu-share-of-the-experts-2026-12-14)) |

**Decoding.** The ops' own timers in the server per token: the experts ~1.3 ms per layer with ~1.5 of 8 read from the
SSD (a benchmark with the same 256 experts of 4 layers in memory: 0.47 ms; with four `dd iflag=direct` streams on the
other cores 0.71 ms), `hc_mix` 0.21-0.23 ms per call (0.17-0.19 ms in a benchmark with 81 sets of weights from DRAM),
the QSA layers ~1 ms each, of which 0.74 ms in ~30 small PyTorch ops before the selection (the cache writes 0.24 ms,
the indexer's norm and rotation 0.27 ms, its key pooling 0.23 ms) and the attention op 0.15-0.3 ms.

| Change (decoding) | Measured |
|---|---|
| The 16 SSD readers of the expert cache on the cores that `VLLM_CPU_OMP_THREADS_BIND` leaves free (0-2): started from vLLM's first OpenMP thread, they had inherited its core (3) | 192-194 -> 186-187 ms per token (300 tokens after a 50-token prompt, one run each) |
| `qsa_prepare`: the cache writes, the indexer's queries and its key pooling of a QSA layer in one op | -> 176-180 ms per token; the caches identical to the PyTorch version's (checked in the server for 60 calls), the queries within one bf16 step |
| Not kept: the dense int4 projections with KleidiAI's GEMV called directly (for 1-4 rows, in frame_vk.cpp) | PyTorch's `_dyn_quant_matmul_4bit` already reads them at ~37 GB/s (12288 x 2048: 0.377 vs 0.398 ms) |
| Not kept: `matmul_i8`'s rows from a shared counter; `hc_mix`'s small parts on one thread | 0.178-0.183 vs 0.171-0.197 ms per call; 0.192-0.203 ms |
| Not kept: transparent huge pages for the expert cache (`MADV_HUGEPAGE`) | the process got 18 MB of them (no free 2 MB blocks); no change |

**A bug found on the way:** the indexer's ring of raw keys (the open group of 4 tokens of each request) is a strided
view into the blocks of the main cache, and `ring.reshape(-1, 128)[slots] = keys` wrote into a copy. So the keys of a
group that spans steps, i.e. every group of generated tokens, were pooled partly from stale rows. These compressed
keys only matter for the selection beyond 2048 tokens of context (long chats); the prompts' groups complete within a
chunk. Fixed in both the C++ op and the PyTorch path.

**Result** (`bench_http.py --repeat 2`, the image of [Dockerfile](Dockerfile), [vllm-qwen4.container](vllm-qwen4.container)'s settings):

| Test | 2026-12-07 (below) | 2026-12-07 (this section) |
|---|---|---|
| Generation, 256 tokens | 5.8 t/s | 6.2 t/s |
| Prompt, 2048 tokens | 55.3 t/s | 77.8 t/s |
| Chat | 5.4 t/s | 5.8 t/s |
| Code context of 6.4k tokens | prompt 46.6 t/s, generation 5.0 t/s | prompt 67.9 t/s, generation 5.3 t/s |
| Code context of 16k tokens | prompt 45.6 t/s, generation 4.7 t/s | prompt 66.1 t/s, generation 5.0 t/s |
| Edit (2235 tokens copied) | prompt 51.5 t/s, generation 4.8 t/s | prompt 73.0 t/s, generation 5.1 t/s |
| Prompt, 31268 tokens | 46.8 t/s | 71.1 t/s |
| Lowest `MemAvailable` | 1.31 GiB | 1.29 GiB |
| Retrieval (8000 / 16000 tokens: single + two-step lookups) | 32/32 + 4/12, 32/32 + 9/12 (77/88) | 32/32 + 8/12, 32/32 + 10/12 (82/88) |

The same build with the float32 attention for prompts (`FRAME_QWEN4_QSA_MMLA=0`) also answered 82/88. Between the
two, the answer tokens' distributions differ by a mean KL divergence of 0.034 (5 of 566 top tokens changed), less
than between the two runs of the section below that differed only in rounding (0.061, 12 changed): the BF16 attention
is within the noise. Against the run of the section below, both differ by 0.10-0.12 (12-14 changed), more than
that noise, but with more correct answers (82 vs 77): besides the rounding of the new kernels, the fixed ring changes
the attention of the generated answers beyond 2048 tokens of context.

Left (see [TODO.md](TODO.md)): the GPU is idle while the CPU computes the experts of a prompt (~5.4 s of a chunk);
the decoding experts' products slow down ~2.7 times in the server, partly from the concurrent SSD reads.

## Qwen4-35B-A3B: faster experts and prompts (2026-12-07)

**Profile of a decoding step** (py-spy of the compiled server, the main thread, ~195 ms per token): the routed experts
40 % (computing the cached ones while the SSD reads the rest, then waiting for them), the compiled graph (the int4
projections, norms) 20 %, the hyper-connections' mix 9 %, the int8 lm_head 8 % (as fast as reading it), the QSA
layers 9 % (mostly small PyTorch ops of the indexer, ~1 ms per layer), the Gated DeltaNet's recurrence 7 %.

| Change (decoding) | Measured | Notes |
|---|---|---|
| The experts with KleidiAI's GEMV micro-kernel called directly, the threads taking 32-column blocks of all experts | 0.64 -> 0.48 ms per layer (8 cached experts), 3 tokens 1.86 -> 1.31 ms; identical outputs | `_dyn_quant_matmul_4bit` quantized the activations again for each of 12 column chunks per expert and split the columns equally between the X4 and the A720s |
| `hc_mix` with a vectorized quantization and the SiLU, sigmoid and the mean over the streams in its loops | 0.26 -> 0.15 ms per call (80 per token); identical outputs | |
| Server: generation / chat | 5.2-5.4 -> 5.8 t/s / 5.0-5.2 -> 5.3-5.4 t/s | |
| The experts of a layer also read ahead from its router applied to its attention's input | the wait per layer 0.70-0.87 ms with and 0.77 ms without (two runs each) | not kept: the extra reads compete with the needed ones |
| A decoding kernel of the Gated DeltaNet (the state in L1, 32 columns at a time) | 0.19-0.24 vs 0.19-0.21 ms per layer with the BF16 state (0.12 ms with float32 states, which double the states of every cached block) | not kept |
| Expert cache policies on a 3075-token chat trace (simulated): LRU 0.833, segmented LRU 0.839-0.840, LFU with decay 0.756-0.842; the 2229 most used experts 0.610 | | LRU stays: the experts in use change with the text. 4.5 / 5 / 6 GB of cache: 0.857 / 0.877 / 0.910 (~8 fewer reads per token per 0.5 GB) |

**MTP: not attempted.** A step over 3 new tokens after a cached prefix took 2.3 times as long as over 1 (477 vs 211 ms,
median of 12; 5 tokens 592 ms): each token brings its own experts, most of them from the SSD. With 2 drafts accepted
~47 % of the time in chats (Qwen4 on the T480), ~1.95 tokens per step would cost ~520 ms with the drafter's own layer
and lm_head, slower than now; even without the overhead of the prompt path that this measurement includes, the gain
would stay below ~20 % in chats.

**Prompts.** A forward pass is cut at the 1152-token blocks of the Gated DeltaNet's states (prefix caching), so the
chunks are 1152 tokens; larger ones (`max-num-batched-tokens` 2304, 3456) were not faster (38.3, 39.1 vs 40.6 t/s for
8192 tokens): the cost is per token. Timed per 1152-token chunk (~29 s before): the experts 4.8 s, the QSA attention
kernel 4.6 s and its indexer's selection 0.6 s, the hyper-connections 3.8 s, the Gated DeltaNet's chunked prefill
3.2 s, the rest in the compiled graph's projections.

| Change (prompts) | Measured |
|---|---|
| The experts with kai8.h's 8 x 4 tiles ([vulkan_gemm/kai8.h](vulkan_gemm/kai8.h)) on the rows of each expert packed once, the threads taking 32-column blocks of all experts | 512 tokens over 64 experts: 60.8 -> 37.9 ms (~340 GMAC/s); outputs within 7e-8 |
| ... and computed in batches of 16 as their reads complete (a prompt chunk finds ~150 of 256 experts per layer not in the cache) | per layer and chunk: products ~400 -> 92 ms, waiting ~95 -> 24 ms; 8192 tokens 28.2 -> 40.7 t/s |
| QSA attention: each key converted once for the 8 query heads, the softmax with ATen's vectorized exp, P V in registers | 64 queries x 2051 tokens 28.5 -> 23.9 ms |
| `hc_mix`: the sigmoid vectorized again (in place) | 1152 rows 63.6 -> 46.4 ms |
| The int4 projections on the GPU (`VLLM_FRAME_VK=1`, as for Gemma) | 8192 tokens 42.3-42.4 -> 44.0-44.1 t/s (two runs each), decoding the same (194-199 vs 198-205 ms per token) |
| Not kept: an int8 `smmla` GEMM for the hyper-connections of prompts | 150-197 GMAC/s, slower than PyTorch's BF16 linear on the dequantized weights (192-220 GMAC/s, oneDNN with BFMMLA), and twice its error |
| Not kept: the dense projections with kai_rows() on the CPU (`VLLM_FRAME_VK=1` without the GPU) | 37.5 t/s (one run) |

**Result** (`bench_http.py --repeat 2`, the image of [Dockerfile](Dockerfile), [vllm-qwen4.container](vllm-qwen4.container)'s settings):

| Test | 2026-12-06 | 2026-12-07 |
|---|---|---|
| Generation, 256 tokens | 5.2 t/s | 5.8 t/s |
| Prompt, 2048 tokens | 38.4 t/s | 55.3 t/s |
| Chat | 5.0 t/s | 5.4 t/s |
| Code context of 6.4k tokens | prompt 31.8 t/s, generation 4.5 t/s | prompt 46.6 t/s, generation 5.0 t/s |
| Code context of 16k tokens | prompt 31.5 t/s, generation 4.5 t/s | prompt 45.6 t/s, generation 4.7 t/s |
| Edit (2235 tokens copied) | prompt 34.6 t/s, generation 4.5 t/s | prompt 51.5 t/s, generation 4.8 t/s |
| Prompt, 31268 tokens | 32.9 t/s | 46.8 t/s |
| Lowest `MemAvailable` | 1.39 GiB | 1.31 GiB |
| Retrieval (8000 / 16000 tokens: single + two-step lookups) | 32/32 + 6/12, 32/32 + 9/12 (79/88) | 32/32 + 4/12, 32/32 + 9/12 (77/88) |

The retrieval answers move with any change of the rounding: the same code with the projections on the CPU answered
32/32 + 7/12 and 32/32 + 6/12 (77/88). Against the run of 2026-12-06, the answer tokens' distributions differ by a
mean KL divergence of 0.024 (GPU projections; 8 of 592 top tokens changed) and 0.051 (CPU; 10 of 564), and the two
runs of 2026-12-07 by 0.073 from each other: the noise of this MoE (other experts after a small change), not a loss of
the GPU's int8 activations.

Left (see [TODO.md](TODO.md)): the QSA attention with BF16 matrix instructions (BFMMLA; ~4.6 s per chunk, ~45 GMAC/s
now), the Gated DeltaNet's chunked prefill in C++ (3.2 s per chunk), the indexer's per-query selection in C++ (all
done [above](#qwen4-35b-a3b-prompts-with-bf16-matrix-instructions-and-c-kernels-2026-12-07)).

## Qwen4-35B-A3B (2026-12-06)

Qwen4-35B-A3B (`qwen4_exp`: 30 Gated DeltaNet and 10 sparse-attention (QSA) layers, 256 experts with 8 active,
4-stream hyper-connections, a 41 GB n-gram (PLE) table) does not fit in the 16 GB: its routed experts take 18.4 GB in
int4, the n-gram table 41 GB in BF16. Everything else (the attention and Gated DeltaNet projections, the shared
experts, the hyper-connections, the lm_head) takes ~1.9 GiB. This configuration keeps those in the memory, reads the
experts from the SSD into a cache of whole experts in memory, and memory-maps the n-gram table and the token embedding
(16 rows of 256 bytes and one of 4 KiB per token). Files: [config-qwen4-35b-a3b.yaml](config-qwen4-35b-a3b.yaml),
[vllm-qwen4.container](vllm-qwen4.container), the model code in
[../agx_ai/vllm/frame/qwen4](../agx_ai/vllm/frame/qwen4), its C++ ops in [qwen4](qwen4/README.md) and the converter
[../agx_ai/vllm/frame/convert_qwen4.py](../agx_ai/vllm/frame/convert_qwen4.py).

**vLLM on the CPU.** vLLM 0.34 has Qwen4 only for CUDA and ROCm (`vllm/models/qwen4_exp/{nvidia,amd}`, with Triton
and CuTe kernels). The CPU version reuses the device-independent parts: the metadata builders and caches of the
sparse attention (`common/qsa*.py`, which have PyTorch fallbacks), vLLM's Gated DeltaNet layers (which have CPU
kernels) and the short-convolution state of the PLE layer. New: the indexer and the sparse attention (`qsa.py`, the
attention in C++), the PLE layer (`ple.py`: the n-gram hashes of transformers, the rows read from the memory-mapped
table with `posix_fadvise(WILLNEED)` first), the MoE block (`moe.py`), the hyper-connections (`hc_mix`) and the
runner's model state with the n-gram context (`model_state.py`). vllm-cpu.patch dispatches `qwen4_exp` to it on the
CPU and fixes two problems of the CPU runner: a Triton-only helper (`compute_token_to_req_indices`) and a crash of the
Gated DeltaNet convolution with a one-token prompt (`expect x to be transposed`: a one-row slice fails its stride
check).

**Checkpoint.** [processreap/Qwen4-35B-A3B-W4A16](https://huggingface.co/processreap/Qwen4-35B-A3B-W4A16) (GPTQ,
symmetric int4 in groups of 128; 64 GB with the n-gram table) is the only int4 checkpoint in safetensors; the
`qwen4_moe` names of its config are those of transformers 5.22's and vLLM's `qwen4_exp`. `convert_qwen4.py` keeps the
int4 values and scales exactly (each scale repeated for KleidiAI's groups of 32): the projections in memory as
compressed-tensors' W4A8 (as Gemma), the routed experts packed for KleidiAI in one file per layer (1.79 MB per expert,
page aligned). It stores the lm_head and the hyper-connections' projections, which the checkpoint has in BF16, in int8
(see below), and copies the tokenizer. The n-gram table and the token embedding stay in the Hugging Face cache.

**Correctness.** The first 4 layers of the model (with the n-gram table; layer 1 has the PLE, layer 3 is the first
QSA layer) against transformers' reference with the dequantized weights, the log-probabilities of a 3000-token code
prompt (`compare_reference.py`): mean absolute difference 0.086 for the logprob of the actual next token, 73 % of the top tokens
the same, about the same at all positions (also beyond 2048 tokens, where the sparse selection starts) and with one
prompt chunk instead of three. This is the noise of KleidiAI's int8 activations (per token), which the HC and lm_head
variants below do not change. The bugs found this way: the Gated DeltaNet's conv1d weight must keep vLLM's CPU repack;
the n-gram shards are named by the checkpoint's layer prefix.

| 4 layers vs transformers | mean \|Δ logprob\| | Top-1 equal |
|---|---|---|
| BF16 hyper-connections and lm_head | 0.0857 | 73.4 % |
| int8 lm_head | 0.0856 | 73.1 % |
| int4 lm_head (KleidiAI) | 0.103 | 66.4 % |
| Without the n-gram table: BF16 hyper-connections | 0.078 | 79.5 % |
| — int8 hyper-connections | 0.080 | 78.5 % |
| — int4 hyper-connections | 0.196 | 56.2 % |

**Retrieval** (`quality_http.py --tests retrieval --depth 8000 16000`): 32/32 single lookups at both depths, 6/12 and
9/12 two-step lookups (79/88), as vLLM with the same checkpoint on the GPU of agx-z2e-kubuntu (32/32 and 5-6/12 at
8000 tokens, 9-10/12 at 32000). 13 and 15 minutes per depth.

**Speed.** Decoding a token reads ~1.4 GB of weights from the memory (or ~1.9 GB with the experts), which bounds it
at ~20 t/s with the experts in memory; the rest is overhead. Each step, 100 tokens of a completion:

| Change | ms per token | Notes |
|---|---|---|
| All in PyTorch, BF16 hyper-connections and lm_head, 40 layers without experts (dummy weights) | 330 | PyTorch's BF16 matrix-vector products run at ~5 GB/s on this CPU: 81 hyper-connections x 1.7 ms, the lm_head 36 ms |
| hc_mix, int8 HC (SDOT), int8 lm_head, NEON GEMV for the router (without experts) | 121 | |
| torch.compile (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`, the untraceable parts as custom ops) | 98 | vLLM turns compilation off for this architecture by default |
| With the experts memory-mapped (`MADV_RANDOM`, page faults) | 830 | The SSD reads 4 KiB per fault: 0.1-0.25 GB/s |
| `MADV_POPULATE_READ` of the experts of a step, in parallel | 270 | 1.9 MB of each step's ~14 MB of experts missing, but spread over most experts: the kernel evicts single pages |
| Cache of whole experts (4 GB), `O_DIRECT` reads, the cached ones computed meanwhile | 230 | 77-79 % of the experts in the cache, 1.5 ms per layer waiting |
| + the next layer's 8 likely experts read ahead | 205 | The next layer's router applied to this layer's input finds 58 % of its experts (top 12: 69 %, top 16: 75 %); hit rate 88 %, 0.65 ms per layer waiting; 12 was slower |
| + compiled | 190-200 | 4.9-5.4 t/s |

The SSD (UFS) reads 2.5-3 GB/s with 4 or more parallel reads of ≥256 KiB (`O_DIRECT`), 0.5 GB/s with 16 KiB reads.
Swap off for the container (`--memory-swap`, zram) made no difference.

**Prompts.** vLLM's CPU kernel of the Gated DeltaNet's prefill (`chunk_gated_delta_rule_cpu`) took 5.2 s per layer
for 1024 tokens on this CPU (it is made for AMX or AVX-512): a 1024-token prompt took 172 s without experts. `gdn.py`
replaces it on Arm with transformers' chunked PyTorch version (chunks of 64 tokens, the work in matrix products):
0.1-0.2 s, the prompt 23.5 s. With the experts, prompts run at ~35 t/s (2048 tokens); the GPU for the int4 projections
(`VLLM_FRAME_VK=1`) gave 36.5 vs 35.5 t/s, so it is off. The time goes to the experts (~0.4 s per layer and 1024
tokens: nearly all 256 experts, read from the SSD), the Gated DeltaNet (~0.35 s), the hyper-connections (BF16 products
of the dequantized int8 weights, 0.17 s) and the sparse attention.

**Prompt chunks** (`max-num-batched-tokens`, one run each, 2026-12-06): a chunk reads most of the experts of every
layer, so larger chunks read fewer per token.

| Chunk | 4096-token prompt | 6.4k-token code context (prompt / generation) | Lowest `MemAvailable` |
|---|---|---|---|
| 1024 | 34.0 t/s | 29.4 / 4.7 t/s | 1.66 GiB |
| **2048** | 35.3 t/s | 32.1 / 4.7 t/s | 1.55 GiB |
| 4096 | 36.4 t/s | 32.7 / 4.6 t/s | 0.83 GiB |

Correction (2026-12-07): with prefix caching, vLLM cuts prompts at multiples of the 1152-token blocks of the Gated
DeltaNet's states, so 2048 and 4096 both gave chunks of 1152 tokens; 4096 differed only in memory
([faster experts and prompts](#qwen4-35b-a3b-faster-experts-and-prompts-2026-12-07)).

**Memory.** The engine core takes ~3.8 GiB besides the 4 GB expert cache (1 GiB KV cache for 37.9k tokens, ~1.9 GiB
of weights, the Python runtime), the API server 0.7 GiB; ~2-2.5 GiB of `MemAvailable` stay free when idle (with
SteamVR running), and 1.39 GiB at the lowest during a 31268-token prompt (32.9 t/s; the container 8.8 GB). Converting the lm_head and the hyper-connections to int8 at load time had left ~2.5 GiB of freed BF16
weights in the process; the converter stores them in int8 instead (loading 3.6 -> 1.95 GiB).

**Prefix caching.** vLLM keeps the Gated DeltaNet's states at block boundaries ('align' mode, blocks of 1152
tokens for this model): a repeated 3000-token prompt reused 2304 tokens and took 22.8 instead of 97.6 s. The
benchmark's prompts share no whole block, hence its 0 % hit rate; chats that return reuse all but the last block.

**Result** (`bench_http.py`, one run each, the image of [Dockerfile](Dockerfile) with this configuration, 2048-token
chunks; the expert cache warm from the earlier tests):

| Test | vLLM (this configuration) | llama.cpp b12977, CPU, UD-IQ4_XS memory-mapped |
|---|---|---|
| Generation, 256 tokens | 5.2 t/s | 1.9 t/s |
| Prompt, 2048 tokens | 38.4 t/s | 24.1 t/s |
| Chat, 6 requests | 5.0 t/s | 1.4 t/s (first request), 1.0 t/s (second) |
| Code context of 6.4k tokens | prompt 31.8 t/s, generation 4.5 t/s | not measured |
| Code context of 16k tokens | prompt 31.5 t/s, generation 4.5 t/s | |
| Edit (2235 tokens copied) | prompt 34.6 t/s, generation 4.5 t/s | |

llama.cpp ([b12977](https://github.com/ggml-org/llama.cpp), `server-v1.1.1`, the build that supports Qwen4; the
Frame's Vulkan image of [../llama-cpp-frame](../llama-cpp-frame) is older) with
[unsloth's UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (32 GB, memory-mapped), 5 threads on the
big cores, q8_0 KV cache, 32k context: its experts come from the SSD through page faults, as here before the expert
cache (the times from its log; the chat and depth tests were stopped after the first chat request). Not tried: its
GPU (Vulkan) with the experts left on the CPU (`-ot exps=CPU`), which would need a newer Vulkan image.

Not tried: MTP (the drafter needs the speculative paths of the Gated DeltaNet's and the PLE's states on the CPU, and
each verified token reads more experts), the vision tower, a larger expert cache (no memory left). See
[TODO.md](TODO.md).

The download, the conversion and the unit are in [vllm-qwen4.container](vllm-qwen4.container). The comparison with
transformers (4 layers, a 3000-token prompt as token ids in `tokens.json`):

```sh
podman run --rm -v ~/.cache/huggingface/hub:/hub:ro -v ~/.cache/vllm-models:/models --entrypoint convert_qwen4.py \
    ghcr.io/agenttix/agx-ai/vllm-frame:latest --layers 4 \
    --src /hub/models--processreap--Qwen4-35B-A3B-W4A16/snapshots/<rev> --out /models/q4-test4
podman run --rm -v ~/.cache:/cache -v "$PWD/qwen4":/t --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    /t/reference.py /cache/huggingface/hub/models--processreap--Qwen4-35B-A3B-W4A16/snapshots/<rev> 4 \
    /t/tokens.json /t/ref4.pt /cache/vllm-models/q4-test4
# a server of /models/q4-test4 (config-qwen4-35b-a3b.yaml with its model and tokenizer paths) on port 9935, then:
podman run --rm --network host -v "$PWD/qwen4":/t --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    /t/compare_reference.py /t/tokens.json /t/ref4.pt 9935
```

## A GEMM micro-kernel for 8 rows, and long drafts at long contexts (2026-12-06)

**The kernel.** KleidiAI's GEMM micro-kernel reached ~53 % of the CPU's `smmla` peak (~123 GMAC/s per A720, ~170 on
the X4): per tile of 4 rows x 8 columns x 32 values it issues 32 `smmla` and ~50 other vector instructions, and the
A720s have two vector pipes. [kai8.h](vulkan_gemm/kai8.h) computes tiles of 8 rows x 4 columns from the same packed
formats: it unpacks each weight once for 8 rows and scales the int32 sums in `smmla`'s 2 x 2 layout, 68 instead of 82
vector instructions per 1024 multiply-adds, with bit-identical results (checked for 1-100 rows). `kai_rows()` of
[frame_vk.cpp](vulkan_gemm/frame_vk.cpp) uses it for 5 or more rows: 5-8 rows 1.9-2.1 instead of 2.2-2.5 ms per layer
of E4B. In the server (E4B, up to 7 drafted tokens, two alternating pairs):

| Extension | Generation (256 tokens) | Chat | Generation at 16k | Edits |
|---|---|---|---|---|
| 2026-12-05 (`kai_rows()` with KleidiAI's micro-kernel) | 33.8-34.3 t/s | 17.9-18.1 t/s | 14.9-15.0 t/s | 34.0-34.1 t/s |
| **with kai8.h** | 36.7 t/s | 18.3-18.4 t/s | 15.3-15.4 t/s | 36.6-36.7 t/s |

E2B (one pair): edits 54.5 vs 51.0 t/s, the rest the same.

**Long contexts.** The int8 attention runs at ~77 % of the `smmla` peak and is bound by its arithmetic beyond 2 query
tokens, so verifying 8 tokens costs twice as much as 4 (47k tokens: 8.7 vs 4.1 ms per full-attention layer, 7 of
them), and the drafter's 4th layer attends over the whole context for each drafted token (~3.5 ms at 47k). So long
drafts pay less with the context (E4B, kai8.h, two alternating pairs at 32k and 47k):

| Context | Up to 3 drafts | Up to 7 drafts | Up to 7, `FRAME_MTP_LONG_MAX_LEN=24576` |
|---|---|---|---|
| 16k | 14.2-14.3 t/s (2026-12-05) | 15.3-15.4 t/s | (the same as up to 7) |
| 32k | 14.0 t/s | 13.2 t/s | (the same as up to 3) |
| 47k | 12.3-12.4 t/s | 11.8 t/s | 12.3 t/s |

[cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py) drafts no 4th token beyond `FRAME_MTP_LONG_MAX_LEN` tokens of context
(24576 in [vllm.container](vllm.container)); it decides before the drafter's step, as a first version that discarded
that step was 3-4 % slower than 3 drafts at 47k. E2B's crossing is lower, as its GEMMs are cheaper: at 8k 23.7-23.9
(7) vs 23.5-23.8 t/s (3), at 32k 17.7 vs 19.7 t/s, so 8192 for it.

**The GPU's GEMM shader** runs at ~40 % of the Adreno 750's ~6 TOPS of int8 dot products and is bound by the latency
of its shared-memory reads, not by bandwidth or arithmetic; 8 x 8 outputs per thread were slower
([details](vulkan_gemm/README.md#headroom-of-the-kernels-2026-12-05)).

## Up to 7 drafted tokens, and OpenMP in the Vulkan extension (2026-12-05)

**The verification of 5-8 rows.** KleidiAI's GEMM micro-kernel loops over the rows in tiles of 4 outside the
columns, and PyTorch gives each thread an equal share of the columns, so each 4 rows read the weights from DRAM again.
[frame_vk.cpp](vulkan_gemm/frame_vk.cpp)'s `linear()` now calls the micro-kernel itself for 5 or more rows on the CPU
(`kai_rows()`), on blocks of 32 columns that the threads take from a shared counter: the same results, 5-8 rows in
2.2-2.4 instead of 2.9-3.1 ms per layer of E4B (1-4 rows: 1.4-1.7 ms either way). It cannot get closer to the cost of
4 rows: with the weights in the cache, 8 rows take twice as long as 4, as the micro-kernel is bound by its arithmetic
(~350 GMAC/s on the 5 big cores; [vulkan_gemm](vulkan_gemm/README.md#longer-drafts-on-the-cpu-and-openmp-2026-12-05)).

**A second threshold for long drafts.** With `FRAME_MTP_DRAFT_THRESHOLD=0.3` for all drafts, up to 7 made edits 20 %
and generation 12 % faster, but chat and generation at 16k 10-11 % slower; up to 4 or 5 were slower than 3
everywhere (4 rows cost about as much as 1, 5 as much as 8). [cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py) now
continues from the 4th drafted token (`FRAME_MTP_LONG_FROM`) only while the drafter's estimate that all its drafts
are accepted is at least `FRAME_MTP_LONG_THRESHOLD`. E4B ([config.yaml](config.yaml), the extension with
`kai_rows()`):

| Drafts (threshold, long threshold) | Generation (256 tokens) | Chat | Generation at 16k | Edits |
|---|---|---|---|---|
| at most 3 (0.3) | 29.2-29.5 t/s | 18.3-18.6 t/s | 14.2-14.3 t/s | 28.2-28.5 t/s |
| at most 4 (0.3) | 26.3 t/s | 16.3 t/s | 13.1 t/s | 25.8 t/s |
| at most 5 (0.3) | 28.7 t/s | 16.4 t/s | 13.8 t/s | 29.1 t/s |
| at most 7 (0.3) | 33.1 t/s | 16.7 t/s | 12.6 t/s | 34.3 t/s |
| at most 7 (0.3, 0.5) | 34.5 t/s | 17.9 t/s | 13.3 t/s | 34.8 t/s |
| at most 7 (0.3, 0.7) | 33.9 t/s | 18.0 t/s | 14.2 t/s | 34.3 t/s |
| **at most 7 (0.3, 0.85)** | 33.7-34.9 t/s | 17.9-18.1 t/s | 15.1-15.3 t/s | 34.1-34.5 t/s |

The last row and the first are three and four runs, two of them in alternating pairs. Up to 7 with 0.85: generation
15-20 % and edits 21 % faster, generation at 16k 6 %, chat 2 % slower (17.9-18.0 vs 18.3 t/s in both pairs). At 47k
tokens of context 11.9-12.0 t/s (not compared with 3 there). Both thresholds are in [vllm.container](vllm.container),
and `num_speculative_tokens` is 7 in both configurations. The output distribution is unchanged.

**E2B** ([config-gemma-4-e2b-qat.yaml](config-gemma-4-e2b-qat.yaml), the same extension, alternating):

| Drafts | Chat | Generation at 16k | Edits |
|---|---|---|---|
| 2 (before; with the image's extension) | 26.8-27.1 t/s | 21.7-22.1 t/s | 36.6-37.2 t/s |
| at most 3 (0.3) | 27.7-28.1 t/s | 22.7-23.0 t/s | 43.9-44.3 t/s |
| **at most 7 (0.3, 0.85)** | 28.0 t/s | 21.7 t/s | 51.5 t/s |
| 2, the lm_head on the GPU (`FRAME_VK_GEMV_MIN_MB=64`, default clocks) | 23.9 t/s | 19.7 t/s | 33.0 t/s |

Up to 7: edits 40 % faster, chat 4 %, generation at 16k the same as with 2 (up to 3 would be 5 % faster there, but
edits 14 % slower than with 7). The generation test of `bench_http.py` accepts only ~5 % of E2B's drafts (its output
is not predictable by the drafter): 15.2-15.5 t/s with 2, 14.3-14.5 with 3, 13.8 with 7, so it is left out. The
lm_head on the GPU, not tried with E2B before, was 11 % slower in chat without `gpu_power.sh`.

**OpenMP.** [vulkan_gemm/build.sh](vulkan_gemm/build.sh) compiled the extension without `-fopenmp`, so its
`at::parallel_for` (inlined from ATen's headers) ran on one thread, including the quantization of the activations of
every GEMM on the GPU. With it (and the same generation speed):

| Model, extension | Prompt, 2048 tokens | Prompt at 16k | Prompt at 47k |
|---|---|---|---|
| E4B, the image's (b66ef8d) | 408-412 t/s | 380.5-381.0 t/s | 331.3-331.7 t/s |
| E4B, with `-fopenmp` | 413-428 t/s | 392-394 t/s | 339.9-341.9 t/s |
| E2B, the image's | 1197 t/s | 1065 t/s | |
| E2B, with `-fopenmp` | 1251-1302 t/s | 1105-1118 t/s | |

Prompts 3-4 % faster with E4B, 4-7 % with E2B. A CPU share of the GEMMs in the pipelined prefill (10 % of the rows,
`FRAME_VK_PIPELINE_CPU_SHARE`), slower on 2026-12-03 with the single-threaded quantization, was still slower: 47k
tokens 328 vs 340-342 t/s, 2048 tokens 412 vs 421-428 t/s.

## Adaptive drafted tokens and the GPU clock of prompts (2026-12-05)

**Adaptive drafting.** With 3 drafted tokens, edits and greedy generation accept 91-94 % of them, chat and long
contexts ~40 %. [cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py) now computes the drafter's probability of each drafted
token (a softmax over the candidates of its top centroids, whose logits it computes anyway) and stops drafting for a
request once the product of these probabilities, an estimate of the chance that all its drafts are accepted, falls
below `FRAME_MTP_DRAFT_THRESHOLD` (after `FRAME_MTP_MIN_DRAFTS`, default 1); `num_speculative_tokens` is the maximum.

**More than 3 drafts do not pay.** With up to 6 drafts (threshold 0.4, at least 3), a step in the edit test yielded
~6.1 instead of ~3.8 tokens, but took ~220 instead of ~133 ms: generation 25.3 vs 29.9 t/s, chat 15.2 vs 18.1 t/s,
edits 27.6 vs 28.7 t/s. KleidiAI's int4 GEMMs (PyTorch's `_dyn_quant_matmul_4bit`, 5 threads, the 4 GEMMs of a layer
of E4B from DRAM) read all the weights again for each 4 rows:

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| ms per layer | 1.38 | 1.55 | 1.49 | 1.67 | 2.82 | 2.80 | 2.80 | 2.84 |

So the verification of 4 rows (3 drafts) is nearly free, and of 5-8 rows costs ~50 ms more per step over 42 layers.
An operator that reads the weights once for 8 rows is in [TODO.md](TODO.md).

**Fewer than 3 drafts when the drafter is unsure** (at most 3; [config.yaml](config.yaml), the 16k context test and
edits after 2.4k tokens; fixed 3 three times and threshold 0.3 three times, alternating):

| Drafts | Generation (256 tokens) | Chat | Generation at 16k | Edits | Draft acceptance (chat) |
|---|---|---|---|---|---|
| 3 (before) | 29.8-29.9 t/s | 18.0-18.1 t/s | 14.6-14.7 t/s | 28.3-28.7 t/s | 43.7 % |
| threshold 0.15 | 29.5 t/s | 18.0 t/s | 14.8 t/s | 28.4 t/s | 46.2 % |
| **threshold 0.3 (vllm.container)** | 29.9 t/s | 18.4-18.6 t/s | 15.1-15.2 t/s | 28.4-28.6 t/s | 52.3 % |
| threshold 0.5 | 29.8 t/s | 17.7 t/s | 14.9-15.0 t/s | 28.5 t/s | 54.8 % |

Threshold 0.3: chat and generation at 16k 2-3 % faster, the rest the same. The output distribution is unchanged
(the drafts are verified as before). It is set in [vllm.container](vllm.container) (`FRAME_MTP_DRAFT_THRESHOLD=0.3`;
the default in the code is 0, off). E2B with its 2 drafted tokens was slower with it, in both of two alternating
pairs: chat 26.8-26.9 vs 27.4-27.6 t/s, generation at 16k 20.5-20.6 vs 21.5-21.6 t/s, edits 36.8-37.3 vs 36.8-37.0
t/s; so it stays off for E2B.

**The GPU's clock during prompts.** Its devfreq residency (`/sys/class/devfreq/3d00000.gpu/trans_stat`, readable
without root) during the 47k-token prompt test: 903 MHz (the maximum) 74.8 %, 231 MHz (the minimum, idle and the
generation) 21.6 %, all clocks in between 3.6 % (the 2048-token prompt test: 75.6, 17.0 and 7.4 %). The
`simple_ondemand` governor already holds the top clock while the GPU works, so a higher minimum clock
([gpu_power.sh](gpu_power.sh)) would not make prompts faster; the CPU's remaining ~0.9 s of waiting per 3.6-s chunk
at 47k tokens is the GPU's arithmetic.

**The image of GitHub Actions** (b66ef8d, built 2026-12-04) works with [config.yaml](config.yaml): generation 30.0
t/s, chat 18.3 t/s, 2048-token prompts 406 t/s, 16k 381 t/s, edits 28.8 t/s.

## Attention of prompts, again (2026-12-04)

At long contexts the pipelined prefill is bound by the GPU, and most of the GPU's time is the attention of the 7
layers without a sliding window (at 47k tokens ~210 ms per half chunk and layer, ~3 s of a 3.8-s chunk).

**A fused attention would gain little.** The four passes of [vulkan_gemm](vulkan_gemm/README.md#attention-2026-12-01)
write the probabilities as uint8 and read them back in P @ V, which keeps the 512-dim output out of the registers. An
upper bound of what fusing them could save, from [test_frame_vk_attn.py](vulkan_gemm/test_frame_vk_attn.py) (512 query
tokens, GPU only): without the reads of the probabilities in P @ V, 196-201 instead of 208-214 ms at 47k tokens (16k:
73-74 vs 80 ms); without their writes and the normalization and output passes too (wrong results), 201 ms (74 ms).
Both passes already run at the GEMMs' ~2 TOPS, so the memory traffic costs only 4-8 %, while a fused shader would
need the output accumulator (rows x 512 floats) in the registers or the 32 KiB of shared memory: far fewer rows per
workgroup, so more reads of K and V and less efficient tiles. Not pursued.

**The CPU computes part of it.** In the pipelined prefill the CPU waited for the GPU ~2.2 of 3.8 s per chunk at
35-47k tokens; the old synchronous path gave 30 % of the attention's tokens to the CPU, the pipelined one none.
[frame_prefill.py](../agx_ai/vllm/frame/frame_prefill.py) now submits the first tokens of a half to the GPU and has
vLLM's int8 CPU kernel compute the last `FRAME_VK_PIPELINE_ATTN_CPU_SHARE` percent (25; 15 since
2026-12-10), when the scheduler
collects the GPU's ticket, i.e. after the other half has queued its next GPU job (computing it right after the submission
was as fast). [config.yaml](config.yaml), one run each (the 0 and 25 % runs twice, alternating), chunks of 1024 tokens
averaged over the last 12 of the 47k-token prompt (`FRAME_VK_PIPELINE_STATS=1`):

| CPU share | Prompt, 2048 tokens | Prompt at 16k | Prompt at 47k | Chunk at 35-47k | CPU waiting for the GPU |
|---|---|---|---|---|---|
| 0 % (before) | 412-414 t/s | 372 t/s | 311-312 t/s | 3.76-3.77 s | 2.22-2.24 s |
| 15 % | 417 t/s | 377 t/s | 322 t/s | 3.56 s | 1.62 s |
| 20 % | 408 t/s | 380 t/s | 327 t/s | 3.49 s | 1.29 s |
| **25 % (default)** | 415-418 t/s | 382-383 t/s | 332-333 t/s | 3.41 s | 0.97-1.00 s |
| 40 % | 410 t/s | 377 t/s | 310 t/s | 3.82 s | 0.99 s |

The GPU saves less than the CPU's share would suggest (0.36 instead of ~0.75 s per chunk at 25 %), and at 40 % the
chunk is slower although the CPU waits as long: the CPU kernel reads the same KV cache and competes with the GPU for
the memory bandwidth. The remaining ~1 s of waiting is at the GEMMs (the start and end of each chunk and the layers'
short CPU stages). The lowest `MemAvailable` during the 47k-token prompt was 1.17-1.46 GiB (0 %: 1.32 GiB), generation
unchanged. Retrieval quality against the regular prefill (without MTP, 8k and 30k tokens of context): mean KL
divergence 0.0036 (without the CPU share 0.0027; noise floor 0.0035), 5 flipped top tokens (5), 81/88 (82/88)
correct answers: at the noise floor, as the two kernels round differently but equally coarsely
([vulkan_gemm](vulkan_gemm/README.md#attention-2026-12-01): 1.3-1.5 vs 1.3-1.7 % relative error).

## The lm_head on the GPU (2026-12-03)

The lm_head's products in a speculative step can run on the GPU and the CPU together (`FRAME_VK_GEMV_MIN_MB=64`, a
commented-out line in [vllm.container](vllm.container)): 7.1 instead of 9.7 ms for 3 rows back to back, but after 60 ms
or more of idle (as between the steps of the server) 17 ms, as the GPU suspends 66 ms after its last job and resumes
at 231 MHz. KleidiAI alone also slows down after idle gaps (13-17 ms; the memory bus scales its clock too).
[gpu_power.sh](gpu_power.sh), as root, raises the GPU's minimum clock (default 578 MHz) and its autosuspend delay
(default 500 ms); `--restore` sets them back (also a reboot), `--show` prints them:

```sh
sudo ~/Git/agx-ai/vllm-frame/gpu_power.sh            # or: gpu_power.sh 903 1000
# uncomment Environment=FRAME_VK_GEMV_MIN_MB=64 in vllm.container, then
systemctl --user daemon-reload && systemctl --user restart vllm
sudo ~/Git/agx-ai/vllm-frame/gpu_power.sh --restore
```

It is a trade-off: ~2-3 ms of ~130 ms per step at best (~2 %), for more power while the GPU is awake.

**Measured with `gpu_power.sh` (578 MHz, 500 ms; 2026-12-04).** Alone, 3 rows after 30-120 ms of idle now take
10.2-10.5 ms on the GPU and the CPU together, against 16-17 ms with KleidiAI alone. But in the server, with 3 drafted
tokens (4 rows), it was slower, in both of two alternating pairs:

| `FRAME_VK_GEMV_MIN_MB` | Generation (256 tokens) | Chat | Generation at 16k | Edits |
|---|---|---|---|---|
| off | 31.1 / 31.5 t/s | 18.9 / 19.0 t/s | 15.8 / 16.0 t/s | 29.9 / 30.1 t/s |
| 64 | 30.1 / 30.3 t/s | 18.7 / 18.6 t/s | 16.2 / 16.2 t/s | 29.4 / 29.4 t/s |

With 4 rows the GPU path is hardly faster even alone (8.2 vs 8.4 ms back to back), and in the server KleidiAI's
lm_head follows the forward pass without an idle gap. **Kept off**; it could still help with 1-2 drafted tokens.

**Decoding on the GPU, again.** The [earlier conclusion](#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29)
was drawn at the GPU's default clock. With `gpu_power.sh`, a GEMV of the gate and up projections (20480 x 2560, 4 rows,
24 different matrices from DRAM, each call a submission and a fence wait) took 1.00 ms on the GPU alone (30 GB/s of
packed weights), 0.75 ms with 30 % of the rows on the CPU and 0.66 ms with 45 %, against 0.63-0.65 ms with KleidiAI
alone (45-47 GB/s). The CPU cluster reads these matrices faster than the GPU, so decoding stays on the CPU.

## Memory of the pipelined prompts (2026-12-03)

The pipelined prompts ([below](#pipelined-prompt-chunks-2026-12-03)) took ~0.2 GiB more memory during long prompts,
and so left too little for 3 drafted tokens. The two halves' coroutines kept every intermediate tensor of a layer
while they waited for the GPU (a Python frame keeps its locals): the float32 output of the gate and up projections
alone was 2 x 42 MB, and the Vulkan buffers of the outputs are reused through a cache of up to 8 free ones, which grew
with them. Now:

- The GEMMs of the pipelined prefill write **bf16** instead of float32 (`gemm_q4.comp` with `OUT_BF16`, see
  [vulkan_gemm](vulkan_gemm/README.md#bf16-outputs-p--v-and-the-lm_head-again-2026-12-03)), rounded as the float32
  outputs were converted afterwards, so the values are the same, in half the memory (2 x 21 MB for gate and up).
- [frame_prefill.py](../agx_ai/vllm/frame/frame_prefill.py) passes the intermediate tensors on as temporaries or
  deletes them before it yields, and `_linear` drops its input once it is quantized into Vulkan memory.
- `FRAME_VK_PIPELINE_STATS=1` also logs the peak of the Vulkan work buffers of each chunk: 230 MiB at 47k tokens of
  context (of which 96 MB the attention's scratch, `FRAME_VK_ATTN_SCRATCH_MB`).

With 3 drafted tokens, in the same session (one run each):

| | Before | After |
|---|---|---|
| Minimum `MemAvailable` during a 47k-token prompt | 957 MiB | 1052 and 1112 MiB (two runs) |
| Drop from the idle server to the minimum | 519 MiB | 221 MiB (427 MiB in the full benchmark) |
| A chunk of 1024 tokens at 47k tokens of context | 4.10-4.15 s | 3.89-3.96 s |
| Prompt of 16k / 47k tokens | 350 / 300 t/s | 371 / 312 t/s |
| Chat | 19.0 t/s | 19.1 t/s |

The prompts are 4-6 % faster too, as the CPU converts and copies less. **3 drafted tokens are now the default**: they
leave more memory than 2 did before (916 MiB), and 2 leave ~0.1 GiB more. The chat speeds of this session
(19.0-19.2 t/s with 3 tokens, for the old and the new code alike) were higher than in the morning's
(17.1 t/s), probably from the temperature of the room and the CPU; the comparisons above are within one session.

Quality: the bf16 outputs are equal to the rounded float32 outputs ([test_frame_vk.py](vulkan_gemm/test_frame_vk.py)),
but the compiled stages before may have fused the conversion away, so the retrieval test was run again: KL divergence 0.0027 to the reference (noise floor 0.0035), 5 flipped top tokens
(noise floor 6), 82/88 correct.

**The temperature on the top-k logits.** In a speculative step, the sampler copied all 262144 logits of each row to
float32 and divided them by the temperature before the top-k. When a request uses nothing else (no min-p, penalties,
logit bias, bad words or thinking budget), [cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py) now divides only the top-k
logits (the order is the same for a positive temperature): the same tokens and probabilities, 1.6-1.7 instead of
2.4 ms for 4 rows alone, but no measurable difference in the server (chat 19.0-19.1 t/s either way, 16k 16.0-16.1 t/s;
`FRAME_MTP_PLAIN_SAMPLING=0` turns it off).

**P @ V on the GPU**: none of the tile sizes, nor accumulating dot products, nor a larger scratch made it faster by
more than the noise, except the scratch at the cost of memory (192 MB: the attention 5 % faster at 47k tokens); see
[vulkan_gemm](vulkan_gemm/README.md#bf16-outputs-p--v-and-the-lm_head-again-2026-12-03).

## 3 drafted tokens and the rest of a speculative step (2026-12-03)

**3 drafted tokens** (MTP), each pair measured with the same image:

| Test | 2 drafted tokens | 3 drafted tokens |
|---|---|---|
| Yesterday's image: chat / edits | 15.6 / 20.8 t/s | 17.1 / 25.9 t/s |
| Yesterday's image: generation at 6.4k / 16k / 47k tokens of context | 13.4 / 12.8 / 11.2 t/s | 14.4 / 13.2 / 11.4 t/s |
| Final image: chat / edits | 16.0 / 21.2 t/s | 17.1 / 26.7 t/s |
| Final image: generation at 6.4k / 16k / 47k tokens of context | 13.7 / 13.2 / 10.9 t/s | 14.9 / 12.8 / 11.1 t/s |
| Generation (256 tokens, greedy) | 22.7 t/s | 28.7 t/s |
| Minimum `MemAvailable` during a 47k-token prompt (final image) | 0.92 GiB | 0.80 GiB |

3 are faster in chat (7-10 %) and edits (25 %), as fast at depth (draft acceptance 36-41 % instead of 46-49 %), and
cost 0.11 GiB. Kept at 2 at first, as the pipelined prompts already took 0.2 GiB of the headroom; **3 since the
[memory of the pipelined prompts](#memory-of-the-pipelined-prompts-2026-12-03) was reduced** (the line for 2 is in
[config.yaml](config.yaml)).

**The rest of a speculative step** (2 drafted tokens, timed in the model runner during chat; the target's forward
pass with 3 tokens varies with the temperature of the CPU between 96 and 106 ms):

| Part of a step | Before | After |
|---|---|---|
| Logits (the int4 lm_head over 3 rows, KleidiAI; softcap) | 12.3 ms | 12.2 ms |
| Sampling parameters (temperature, top-k and top-p) | 3.7 ms | 3.7 ms |
| Rejection sampling and the final token | 3.0 ms | 0.8-1.0 ms |
| 2 draft steps: the drafter / its top tokens | 5.5 / 2.7 ms | 5.5-6.0 / 2.0-2.1 ms |
| Preparing the step | 2.8 ms | 2.8-2.9 ms |

- **Rejection sampling on the top-k.** With a top-k in every request (Gemma 4's default is 64), the probabilities of
  the drafted tokens, the residual distribution after a rejection and the Gumbel sampling of the final token work on
  the top-k logits of each row instead of all 262144 (a softmax, a logsumexp and the noise of 262144 values per row).
  The statistical test of [cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py)'s rejection sampling (40000 samples per
  case, with and without top-k and top-p) matched the target distributions as before (total variation distance
  0.004-0.023).
- **The drafter's top token** as a BF16 matrix-vector product over the 4096 candidate tokens: 0.2 instead of 0.5 ms.
- **The lm_head on the GPU** together with the CPU (each reading part of it): faster alone (3 rows 7.2 vs 9.5 ms), but
  in the server the logits took 21-25 ms instead of 12 ms, as the GPU idles at its lowest clock between the steps.
  Off (`FRAME_VK_GEMV_MIN_MB`), see [vulkan_gemm](vulkan_gemm/README.md).
- Not worth it: a top-k over 8 slices per row (0.4 instead of 0.7 ms alone).

Together ~3 ms of ~130 ms per step (2 %): chat 15.8-16.0 t/s.

## Pipelined prompt chunks (2026-12-03)

**Where a chunk's time went** (`FRAME_VK_STATS`, a chunk of 1024 tokens with fast prefill, 3.14 s): the GEMMs on the
GPU, with 20 % of their rows on the CPU at the same time, 1.8 s; quantizing their activations 0.27 s and the rest of
the CPU's work (norms, activations, RoPE, the KV cache writes, the sliding-window attention) 1.06 s, while the GPU
idled. [frame_prefill.py](../agx_ai/vllm/frame/frame_prefill.py) (installed as
`vllm/model_executor/models/frame_prefill.py`, called by vllm-cpu.patch from Gemma 4's fast prefill) therefore runs
the KV-owning layers of a chunk of one request (at least 256 tokens, `FRAME_VK_PIPELINE_TOKENS`) as two halves:
each half is a coroutine that yields when it has submitted a GEMM or an attention to the GPU
([vulkan_gemm](vulkan_gemm/README.md#pipelined-prompt-chunks-asymmetric-activations-and-faster-attention-2026-12-03):
several command buffers in flight), and the scheduler resumes the other half meanwhile. The GPU computes one half
while the CPU prepares the other; the first half stays one step ahead, so its keys and values are in the KV cache
before the second half attends to them.

| Version (2048-token prompts, the second one after a start) | Chunk of 1024 tokens | CPU waiting for the GPU | Prompt |
|---|---|---|---|
| Not pipelined | 3.14 s | | 325 t/s |
| Pipelined, the CPU's work in eager PyTorch | 2.88 s | 0.71 s | 338-341 t/s |
| Pipelined, the CPU's work compiled (kept) | 2.54-2.63 s | 0.91-0.99 s | 380-387 t/s |
| ... and 10 % of each GEMM's rows on the CPU | 2.57-2.65 s | 1.11 s | 379 t/s |
| ... and 20 % | 3.06-3.17 s | 1.57 s | 319 t/s |

- In eager mode, the CPU's work took 2.2 s instead of 1.3 s: the GELU in BF16 alone 0.53 s, the conversions between
  float32 and BF16 around each GEMM 0.45 s, and the norms in separate passes. Now `torch.compile` compiles it in
  stages between the GEMMs, each taking the float32 output of a GEMM and returning the next one's float32 input, as
  vLLM's compiled forward pass does; vLLM's warm-up compiles them for the layers' shapes. Its tensors must match those
  of a prompt for `torch.compile`'s guards (dtype, inference tensors): otherwise the first long prompt after a start
  recompiled them (its first chunk 4.1 instead of 2.6 s; 2048 tokens 287-294 instead of 370 t/s).
- With the CPU computing a share of each GEMM when it would otherwise wait for the GPU, the GPU read memory more
  slowly by as much: 10 % changed nothing, 20 % was slower. So all rows go to the GPU, and the pipelined prefill is
  bound by the GPU.
- All rows on the GPU made the KL divergence of the prompts twice yesterday's noise floor: the GPU quantized the
  activations symmetrically (absmax / 127), KleidiAI asymmetrically, with a zero point per row. The GPU now does the
  same (the same speed, and the same error as KleidiAI against an exact product).
- The attention of the layers without a sliding window runs on the GPU for each half, without the CPU share of the
  regular path. Its Q @ K^T is 24 % faster since today (transposed reductions of the softmax: 235 instead of 310 ms
  at 47k tokens of context; the whole attention on the GPU 436 instead of 508 ms), see
  [vulkan_gemm](vulkan_gemm/README.md#pipelined-prompt-chunks-asymmetric-activations-and-faster-attention-2026-12-03).
  Without the pipelining, the attention still has its CPU share, and the faster Q @ K^T made long prompts only ~1 %
  faster (47k: 254.9 vs 252.2 t/s).

**In the server** (the final image; 2 drafted tokens; `FRAME_VK_PIPELINE_TOKENS=0` turns the pipelining off):

| Prompt | Not pipelined | Pipelined (kept) |
|---|---|---|
| 2048 tokens | 322.7 t/s | 380.4-385.7 t/s (370.3 t/s as the first long prompt after a start) |
| 6.4k tokens of context | 312.2 t/s | 361.2 t/s |
| 16k | 293.5 t/s | 343.0 t/s |
| 40k | 260.4 t/s | 300.3 t/s |
| 47k | 254.9 t/s | 290.3-291.5 t/s |

E2B (2048-token chunks): 2048 tokens 1029 vs 935-1001 t/s, 16k 920 vs 884 t/s, only 3-4 % faster.

Generation is unchanged (it does not go through this code). Prompts are 15-19 % faster: 2.0x llama.cpp on the GPU at
16k tokens (343 vs 133 t/s) and 1.7x for 2048 tokens (380 vs 216-228 t/s).

**Quality** (retrieval at 8k and 30k tokens without MTP, against yesterday's reference with fast prefill; greedy, so
any change of rounding moves the answers):

| Version | Retrieval | Mean KLD | Top-token flips |
|---|---|---|---|
| Yesterday's image again | 86/88 | 0 (deterministic) | 0 |
| Yesterday's image, 2048-token chunks (the noise floor) | 81/88 | 0.0035 | 6 |
| Transposed Q @ K^T reductions, not pipelined | 82/88 | 0.0033 | 5 |
| ... and asymmetric activations, not pipelined | 81/88 | 0.0032 | 6 |
| Pipelined, symmetric activations | 81/88 | 0.0045 | 6 |
| Pipelined, asymmetric activations (kept) | 80/88 | 0.0036 | 6 |

All within the noise floor of today (0.0035, 6 flips); yesterday's noise floor was lower (0.0021 with 1-2 flips),
and the retrieval scores of 80-86/88 vary as much between such runs.

**2048-token prefill chunks** (with fast prefill, before the pipelining; 2 drafted tokens): prompts 4-10 % slower
than with 1024 (2048 tokens: 288.6 vs 321.0 t/s, 6.4k 273.4 vs 308.5 t/s, 16k 266.2 vs 293.2 t/s, 47k 239.5 vs
252.2 t/s), generation the same, and 51061 instead of 55610 tokens of KV cache. A commented-out line in
[config.yaml](config.yaml).

## Gemma 4 E2B QAT (2026-12-02)

[config-gemma-4-e2b-qat.yaml](config-gemma-4-e2b-qat.yaml) serves E2B with the same image, environment, GPU prompts,
MTP, fast prefill and vision and audio towers as E4B. The checkpoint is Google's int4 QAT one in compressed-tensors
format (`google/gemma-4-E2B-it-qat-w4a16-ct`, group size 32; `repack/gemma4_qat.py` knows only E4B and 26B-A4B),
with the BF16 embedding and per-layer embedding quantized to int8 and the lm_head to int4 by
[`quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py), then converted to W4A8 by
[`convert_w4a8.py`](../agx_ai/vllm/frame/convert_w4a8.py), which now also takes such checkpoints (the embeddings and
the lm_head in `model.safetensors`; Google also quantized the per-layer model projection, which E4B's repack keeps in
FP16):

```sh
hf download google/gemma-4-E2B-it-qat-w4a16-ct
hf download google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant --local-dir ~/.cache/vllm-models/gemma-4-E2B-it-qat-q4_0-assistant
podman run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/models \
    -v ~/Git/agx-ai:/work:ro -w /work -e HF_HUB_OFFLINE=1 --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    -m agx_ai.vllm.quantize.gemma4_ct_embedding --repo google/gemma-4-E2B-it-qat-w4a16-ct \
    --embed-bits 8 --lm-head-bits 4 --ple-bits 8 --out /models/gemma-4-E2B-it-qat-w4a16-ct-embed8-head4-ple8
podman run --rm -v ~/.cache/vllm-models:/models --entrypoint convert_w4a8.py ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    --src /models/gemma-4-E2B-it-qat-w4a16-ct-embed8-head4-ple8 --out /models/gemma-4-E2B-it-qat-ct-w4a8-embed8-ple8
```

(~10 min; the quantization holds the whole checkpoint in RAM, so stop the server first.) To serve it, mount
`config-gemma-4-e2b-qat.yaml` instead of `config.yaml` in [vllm.container](vllm.container).

**Final configuration** (`bench_http.py`, one run; the same tests as for E4B, with a prompt of 129k tokens instead of
47k):

| Test | E2B | E4B (fast prefill, below) |
|---|---|---|
| Prompt, 2048 tokens | 997.9 t/s | 321.0 t/s |
| Chat | 23.9 t/s | 15.6 t/s |
| Edits | 33.1 t/s | 20.8 t/s |
| 6.4k context (prompt / generation) | 944.4 / 21.5 t/s | 308.5 / 13.4 t/s |
| 16k context | 872.7 / 19.4 t/s | 293.2 / 12.8 t/s |
| 40k context | 711.0 / 15.3 t/s | 258.6 / 11.2 t/s |
| 129k context (E4B: 47k) | 399.7 / 10.0 t/s | 252.2 / 11.2 t/s |
| Context | 131072 (0.43 GiB of int8 KV, 137696 tokens) | 49152 (0.5 GiB, 55610 tokens) |
| `MemAvailable` drop at startup / left during the benchmark | 8.6 GiB / 1.31 GiB | 8.4-8.7 GiB / 1.11 GiB |
| Retrieval (8k and 30k tokens, without MTP) | 74-75/88 | 85-86/88 |

The `generation` test (a raw prompt with `ignore_eos`) gives 14.8 t/s with 5.7 % draft acceptance: E2B emits only
end tokens there, which the drafter does not predict; judge by chat, depth and edits. The weights take as much
memory as E4B's (5.18 vs 5.27 GiB loaded, with the towers): the int8 per-layer embedding is 2.2 GiB. Images, audio
and video (temperature 0): the two-rectangle image in 5.2 s (correct), the speech clip in 0.6 s ("front center"), and
the 16-frame video of the moving square in 13.0 s, which E2B, unlike E4B, described correctly as moving from left to
right.

**Measured choices** (A/B in the same thermal state, one run each):

| Variant | Prompt 2048 | Chat | 6.4k gen | 16k gen | Edits | Notes |
|---|---|---|---|---|---|---|
| 2 drafted tokens, 1024-token chunks | 937.8 | 25.7 | 21.5 | 19.0 | 33.3 | |
| 3 drafted tokens | 934.1 | 25.4 | 21.8 | 17.5 | **39.7** | draft acceptance at 16k 33 vs 43 % |
| 2048-token chunks (chosen) | **997.6** | 25.3 | 20.6 | 18.4 | 33.4 | prompts +6-7 % at all lengths; 160k instead of 165k KV tokens in 0.5 GiB |
| BF16 lm_head (1024-token chunks, an earlier run) | 727.5 | 19.5 | 18.4 | 16.1 | 27.5 | 0.56 GiB more |

Quality ([`quality_http.py`](../agx_ai/benchmark/quality_http.py) retrieval at 8k and 30k tokens, without MTP, 20
log-probabilities per answer token; results in `../benchmark/results/agx-frame-quality.jsonl`):

| Run | Correct | Same answers as the reference | Mean KL divergence | Top token differs |
|---|---|---|---|---|
| int8 per-layer embeddings, int4 lm_head, 1024-token chunks (reference) | 74/88 | - | - | - |
| `max-num-batched-tokens: 512` (noise floor) | 73/88 | 80/88 | 0.0082 | 8 of 560 |
| BF16 lm_head | 74/88 | 88/88 | 0.00026 | 0 of 599 |
| int4 per-layer embeddings (2048-token chunks) | 74/88 | 82/88 | 0.0129 | 6 of 572 |
| int8 per-layer embeddings, 2048-token chunks, against the int4 ones | 75/88 | 82/88 | 0.0158 | 6 of 574 |

- **The int4 lm_head is lossless in practice** (the same answers, a KL divergence 30 times below the noise floor) and
  makes chat 17 % faster than a BF16 one; an int8 lm_head has no kernel on Arm. E4B has had an int4 lm_head since
  2026-11-27.
- **3 drafted tokens** made edits 19 % faster, but generation at 16k tokens of context 8 % slower; 2 stay, as for
  E4B.
- **int4 per-layer embeddings** (`--ple-bits 4`, `gemma-4-E2B-it-qat-ct-w4a8-embed8-ple4`) leave 1.1-1.4 GiB more
  memory (3.1 instead of 1.5 GiB of `MemAvailable` with the server idle) with the same accuracy, but their KL
  divergence is about twice the noise floor, so int8 is the default; int4 is the choice next to a VR game.
- E2B answers fewer two-step retrieval questions than E4B (10 vs 21-22 of 24), and the KL divergences of E2B are
  higher than E4B's for the same kinds of change (noise floor 0.0082 vs 0.0021).

## Fast prefill of the KV-shared layers (2026-12-02)

The last 18 of E4B's 42 layers read the KV cache of earlier layers and write none, so a prefill needs them only for
the tokens that are sampled. vLLM's `kv-sharing-fast-prefill` runs them only for those tokens (llama.cpp does the
same, `prune_shared`), ~43 % of the linear work of a prompt. vLLM's standalone CPU runner supports it, but vLLM
refuses it with MTP; [vllm-cpu.patch](vllm-cpu.patch) allows it for Gemma 4's drafter, which reads only the hidden
states of the sampled positions (as [../vllm/v0.34.patch](../vllm/v0.34.patch) does on the GPU, see
[../vllm-t480](../vllm-t480/README.md)). The prompt GEMMs of the skipped layers ran on the GPU, so the gain comes
from both.

| `bench_http.py` (one run each) | Without (vision and audio towers, below) | With fast prefill |
|---|---|---|
| Prompt, 2048 tokens | 191.5 t/s | **321.0 t/s** |
| 6.4k context (prompt / generation) | 173.7 / 13.1 t/s | **308.5** / 13.4 t/s |
| 16k context | 161.4 / 12.2 t/s | **293.2** / 12.8 t/s |
| 40k context | 140.7 / 11.2 t/s | **258.6** / 11.2 t/s |
| 47k context | 136.7 / 9.9 t/s | **252.2** / 11.2 t/s |
| Generation (256 tokens) | 22.9 t/s | 22.9 t/s |
| Chat | 14.8 t/s | 15.6 t/s |
| Edits | 20.1 t/s | 20.8 t/s |

Quality, [`quality_http.py`](../agx_ai/benchmark/quality_http.py) retrieval without MTP (8k and 30k tokens): with
fast prefill 86/88 correct, without it 85/88 (the current image); 87/88 identical answers, mean KL divergence 0.00053,
1 flipped top token of 661 positions (noise floor 0.0021). The draft acceptance is unchanged, and the minimum
`MemAvailable` while loading was the same (1.1-1.3 GiB); two earlier starts were stopped by the watchdog while loading
(0.4 and 0.6 GiB left, once during a download), so the loading peak is close to the limit either way.

## Vision, audio and video (2026-12-02)

With the 1.3 GiB of [the memory fixes](#memory-of-the-python-processes-2026-12-02), the vision and audio towers of
Gemma 4 (0.47B parameters, 0.9 GiB in BF16; the checkpoint keeps them unquantized in FP16) fit, and they are on
(`language-model-only` removed from [config.yaml](config.yaml)). Video has no tower of its own in Gemma 4: vLLM
samples up to 32 frames, and each frame goes through the vision tower at 70 tokens (instead of 280 for an image),
with a timestamp in the prompt.

**Two bugs had to be fixed** ([vllm-cpu.patch](vllm-cpu.patch)):

- **The vision tower took 6 minutes for one image.** The towers are transformers modules, whose attention defaults to
  PyTorch's `scaled_dot_product_attention`, and its BF16 version is extremely slow on this CPU. For one image (2520
  patches, 12 heads of 64, 5 threads):

  | Operation | FP32 | BF16 | FP16 |
  |---|---|---|---|
  | `linear` 2520 x 768 x 3072 | 54.0 ms | 16.6 ms | 54.3 ms |
  | `scaled_dot_product_attention` | 121.5 ms | 21782 ms | 1370 ms |

  The patch registers an attention function that runs SDPA in FP32 (the linear layers stay BF16) and gives it to the
  vision tower on the CPU: the vision tower then takes 3.9 s for an image instead of ~6 min (eager attention: 5.1 s),
  and the server starts in 3.4 instead of 14 min (vLLM profiles the encoder with a 32-frame video at startup).
- **Any audio request crashed the engine core:** the audio tower's light convolution passes a transposed tensor to a
  linear layer, and vLLM's oneDNN matrix multiplication requires a contiguous last dimension
  (`RuntimeError: Expected a.stride(-1) == 1`). The patch makes such inputs contiguous. The audio tower takes 1.2 s
  for 30 s of audio (the maximum).

The image needs torchvision (the image and video processors of Gemma 4), torchaudio (vLLM's default audio resampler),
PyAV and OpenCV (video decoding) again; the [Dockerfile](Dockerfile) now uninstalls only torchcodec.

**Tests** (temperature 0):

| Input | Time | Prompt tokens | Answer |
|---|---|---|---|
| Image (640x480, two coloured rectangles) | 6.9-7.2 s | 287 | Correct shapes, colours and positions |
| Image 1280x960 (`bench_http.py --tests image`) | 6.4 s prompt, 8.3 s in all | 284 | (llama.cpp on the GPU: 15 s) |
| Audio (1.4 s of speech, "Front center") | 1.3 s | 52 | "Front, center." |
| Video, 4 s at 4 fps: red background, then blue | 18.7 s | 1183 | Red at 00:00, blue at 00:03 (correct) |
| Video, 4 s: a static image | 21.6 s | 1168 | Correct shapes and colours |
| Video, 4 s: a red square (120 px of 640) moving from left to right | 18.1-19.0 s | 1172 | "does not move" (wrong) |

vLLM decodes all 16 frames correctly (the square at x = 20 ... 470), and as two separate images (280 tokens each),
the first and last frames are described correctly (left, then right). At 70 tokens per frame, E4B does not resolve
the small square's position. A repeated video in the same conversation takes 3.5 s (the prefix cache skips the
tower).

**Memory and speed** (`bench_http.py`, one run each; the CPU was at 86-93 °C during the long prompts):

| | Without the towers (final run below) | With the towers |
|---|---|---|
| `MemAvailable` drop at startup | 7.7 GiB | 8.4-8.7 GiB |
| Minimum `MemAvailable` while loading | | 0.86-1.26 GiB |
| Minimum `MemAvailable` during the benchmark (47k-token prompt) | 2.29 GiB | 1.11 GiB |
| Processes (anonymous memory and swap) | 4.8 GiB | 6.4 GiB (API server 1.0, engine core 5.4) |
| Generation (256 tokens) | 23.0 t/s | 22.9 t/s |
| Prompt, 2048 tokens | 193.2 t/s | 191.5 t/s |
| Chat | 15.3 t/s | 14.8 t/s |
| 6.4k context (prompt / generation) | 181.1 / 13.2 t/s | 173.7 / 13.1 t/s |
| 16k context | 170.8 / 11.9 t/s | 161.4 / 12.2 t/s |
| 40k context | 149.9 / 10.9 t/s | 140.7 / 11.2 t/s |
| 47k context | 146.8 / 10.6 t/s | 136.7 / 9.9 t/s |
| Edits | 20.6 t/s | 20.1 t/s |

The text speed is unchanged within the noise, except for long prompts, 5-7 % slower; that run was hotter and swapped
more (the engine core had 1.9 GiB in swap afterwards), and it was not repeated. Chat, tool calls, a JSON schema and
concurrent requests still work, with no errors in the log. The towers cost ~0.9 GiB of `MemAvailable` and the
processor and media packages another ~0.2 GiB: with ~1.1 GiB left during a 47k-token prompt (SteamVR running, no
game), this is the limit of what fits; llama.cpp ([../llama-cpp-frame](../llama-cpp-frame)) serves a 64k context with
its vision and audio encoder in 6.4 GiB.

## Memory of the Python processes (2026-12-02)

Why did vLLM need ~3 GiB more than llama.cpp (8.6-8.8 vs 6.4 GiB)? With MTP, the server ran three processes: the API server (HTTP,
chat template, tokenization, detokenization), the engine core (scheduler) and the worker (the model). After a
benchmark, their anonymous memory and swap (`/proc/PID/smaps_rollup`; `MemAvailable` alone misleads, as the system
swaps part of the server out):

| Process | Before | After |
|---|---|---|
| API server | 1286 MiB | 711-768 MiB |
| Engine core | 739 MiB | - (the worker is in the same process) |
| Worker | 4097 MiB | 4085-4203 MiB (engine core and worker) |
| Total | 6122-6147 MiB | 4807-4848 MiB |

Besides these, Turnip's GEM buffers (shmem) hold the int4 linear weights and the KV cache in Vulkan memory (~2.9 GB),
shared by the GPU and the CPU, the same as before.

**What the API server held.** A `tracemalloc` snapshot of the real API server (with a stub engine core, so that
the snapshot fits in the memory) and a search of its large objects found four copies of Gemma 4's tokenizer (262144
tokens, 514906 merges):

- `ModelConfig` loads the tokenizer (`cached_tokenizer_from_config`) for a multimodal check; the renderer copies it,
  makes its thread pool of `renderer_num_workers + 1` deep copies, and loads the whole HF processor (`AutoProcessor`:
  another tokenizer, the image and audio processors) only to read the chat template, and caches the processor.
- Each of transformers' `GemmaTokenizer`s keeps the vocab and merges parsed from `tokenizer.json` in Python
  (`_vocab`, `_merges`: ~155 MiB) after building the Rust tokenizer from them, which never uses them again.
- Every copy of vLLM's `CachedTokenizer` recomputed `get_vocab()` (`__reduce__` calls `get_cached_tokenizer` again):
  five dicts of 262144 tokens, ~35 MiB each.
- The Rust tokenizer itself is ~54 MiB per copy. Loading one tokenizer in a bare process takes ~375 MiB.

vllm-cpu.patch frees `_vocab` and `_merges` after loading (`tokenizers/hf.py`), shares the cached vocab between the
copies, keeps only the chat template of the processor (not the processor), and starts the renderer's pool with one
copy per render worker (it makes another one when the event loop needs one at the same time). The engine core loaded
a tokenizer too, only for structured outputs: it is now loaded with the first such request. In a stub API server
(the same configuration, idle): 1317 MiB -> 928 (`_vocab`/`_merges`, no cached processor) -> 782 (shared vocab) ->
728 MiB (one pool copy).

**Two processes instead of three.** vLLM's CPU platform forces a separate worker process, because the OpenMP
binding (`VLLM_CPU_OMP_THREADS_BIND`) is set in the environment of the worker process when it is started.
vllm-cpu.patch lets `distributed-executor-backend: uni` stand with `VLLM_CPU_WORKER_IN_ENGINE_CORE=1` and gives the
engine core process that environment instead, so the worker runs in the engine core (its OpenMP threads on CPUs 3-7
as before). -0.5 GiB (the engine core's own copy of the runtime), and the engine core no longer polls the worker. The
API server stays separate: in one process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), generation was 25 % slower
(2026-11-27).

**Fewer packages.** The vision, audio and video packages (torchvision, torchaudio, torchcodec, PyAV, OpenCV) are not
used without the towers, but vLLM and transformers import them when installed: the Dockerfile uninstalls them,
~30 MiB less in each process (API server 736 vs 768 MiB, engine core 4177 vs 4203 MiB after the same requests). The
chat template then comes from the tokenizer instead of the processor; both read `chat_template.jinja`, and three
test prompts gave the same tokens.

**The same speed** (in the same conditions, one after the other; `bench_http.py` with depth 6400 and 47000):

| Test | Three processes (before) | Two processes, tokenizer fixes |
|---|---|---|
| Generation (256 tokens) | 22.8 t/s | 22.7 t/s |
| Chat | 15.1 t/s | 15.1 t/s |
| 6.4k tokens of context | prompt 174.8 t/s, generation 13.4 t/s | prompt 178.4 t/s, generation 13.2 t/s |
| 47k tokens of context | prompt 140.4 t/s, generation 10.4 t/s | prompt 141.0 t/s, generation 10.3 t/s |
| Edit | 20.7 t/s | 20.3 t/s |
| Minimum `MemAvailable` (whole run) | 1521 MiB | 2165 MiB |
| Peak memory of the container | 5369 MiB | 4889 MiB |

**Final benchmark** of the image built from this repository with [config.yaml](config.yaml) and the environment
of [vllm.container](vllm.container): the server took 7.5 GiB of `MemAvailable` (8.6-8.8 GiB on 2026-12-01), and the
minimum during the whole run, with the 40k- and 47k-token prompts, was 2.29 GiB (1.14-1.36 GiB on 2026-12-01).
Generation 23.0 t/s, prompts 193.2 t/s (2048 tokens), chat 15.3 t/s, edits 20.6 t/s; 6.4k tokens of context:
prompt 181.1 t/s, generation 13.2 t/s; 16k: 170.8 / 11.9 t/s; 40k: 149.9 / 10.9 t/s; 47k: 146.8 / 10.6 t/s. Chat,
tool calls, a JSON schema and three concurrent requests worked, with no errors in the log.

**A bug found on the way:** with MTP, a request with structured outputs (a JSON schema, `tool_choice: required`)
crashed the engine core (`assert grammar_bitmask.shape[0] == len(mapping)`): the scheduler sends a bitmask row for
each drafted token too, and the standalone runner expected one per request. Fixed in vllm-cpu.patch (the runner and
its warm-up). `tool_choice: required` still allows an answer without a tool call with Gemma 4's parser, with or
without MTP.

**Not done:**

- **Python 3.14 or free-threaded 3.14t** (the image has 3.12.16): PyTorch 2.14 has aarch64 CPU wheels for both,
  and all the other packages have 3.14 wheels; for 3.14t, seven have none (safetensors, outlines-core, OpenCV, grpcio,
  orjson, google-crc32c, oss-harmony), and vLLM's `_C` and this image's extensions are `abi3` builds, which a
  free-threaded Python cannot load. Neither uses less memory. In bare processes (`import torch`, transformers and
  Gemma 4's tokenizer):

  | Python | `import torch` | + transformers | + the tokenizer |
  |---|---|---|---|
  | 3.12.3 | 144-156 MiB | 169-186 MiB | 545-562 MiB |
  | 3.14.10 | 154-169 MiB | 182-203 MiB | 566-589 MiB |
  | 3.14.10 free-threaded | 177-199 MiB | 211-236 MiB | 888-908 MiB |

  Without the GIL, the API server could share a process with the engine core without slowing down the generation,
  which would save another ~0.3-0.4 GiB (the API server's copy of the runtime). But free-threaded Python takes more
  memory per process than that saves, and it would need vLLM and its dependencies rebuilt.
- **Importing less:** of the API server's ~7000 modules, PyTorch takes 143 MiB, `torch._dynamo` and
  `torch._inductor` (with sympy and networkx, imported by `vllm.config.compilation`) 67 MiB, `vllm.config` 71 MiB and
  the API server's modules 129 MiB. The engine core needs the compiler for the worker, and making vLLM's imports lazy
  in the API server would be a large patch for ~67 MiB. boto3 (8 MiB, through `runai_model_streamer`) and
  OpenTelemetry with gRPC (7 MiB) are small.

## Prompt processing and smaller questions, again (2026-12-01)

- **Double-buffered shared memory** in the GEMM and attention shaders (two stages, one barrier per stage instead of
  two): the down projection 10 % faster (31.5-33.8 vs 36.7-37.2 ms for 1024 tokens), the attention at 47k tokens 2-3 %
  (334 vs 343 ms), the server's prompts 2-4 % (2048 tokens 191-195 vs 188 t/s, 16k 173-176 vs 171-172 t/s). Kept.
- **The int8 x int8 dot products** (signed queries, no offset and key sums) in Q @ K^T: 2-25 % slower than the
  mixed-signedness ones with this Turnip (Mesa main of 2026-11-25, 27.0.0-devel), so the signed dot product is still not
  accelerated (or not faster) on the A750. Not kept.
- **The small layers on the CPU** (weights below 2^20 values: E4B's per-layer input gate and projection, 256 x 2560
  and 2560 x 256) instead of the GPU: slower in the server (191-192 vs 195 t/s at 2048 tokens), although KleidiAI was
  as fast in the isolated test. Not kept.
- **Prefill chunks** (`max-num-batched-tokens`) with the GEMMs and attention on the GPU: 512 tokens 176.6 / 160.5 t/s
  (2048-token prompt / 16k tokens of context), 1024 191-195 / 173-176 t/s, 2048 168.8 / 156.4 t/s and 0.5 GiB more
  memory. 1024 stays.
- **More CPU work during the GPU's:** the CPU already computes 20 % of the rows of each GEMM and 30 % of the attention
  tokens at the same time. The rest (norms, activations, the sliding-window attention, ~35 % of a chunk) depends on
  the GEMM before it; overlapping it would need the chunk split into two halves pipelined through every layer, a
  rewrite of the model's forward pass. Not done.
- **Huge pages** (`VLLM_CPU_HUGE_PAGES=1`, why `MADV_COLLAPSE` failed for 3.1 of 5 GiB): a test in the image
  (1.3 GiB of tensors) collapsed 1054-1212 MiB, and the rest failed with `ENOMEM` (and 2 MiB with `EAGAIN`): the kernel
  found no free 2 MiB block (`/proc/buddyinfo` had none of order 9 or 10) and compaction did not make one. The memory is
  fragmented, which tcmalloc does not change. With the GPU path, the weights and the KV cache are in Vulkan memory
  (Turnip's GEM buffers, shmem), to which `MADV_COLLAPSE` does not apply, and the huge pages gave no speed when they
  worked, so the option stays off.
- **The vision and audio towers** (0.9 GiB in BF16): the server did not start with them, even without MTP: the
  watchdog stopped it when `MemAvailable` fell to 0.61 GiB while loading. On since 2026-12-02
  ([Vision, audio and video](#vision-audio-and-video-2026-12-02)).
- **A 1 GiB int8 KV cache** (~110k tokens): with MTP, the minimum `MemAvailable` during a 47k-token prompt is already
  1.36 GiB, and another 0.5 GiB would leave ~0.85 GiB next to SteamVR. Not done; without MTP it would be ~1.5 GiB.
- **Proposing the FP8 and int8 KV caches of [cpu_attn_quant](cpu_attn_quant/README.md) to vLLM:** an upstream pull
  request is a decision for the owner of this repository, not done here.

## Speculative decoding with the MTP drafter (2026-12-01)

The [profile](#profile-of-a-decoding-step-2026-11-30) made speculative decoding the one large lever for generation,
and vLLM's standalone CPU model runner (used on Arm, where there is no Triton) did not support it. Instead of making
`triton-cpu` work for the regular runner ([the attempt](#speculative-decoding-with-triton-cpu-2026-11-30)),
[vllm-cpu.patch](vllm-cpu.patch) and [cpu_mtp.py](../agx_ai/vllm/frame/cpu_mtp.py) (installed as
`vllm/v1/worker/cpu/frame_mtp.py`) add Google's Gemma 4 MTP drafter
([`google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant`](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant),
4 layers with a hidden size of 256, 0.16 GB in BF16) to the standalone runner, in PyTorch:

- **Drafting.** The drafter is Q-only: its layers read the K and V of the target's last sliding-window and
  full-attention layers from the target's KV cache and write none. It runs on the last accepted token of each request
  only (the target's hidden state there and the token sampled after it), once per drafted token, with greedy drafts
  from its centroid-masked output layer (the top 32 of 2048 token clusters). Its argmax over the 4096 tokens of those
  clusters, in float32 with `index_select`, takes 0.4 ms instead of 1.8 ms with vLLM's `einsum` in BF16.
- **Verification.** The scheduler gives the target the last token and the drafts, the runner computes the logits of
  all of them, and rejection sampling for a one-hot draft distribution keeps the output distribution exactly that of
  the target: a draft is accepted with its probability under the target's temperature, top-k and top-p, and at the
  first rejection, the token is sampled from the target's distribution without the rejected token (greedy requests:
  accepted if it is the argmax). A statistical test with 40000 samples matched the target distributions within the
  sampling noise (total variation distance 0.008, after an accepted draft 0.008-0.023). Requests with logprobs or
  structured output get no drafts.
- **The cost of a step** with 2 drafted tokens (with 94 % acceptance, 2.9 tokens per step): the target's forward
  pass with 3 tokens 97.8 ms (with one token ~95 ms), the logits (the int4 lm_head) and the rejection sampling
  16.4 ms (of which 2.9 ms the sampling), the 2 draft steps 8.3 ms (2.6 ms each in the compiled drafter, 1.4 ms each
  for the top token; the drafter without `torch.compile` 13.9 ms for both). In all 124.5 ms instead of ~99 ms for one
  token.

**In the server** (2048-token prompts, the same day; 1-3 drafted tokens with `num_speculative_tokens`):

| Test | Without MTP | 1 drafted token | 2 drafted tokens (kept) | 3 drafted tokens |
|---|---|---|---|---|
| Generation (256 tokens) | 9.9 t/s | 16.2 t/s (98 % accepted) | **23.9 t/s** (94 %) | 28.8 t/s (93 %) |
| Chat (18 requests, up to 512 tokens) | 9.6 t/s | 13.1 t/s (65 %) | **15.9 t/s** (53 %) | 16.8 t/s (45 %) |
| 6.4k tokens of context | generation 8.9 t/s | 12.1 t/s (61 %) | **14.3 t/s** (49 %) | 14.1 t/s (36 %) |
| Edit (a 2359-token file copied with a change) | 9.1 t/s | 15.3 t/s (97 %) | **21.6 t/s** (97 %) | 26.3 t/s (94 %) |
| 47k tokens of context | generation 7.2 t/s | | **11.2 t/s** (50 %) | 10.9 t/s (38 %) |
| Minimum `MemAvailable` during a 47k-token prompt | 2005 MiB | | 1360 MiB | 1126 MiB |

- Prompt processing is unchanged (178-180 t/s at 2048 and 6.4k tokens).
- **Memory:** ~0.65 GiB more with 2 drafted tokens, ~0.9 GiB with 3. The drafter's weights are 0.16 GB; in the same
  state (after a generation test), the worker process had 0.45 GiB more anonymous memory (4.20 vs 3.75 GiB) and the
  API server ~0.4 GiB more (1.18-1.29 vs 0.73-0.76 GiB), which building the engine configuration does not explain
  (the same 1.19 GiB in a bare process with and without the speculative configuration); not investigated further.
- **Kept: 2 drafted tokens.** 3 are 20 % faster when the output repeats the input (edits) and as fast in chat and at
  depth, but cost another 0.23 GiB, and the headroom next to SteamVR is already small.
- Greedy outputs with and without MTP (10 prompts, 300 tokens): 1 identical, 9 diverged after 48-333 characters,
  each at a near-tie: re-processing the text as a prompt, the target's top two tokens were 0.125-0.375 nats apart
  (the resolution of BF16 logits near the softcap of 30), and its argmax was the token chosen with MTP each time.
  Verifying 3 tokens at once runs other kernels than decoding one (KleidiAI's GEMM instead of its GEMV, the attention's
  prefill path), which round differently.

**Final benchmark** (the built image and [config.yaml](config.yaml), 2 drafted tokens): generation 21.9 t/s (94 %
accepted), chat 15.3 t/s (53 %), edits 20.4 t/s (97 %), prompts 193.6 t/s at 2048 tokens; 6.4k tokens of context:
prompt 183.6 t/s, generation 13.4 t/s; 16k: 174.7 / 12.5 t/s; 40k: 155.0 / 11.1 t/s; 47k: 150.5 / 10.7 t/s. The
minimum `MemAvailable` during the run was 1143 MiB (1360 MiB in the earlier run with the same settings).

## Attention of prompts on the GPU (2026-12-01)

With the GEMMs on the GPU, the attention became the part of long prompts that grows: the 7 layers without a sliding
window attend to all earlier tokens, and the CPU's int8 kernel takes 0.9 s per such layer for a chunk of 1024 tokens at
47k tokens of context. [vulkan_gemm](vulkan_gemm/README.md#attention-2026-12-01) computes it on the GPU as well:

- [vllm-cpu.patch](vllm-cpu.patch) allocates vLLM's KV cache (0.5 GiB) in Vulkan memory (`frame_vk.kv_buffer`), which
  the CPU uses as before and the GPU reads through buffer device addresses.
- Shaders with int8 dot products like the CPU kernel (int8 queries and keys, uint8 probabilities times the V scales
  per 32 keys): Q @ K^T with the softmax of each tile of 64 keys in the registers, so that no logits go to memory, then
  the normalization, P @ V and the output in bf16.
- The CPU kernel computes the last 30 % of the tokens of the chunk meanwhile (`FRAME_VK_ATTN_CPU_SHARE`).
- Only for the layers without a sliding window and chunks of at least 128 tokens: the 35 sliding-window layers attend
  to at most ~1.5k keys, for which the CPU is as fast.

**The kernel alone** (1024 tokens, [test_frame_vk_attn.py](vulkan_gemm/test_frame_vk_attn.py)): at 47k tokens of
context 343 ms with 30 % on the CPU vs 933 ms on the CPU alone (the GPU alone: 492 ms), at 16k 118 vs 291 ms, at 2k
15 vs 25 ms, with the same error against an exact reference (1.3-1.5 % vs 1.3-1.7 %).

**In the server** (the previous column is the [GEMMs on the GPU](#prompt-processing-on-the-gpu-2026-12-01)):

| Test | GEMMs on the GPU | GEMMs and attention on the GPU (kept) |
|---|---|---|
| Generation (256 tokens, greedy) | 10.1 t/s | 10.1 t/s |
| Prompt processing (2048 tokens) | 185.0 t/s | 186.4-188.4 t/s |
| Chat (18 requests, up to 512 tokens) | 9.5 t/s | 9.4 t/s |
| 6.4k tokens of context | prompt 168.1 t/s, generation 8.9 t/s | prompt **178.8 t/s**, generation 9.1 t/s |
| 16k tokens of context | prompt 149.1 t/s, generation 8.4 t/s | prompt **170.2-170.5 t/s**, generation 8.3 t/s |
| 40k tokens of context | prompt 115.9 t/s, generation 7.7 t/s | prompt **152.1 t/s**, generation 7.6 t/s |
| 47k tokens of context | prompt 109.4 t/s, generation 7.4 t/s | prompt **148.9 t/s**, generation 7.2 t/s |
| Memory (`MemAvailable` drop) | 8.2-8.6 GiB | 8.0-8.2 GiB; at least 1.69 GiB available during a 47k-token prompt |

- **The CPU share** of the attention at 40k tokens: 20 % 150.9 t/s, 30 % 152.1 t/s, 40 % 146.8 t/s. Kept: 30 %.
- **Quality:** the retrieval test at 9k and 31k tokens, against the CPU with the same int8 KV cache: KL divergence
  0.0045, 6 flipped top tokens, 82/88 identical answers (the GEMMs alone on the GPU: 0.0027, 2 flips, 86/88). The two
  int8 attentions err differently, so both were also compared with the BF16 KV cache on the CPU (offline, from the
  stored log probabilities): KL divergence 0.0041 with the attention on the GPU vs 0.0042 with only the GEMMs (the
  CPU's int8 cache 0.0024, the noise floor 0.0021): the attention adds no divergence of its own. Correct answers:
  83/88 (the GEMMs alone 81/88, the CPU 79/88).
- Decoding reads the KV cache from Vulkan memory as fast as before (generation within the noise).

## Prompt processing on the GPU (2026-12-01)

On the CPU, prompt processing is compute-bound: KleidiAI's int4 x int8 GEMMs run at ~0.74 TOPS with the 5 big cores
and take ~70 % of a prompt chunk (the rest is the attention, the norms and activations, the per-layer embeddings and
the compiled graph's own code). [vulkan_gemm](vulkan_gemm/README.md) runs those GEMMs on the Adreno 750 instead: a
Vulkan compute shader of this repository that reads KleidiAI's packed int4 weights directly from the same memory as
the CPU (Turnip's host-visible, cached memory; the CPU reads it as fast as ordinary memory), with the int8 dot
products of mixed signedness that Turnip accelerates on the A750. [vllm-cpu.patch](vllm-cpu.patch) moves the weights
into Vulkan memory while loading and routes vLLM's `Dynamic4bitLinearKernel` to it: GEMMs of at least 128 tokens go to
the GPU, with a fifth of their rows on the CPU at the same time; decoding stays on KleidiAI. Everything else stays on
the CPU, and nothing else of vLLM changes (scheduler, paged KV cache, `torch.compile`). The image builds Turnip (the
Mesa commit of [../llama-cpp-frame](../llama-cpp-frame)) and glslang for Ubuntu 22.04 (+20 MB), and the container
gets the GPU (`AddDevice=/dev/dri`, `GroupAdd=keep-groups`, `VLLM_FRAME_VK=1` in [vllm.container](vllm.container)).

**The GEMMs alone** (1024 tokens; [details](vulkan_gemm/README.md#measurements-2026-11-30)): the GPU at 2.0-2.3 TOPS,
~3x KleidiAI (E4B's gate and up projections: 47 vs 154 ms), with the same error against an exact product (0.8-0.9 %).
Below ~128 tokens, the GPU's ~1 ms per call makes the CPU as fast. A first shader with fp16 arithmetic reached only
0.5-0.7 TOPS, slower than the CPU.

**In the server** ([config.yaml](config.yaml), `bench_http.py`; the CPU-only column is the
[int8 KV cache](#int8-kv-cache-2026-11-30) measurement of 2026-11-30):

| Test | CPU only | GPU GEMMs | GPU GEMMs, 20 % of the rows on the CPU (kept) |
|---|---|---|---|
| Generation (256 tokens, greedy) | 10.4 t/s | 10.2 t/s | 10.1 t/s |
| Prompt processing (2048 tokens) | 68.8 t/s | 160.7-164.6 t/s | **185.0 t/s** |
| Chat (18 requests, up to 512 tokens) | 9.8-9.9 t/s | 9.5 t/s | 9.5 t/s |
| 6.4k tokens of context | prompt 66.0 t/s, generation 9.5 t/s | prompt 151.2-154.6 t/s, generation 9.0-9.1 t/s | prompt **168.1 t/s**, generation 8.9 t/s |
| 16k tokens of context | prompt 63.4 t/s, generation 8.9 t/s | prompt 137.8-141.0 t/s, generation 8.6 t/s | prompt **149.1 t/s**, generation 8.4 t/s |
| 40k tokens of context | prompt 56.7 t/s, generation 8.0 t/s | prompt 109.3-111.0 t/s, generation 7.6-7.8 t/s | prompt **115.9 t/s**, generation 7.7 t/s |
| 47k tokens of context | | | prompt 109.4 t/s, generation 7.4 t/s |
| Memory (`MemAvailable` drop) | 7.6-8.4 GiB | 8.2-8.4 GiB | 8.2-8.6 GiB; at least 1.76 GiB available during a 47k-token prompt |

- **Generation is unchanged.** Run after run the same day, the old image generated 10.1-10.3 t/s (chat 9.5-9.7) and
  this one 9.9-10.2 t/s (chat 9.5); the lower values than on 2026-11-30 are the day's conditions. The first version
  converted the activations between bf16 and float32 inside the op, which cost ~15 us per call and 3-4 % of the
  generation speed; vLLM's `torch.compile` fuses these conversions when they are left to Python. The memory is the
  same as without the GPU within the noise of the measurement (the weights are not duplicated).
- **The CPU share** (`FRAME_VK_CPU_SHARE`, percent of the rows of each GEMM that KleidiAI computes while the GPU
  computes the others): 12.5 % 184.5 / 150.7 t/s (2048-token prompt / 16k tokens), 20 % 187.4 / 148.9, 25 %
  184.4-187.1 / 142.6-143.0, 30 % 173.4 / 135.6. Kept: 20 %.
- **Quality:** the retrieval test at 9k and 31k tokens against the CPU with the same int8 KV cache: KL divergence 0.0027,
  2 flipped top tokens, 86/88 identical answers, 81/88 correct (the CPU: 79/88); the noise floor of a lossless change
  is 0.0021 with 2 flipped top tokens. The GPU path quantizes the activations to int8 per token like KleidiAI (with a
  symmetric instead of an asymmetric range).
- **Not better:** quantizing the activations on the CPU while copying them into Vulkan memory (a quarter of the bytes)
  instead of copying float32 and quantizing on the GPU: 160.7-161.3 vs 164.6 t/s for 2048 tokens, kept for simplicity.
- **Compared with llama.cpp on the GPU** ([../llama-cpp-frame](../llama-cpp-frame)): 216-228 t/s for 2048 tokens,
  133 t/s at 16k and 89 t/s at 30k tokens. vLLM is now 15-20 % slower on short prompts and faster on long ones, where
  llama.cpp's attention on the GPU (limited to ubatch 128 at long contexts to avoid GPU hangs) slows down more than
  vLLM's int8 attention on the CPU. Generation remains llama.cpp's strength (14.6 vs 10.1-10.4 t/s).

The context stays at 49152 tokens: a 47k-token prompt now takes ~7 min instead of ~15 (since the
[attention on the GPU](#attention-of-prompts-on-the-gpu-2026-12-01): ~5.3 min), but a larger KV cache (1 GiB:
~110k tokens) would leave ~1.3 GiB of `MemAvailable` next to SteamVR.

## A faster GEMV (2026-11-30)

The [profile](#profile-of-a-decoding-step-2026-11-30) left one larger item, the GEMVs, which read KleidiAI's packed
int4 weights from DRAM below the speed of plain reads (44 GB/s). A prototype
([cpu_ops/gemv_proto.cpp](cpu_ops/gemv_proto.cpp): an int4 x int8 GEMV with group size 32 and BF16 scales, in blocks of
4 rows, `SDOT`) over 48 matrices of 10240 x 2560 tested software prefetching (256-2048 bytes ahead) and giving the X4
1.4-2.4x the rows of an A720:

| GEMV, 5 big cores, from DRAM | Time | Packed weights read |
|---|---|---|
| KleidiAI (`_dyn_quant_matmul_4bit`, as in vLLM) | 397 µs | 37.4 GB/s |
| Prototype, equal split, no prefetching | 390-441 µs | 33-38 GB/s |
| Prototype, best prefetch distance (512-1024 bytes) | 428-430 µs (run with 441 µs without) | 34-35 GB/s |
| Prototype, X4 with 1.4-2.4x the rows | 373-406 µs | 36-39 GB/s |

The runs vary by ~10 %, and none was clearly faster than KleidiAI, which already reads its 14.8 MB (int4 values and
BF16 scales) at ~37 GB/s, not 33 GB/s as counted before from the int4 values alone. With at most ~15 % of the GEMVs
left to plain reads, a new GEMV kernel is not worth it.

## int8 KV cache (2026-11-30)

The [FP8 KV cache](#fp8-kv-cache-2026-11-29) halved the KV memory but was no faster, slightly worse in quality, and
slower on prompts. [cpu_attn_quant](cpu_attn_quant/README.md) now also has an int8 KV cache with a scale per token
and head (vLLM's `int8_per_token_head`, so far only in its Triton backend), following
[INT8_ATTENTION.md](INT8_ATTENTION.md): a new NEON attention kernel computes Q@K^T with the int8 matrix
multiply-accumulate (`SMMLA`, queries quantized to int8 per token and head) and P@V with `USMMLA` (the probabilities
times the V scales quantized to uint8 per row and KV block), and the cache writer quantizes each token's keys and
values with absmax / 127. [vllm-cpu.patch](vllm-cpu.patch) sets its page size (the Triton format's) and routes it to
the extension, now named `_C_cpu_attn_quant`.

The kernel ([kernel measurements](cpu_attn_quant/README.md#kernel-measurements)): decode attention at 47k tokens 3.2
vs 6.1 ms per call with BF16 (the BF16 kernel reads the KV cache at ~31 GB/s, the DRAM's speed, so the half-size
cache is twice as fast), prefill chunks 1.3-1.5x as fast; output error 1.5-2.7 % RMS against BF16 attention
(FP8: 5-7 %, BF16 kernel: 0.2-0.5 %).

In the server, the image built from the [Dockerfile](Dockerfile), [config.yaml](config.yaml) with the BF16 cache
(1 GiB) or the int8 one (0.5 GiB), `bench_http.py` with depths up to 40k tokens:

| Test | BF16 KV cache, 1 GiB | int8 KV cache, 0.5 GiB (two runs) |
|---|---|---|
| Generation (256 tokens, greedy) | 10.1 t/s | 10.4, 10.4 t/s |
| Prompt processing (2048 tokens) | 66.2 t/s | 68.8, 67.7 t/s |
| Chat (18 requests, up to 512 tokens) | 9.7 t/s | 9.9, 9.8 t/s |
| 6.4k tokens of context | prompt 64.4 t/s, generation 9.0 t/s | prompt 66.0 t/s, generation 9.5 t/s |
| 16k tokens of context | prompt 60.8 t/s, generation 8.3 t/s | prompt 63.4 t/s, generation 8.9 t/s |
| 40k tokens of context | prompt 52.4 t/s, generation 7.0 t/s | prompt 56.7 t/s, generation 8.0 t/s |
| KV cache | 60061 tokens | 55610 tokens |
| Memory (`MemAvailable` drop) | 8.2 GiB | 7.6, 7.9 GiB |
| Retrieval (88 questions), KL divergence to BF16 | 80/88 (the reference) | 79/88, 0.0024, 1 flipped top token |

The noise floor of the KL divergence is 0.0021 with 2 flipped top tokens (a lossless change of the prefill chunk),
FP8 had 0.0030 and 4, so int8 is within the noise (its 99th percentile of the KL divergence per token, 0.028, is even
below the noise floor's 0.039). The 0.5 GiB hold 7 % fewer tokens than FP8's 60061: besides the scales (0.8-1.6 %),
the page sizes of the full and the sliding-window layers (1032 and 520 bytes per token and KV head) no longer divide
each other, so vLLM pads them. The context stays at 49152 tokens, as it is limited by the prompt speed (a 40k-token
prompt takes 12 min).

Kept: [config.yaml](config.yaml) uses the int8 cache with `kv-cache-memory-bytes`, and
[vllm.container](vllm.container) no longer sets `VLLM_CPU_KVCACHE_SPACE` (which would override it).

## Gated GELU split across the threads (2026-11-30)

The profile showed Gemma's gated GELU, `GELU_tanh(x[:d]) * x[d:]`, at 110 µs per layer: Inductor's kernel (like vLLM's
`_C.gelu_tanh_and_mul`) parallelizes only over the tokens, so in decoding one thread computes all 10240 values while
the others wait. [cpu_ops/frame_ops.cpp](cpu_ops/frame_ops.cpp) splits each token's values into chunks of 1024
across the threads (NEON with Sleef's `tanh`); in isolation it took 24 instead of 61 µs for one token and was faster
for 3 and 28 tokens too ([cpu_ops/test_frame_ops.py](cpu_ops/test_frame_ops.py), float32 error ~1e-8). In the server
(`GeluAndMul.forward_native` calling it, built image vs the same with the op, B-A-B):

| Variant | Generation | Prompt (2048) | Chat | 6.4k / 16k: prompt, generation |
|---|---|---|---|---|
| Built image | 10.7 t/s | 67.6 t/s | 10.1 t/s | 65.0 / 61.5 t/s, 9.4 / 8.6 t/s |
| Gated GELU of `_C_frame` | 10.6, 10.7 t/s | 61.8, 61.9 t/s | 10.1, 10.1 t/s | 58.6 / 55.5 t/s, 9.4 / 8.6 t/s |

No gain in generation, and prompts 8.5 % slower (Inductor can no longer fuse the GELU with its neighbours in prefill).
The 110 µs were mostly the profiler's overhead on a small kernel. Not used; the other small items of the profile
(the attention wrappers, the BF16 per-layer projection) would be within the noise as well.

## Speculative decoding with triton-cpu (2026-11-30)

The profile makes speculative decoding the one large lever: from DRAM, KleidiAI's GEMV costs the same for 1-3 tokens
(5 big cores, 10240 x 2560, 48 matrices):

| Tokens | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Time per GEMV | 395 µs | 398 µs | 402 µs | 465 µs | 832 µs |

So verifying 2 drafted tokens would cost the linear layers almost nothing. llama.cpp's MTP 1 on the GPU gives +22 %
(14.6 vs 12.0 t/s, 65-69 % acceptance).

vLLM's CPU backend on Arm uses a standalone model runner because there is no Triton for it, and that runner does not
support speculative decoding. `triton-cpu` publishes an aarch64 wheel of the version that vLLM v0.34.0 pins for x86
(v3.8.0, `triton-3.8.0+cpu-cp312-abi3-manylinux_2_27_aarch64...whl`). With it installed (a test image on top of this
one), vLLM uses its regular model runner on Arm, with its Triton kernels for the input preparation and the sampling,
and the MTP drafter (`google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant`) loads. It did not get to serve:

- `triton-cpu` assembles LLVM's output with `gcc -mcpu=native`, and GCC does not recognize the Snapdragon's cores: it
  falls back to a baseline without SVE, which LLVM's code uses (`addvl` "not supported"). A `CC` wrapper that passes
  `-march=armv9.2-a+i8mm+bf16+dotprod+fp16` instead fixed that.
- The Triton kernels are compiled at the first start, on one core: ~45 s each for the simple ones. The
  vocabulary-wide sampling kernels did not compile: LLVM's code generation for `_bias_kernel` (logit bias, allowed
  tokens and minimum tokens) grew past several GB within minutes with its 8192-element blocks, took 10 min with 1024,
  and grew again with 256; `_temperature_kernel` (a division) had not finished after 14 min with 8192. Each attempt
  was stopped by the memory watchdog after loading (the regular runner also takes ~0.6 GiB more than the standalone
  one).
- What remains to make it work: PyTorch versions of the sampler's vocabulary-wide Triton kernels on the CPU (or a
  `triton-cpu` that compiles them), then the compile cache of the other kernels, and a check of the memory with the
  drafter: with the 1 GiB KV cache, the free memory already fell below 1 GiB at the start. Kept in [TODO.md](TODO.md).

## Profile of a decoding step (2026-11-30)

The built image with the final configuration, profiled in two ways during greedy generation at a short context:
vLLM's torch profiler (`profiler-config: {"profiler": "torch", ...}`, `POST /start_profile` and `/stop_profile` around
64 generated tokens, with `TORCHINDUCTOR_CPP_ENABLE_KERNEL_PROFILE=1` so that Inductor's C++ kernels appear in it), and
`perf record -e cycles:u -g -p <worker>` on the host for 15 s of generation, with the symbols from the image mounted
(`podman unshare` + `podman image mount`, `perf report --symfs`). The profiler slowed generation from 10.7 to 9.4 t/s
and inflates small kernels (see the [gated GELU](#gated-gelu-split-across-the-threads-2026-11-30)).

| Per decoding step (torch profiler, ~96 ms) | Time |
|---|---|
| KleidiAI int4 GEMVs (`_dyn_quant_matmul_4bit`): gate/up 30.7 ms, down 16.2 ms, lm_head 9.4 ms, attention projections ~8.5 ms, per-layer gates ~2 ms | **67.7 ms** |
| The compiled graph's own Python code (`Call CompiledFxGraph`, self) | 8.6 ms |
| Attention: the custom-op wrappers (KV cache views, metadata) 6.2 ms, the kernels 1.9 ms, the KV cache writes 0.5 ms | 8.6 ms |
| Gated GELU (Inductor's fused kernel, on one thread) | 4.7 ms |
| Per-layer model projection (BF16, oneDNN, 10752 x 2560) | 1.7 ms |
| Norms and other fused kernels | 1.8 ms |
| Step bookkeeping (`execute_context`, guards) | 2.1 ms |
| Sampling (softcap `tanh` over 262144 logits, copy, Gumbel sampling) | 0.9 ms |

`perf` agrees: 67 % of the worker's CPU cycles are in KleidiAI's GEMV kernel
(`kai_kernel_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod`), 23.5 % in OpenMP's barriers (threads
waiting for the next parallel region while the main thread runs Python, or for the slowest thread), ~2 % in Python and
0.3 % in the attention kernels.

**The GEMVs run at the speed of DRAM.** The isolated benchmark of [Offloading](#offloading-to-the-little-cores-or-the-gpu-with-custom-code-2026-11-29)
had repeated one matrix, which stayed partly in the caches. Cycling through 48 different 10240 x 2560 matrices
(630 MB), the 5 big cores take 395 µs per GEMV (33 GB/s of int4 values, 37 GB/s of packed weights with their
scales), the same as in the server (down projection: 388 µs), and a plain read of 1 GiB reaches 44 GB/s. So decoding
is bound by the memory as far as the CPU can read it: a perfect GEMV kernel could gain at most ~15 % of the 68 ms, and `cpu_gemm_wna16` (W4A16) would read the same bytes. The
rest of a step (~28 ms with the profiler) is spread over many small items.

## The vllm-vulkan plugin (2026-11-29)

Could the community plugin [vllm-vulkan](https://github.com/ericcurtin/vllm-vulkan) (commit `7585de3`,
2026-10-16; ~140k lines of Rust, Python and shaders) run E4B on the Adreno 750? It has grown since the survey in
[../llama-cpp-frame](../llama-cpp-frame/README.md#alternative-inference-engines): quantized matrix-vector shaders, a
Gemma 4 path (E2B, 12B and 31B) and a native Gemma engine. Read from the source and checked against the Adreno's
limits (`vulkaninfo` of the host's Turnip); not built, because the source alone rules it out:

- **It has two separate parts.** Inside vLLM, it runs vLLM's CPU model runner and replaces the `forward` of each
  RMSNorm and linear layer with a Vulkan dispatch. Its fused Gemma engine (`VulkanModel` in `src/lib.rs`) is "not
  wired into vLLM's scheduler/paged-KV-cache"; it runs one sequence at a time from Python scripts, without vLLM's
  server.
- **Inside vLLM, nothing of this checkpoint would run on the GPU.** The linear hooks fall back to the CPU unless the
  weight is FP32, FP16 or BF16, and the W4A8 layers of this checkpoint store int8 values: only the norms would be
  offloaded. With BF16 weights instead, E4B takes ~16 GB (the per-layer embeddings alone 5.6 GB), more than the
  Frame's RAM. Each offloaded operation is also a queue submission and a fence wait from PyTorch, ~7 linear layers
  and ~5 norms in each of the 42 layers per token: hundreds of hand-offs of ~0.1-0.5 ms each, more than a whole
  token takes now (~96 ms).
- **It pins vLLM 0.20.1** (`.vllm-version`), built from source for the CPU, so the patches of this configuration
  (written for v0.34.0: the KleidiAI path, the quantized embeddings, the sampler, the FP8 attention) would have to
  be ported back.
- **The native engine does not know E4B.** Its Gemma 4 configurations are hard-coded (E2B, 12B and 31B). E4B's
  `config.json` has `model_type: gemma4`, which the loader takes as the 31B NVFP4+FP8 checkpoint; anything else falls
  back to the E2B constants. E4B (hidden size 2560, 42 layers, 2 KV heads on the sliding layers, 18 KV-shared
  layers) would need a configuration read from `config.json`, and the E2B path assumes one KV head (MQA) in places.
  Its weights would be requantized to its own formats (Q4_0 with round-to-nearest from the unquantized QAT
  checkpoint, close to but not bit-exact with Google's GGUF).
- **The Adreno's limits:** every storage buffer is bound with `VK_WHOLE_SIZE`, and only the LFM2 engine splits
  tensors for `maxStorageBufferRange`, which is 128 MiB on Turnip. E4B's lm_head is 1.25 GiB in FP16 and ~0.35 GiB
  in Q4_0. The subgroup attention shaders need a subgroup size of 64 and are skipped on Turnip's default of 128 (the
  scalar attention remains), and the host's Turnip does not accelerate int8 dot products (only Mesa main does, see
  [../llama-cpp-frame](../llama-cpp-frame/README.md#turnip-from-mesa-main-and-mmvq)).

**Conclusion:** not feasible with reasonable effort. Using it through vLLM would gain nothing for this checkpoint
and could not fit an unquantized one. Its native engine could perhaps be extended to E4B (a configuration from
`config.json`, the GQA and KV sharing of E4B, splitting buffers above 128 MiB, shaders for 128-wide subgroups), but
that is a separate single-user engine without vLLM's server, scheduler or paged KV cache, and llama.cpp's Vulkan
backend already runs E4B on this GPU at 14.6 t/s with Google's bit-exact Q4_0 weights
([../llama-cpp-frame](../llama-cpp-frame)).

## Offloading to the little cores or the GPU with custom code (2026-11-29)

Could custom code give part of the work to the A520 little cores or to the Adreno 750? First, how fast each core
type is and what limits a decode step. KleidiAI's int4 GEMV (`_dyn_quant_matmul_4bit`, vLLM's W4A8 linear layers),
one 10240 x 2560 FFN projection of E4B with one token, without a server running. These times repeat the same 13 MB
matrix, which is partly read from the caches (12 MB L3 and the system cache); see the correction below:

| Cores (threads) | Time per GEMV | int4 weights read |
|---|---|---|
| X4 (CPU 7) | 495 µs | 26.5 GB/s |
| One A720 (CPU 3 or 5) | 837-839 µs | 15.7 GB/s |
| One A520 (CPU 0) | 2104 µs | 6.2 GB/s |
| X4 + 4 A720 (CPUs 3-7, as configured) | 193-256 µs | 51-68 GB/s |
| X4 + 5 A720 (CPUs 2-7) | 191-244 µs | 54-69 GB/s |
| CPUs 0, 1, 3-7 (7 threads) | 649 µs | 20 GB/s |
| All 8 | 1713 µs | 7.7 GB/s |
| X4 + 4 A720, 48 different matrices (from DRAM, 2026-11-30) | 395 µs | 33.2 GB/s |
| X4 alone, 48 different matrices (from DRAM, 2026-11-30) | 457 µs | 28.7 GB/s |

- **Relative speeds:** A720 0.59 of the X4, A520 0.24. The two A520s together are worth 0.8 of an A720, 14 % of the
  5 big cores' compute.
- **The GEMVs are bandwidth-bound already** (corrected on 2026-11-30): from DRAM, the 5 big cores read the weights at
  ~33 GB/s, the X4 alone at ~29 GB/s (counting the int4 values only; with the BF16 scales, KleidiAI's packed weights are
  14.8 instead of 13.1 MB, so ~37 GB/s); the ~68 GB/s above came from the caches. A plain read (a sum over 1 GiB) reaches
  44 GB/s with the 5 big cores (36 GB/s on the X4 alone, 39 GB/s with all 8), far below the LPDDR5X's ~77 GB/s peak:
  the CPU cluster cannot pull more. More cores cannot make the GEMVs faster; a better kernel could gain at most
  ~15 % (37 -> 44 GB/s), and a prototype did not (see [A faster GEMV](#a-faster-gemv-2026-11-30)). With a static split, the little cores make it 3-7x slower (every thread gets an equal share).
- **Where the time goes** (corrected on 2026-11-30 by the [profile](#profile-of-a-decoding-step-2026-11-30)): the
  matrix multiplications take ~76 % of a decoding step, at the DRAM speed above; the rest is the attention, the
  norms and activations, and the Python and `torch.compile` code of the step. The earlier estimate here (~60 % not
  reading weights) assumed the cached ~67 GB/s.

**Little cores with custom code:**
- A dynamic split (llama.cpp's scheme) of the GEMVs could at best reach the memory bandwidth that the big cores already
  reach: ~0 %. For the compute-bound prompts, the A520s could add at most ~14 %, minus the cost of finer chunks; the
  llama.cpp measurement below (+15 % prompts with all 8 threads, slower generation) matches that.
- Separate work for them: the front end (API server, engine core), measured below without effect; the sampler, now
  0.7 ms; detokenization, which is small. There is no other independent work in a decode step: each operation needs
  the previous one's result.
- So at most a few percent on prompts, for a PyTorch and vLLM rebuild ([Using the little cores
  too](#using-the-little-cores-too-2026-11-27)). Not worth it.

**The GPU with custom code:**
- The Adreno 750 is reachable from a container only through Vulkan (Turnip, see
  [../llama-cpp-frame](../llama-cpp-frame/README.md#backends-and-drivers)), so custom code would be Vulkan compute
  shaders called from a PyTorch extension, or ggml's Vulkan backend as a library, with a copy of the offloaded weights
  in Vulkan buffers (the host's Turnip, Mesa 26.3-devel, does not expose `VK_EXT_external_memory_host` to import
  vLLM's memory), which costs memory on a device where memory is the limit.
- **Decode:** offloading the bandwidth-bound GEMVs gains little: llama.cpp on the GPU generates 12.0 t/s without MTP
  (vs vLLM's 10.7 t/s on the CPU), so the GPU reads the same memory only ~10-20 % faster than the CPU cluster. Each
  hand-off between the CPU and the GPU costs a queue submission and a fence wait (~0.1-0.5 ms). With the GPU and the CPU each doing half of
  every matrix, there would be two hand-offs per layer, ~84 per token, ~10-40 ms: more than a parallel split could save.
  llama.cpp's hybrid configurations show this ([../llama-cpp-frame](../llama-cpp-frame/README.md#cpu--gpu-hybrid-configurations):
  the splits averaged the speeds and added a synchronization each). Offloading whole layers runs them one after
  another, so that is equivalent to running more of the model in llama.cpp on the GPU, which generates 14.6 t/s.
- **Prefill** is where the GPU is faster (llama.cpp: 216 vs vLLM's 68.6 t/s for 2048 tokens, with Turnip's int8 dot
  products): offloading the linear layers of a prompt chunk (1024 tokens, one hand-off per layer) to Vulkan GEMMs could
  make prompts ~2-3x faster. That is most of a Vulkan backend for vLLM (int4 GEMMs, the per-layer embeddings, and
  ideally the attention), the work that the vllm-vulkan plugin
  ([Alternative inference engines](../llama-cpp-frame/README.md#alternative-inference-engines)) has not finished, and
  the GPU hang limit of the Turnip/msm driver (~1.9 s per dispatch) would apply to it too.

**Conclusion:** neither the little cores nor the GPU can make vLLM's decoding on the Frame faster: the weights are
already read at the speed the CPU cluster can reach (and the GPU only slightly faster), and the rest of a step does not
split across devices. The only offload with a real gain would be prefill on the GPU. It turned out not to need a
whole Vulkan backend: offloading only the int4 GEMMs made prompts 2.0-2.7x as fast
([Prompt processing on the GPU](#prompt-processing-on-the-gpu-2026-12-01)). The [profile](#profile-of-a-decoding-step-2026-11-30) of 2026-11-30 confirmed that
decoding is limited by reading the weights.

## Final benchmark (2026-11-29)

The final configuration ([config.yaml](config.yaml), [vllm.container](vllm.container)'s environment) in the image
built from the [Dockerfile](Dockerfile), with `bench_http.py` (depth: a code context and a question, up to 512 tokens
generated); in parentheses the final benchmark of 2026-11-27, before the sampler fix:

| Test | vLLM on the CPU | llama.cpp on the GPU ([../llama-cpp-frame](../llama-cpp-frame)) |
|---|---|---|
| Generation (256 tokens, greedy) | 10.4 t/s (10.4) | **14.6 t/s** (MTP 1) |
| Prompt processing (2048 tokens) | 68.2 t/s (68.8) | **216 t/s** |
| Chat (18 requests, up to 512 tokens) | 9.6 t/s (9.3-9.8; was 8.5) | **14.1 t/s** |
| 6.4k tokens of context | prompt 65.3 t/s, generation 8.8 t/s (66.2, 7.9) | - |
| 16k tokens of context | prompt 61.6 t/s, generation 8.3 t/s (62.0, 7.3) | prompt **132 t/s**, generation **11.4 t/s** (ubatch 512) |
| Long prompt | 47.5k tokens: 51.5 t/s, then 6.3 t/s (2026-11-27) | 64k tokens: 41.6 t/s, then 7.9 t/s |
| Context, memory | 49152 tokens, 8.5-8.7 GiB | **65536 tokens, 6.4 GiB** |
| Retrieval (88 questions) | 80/88 | **85/88** |

The long prompt was not repeated (it exceeded `bench_http.py`'s 900 s request timeout; the prefill is unchanged by
the sampler fix). Generation at depth is slower than the plain generation test because vLLM's CPU attention adds more
per token as the context grows.

## Improvements (2026-11-29)

Five changes were tried, each against the same baseline in test servers; the ones that did not help are commented
out in [config.yaml](config.yaml) and [vllm.container](vllm.container), with their measurements. `bench_http.py`
(chat: 18 requests with the model's sampling settings; generation: 256 tokens, greedy):

| Variant | Generation | Prompt (2048) | Chat | 6.4k / 16k context: prompt, generation | Memory | Kept |
|---|---|---|---|---|---|---|
| Patch of 2026-11-27 | 9.9 t/s | - | 8.1 t/s (7.9-8.3) | - | 8.1 GiB | |
| **Top-k before top-p sampler** | 9.9-10.2 t/s | 68.6 t/s | **9.6-9.7 t/s** | 65.6 / 61.8 t/s, **8.9 / 8.1 t/s** | 8.7 GiB | **yes** |
| + FP8 (E4M3) KV cache, 0.5 GiB | 10.2 t/s | 65.0 t/s | 9.4 t/s | 59.5 / 52.0 t/s, 8.9 / 8.0 t/s | 8.3 GiB | no |
| + int8 embedding, MSE rounding | 10.0 t/s | 68.5 t/s | 9.7 t/s | - | 8.3 GiB (+0.3 GiB of weights) | no |
| + front end on CPUs 0-2 | 9.9 t/s | 68.0 t/s | 9.7 t/s | - | 8.3 GiB | no |
| + huge pages | 10.2 t/s | 68.0 t/s | 9.6 t/s | 65.2 / 61.6 t/s, 8.7 / 8.1 t/s | 8.2 GiB | no |
| + 6 threads (CPUs 2-7), front end on 0-1 | 7.6 t/s | 72.7 t/s | 7.0 t/s | - | 8.5 GiB | no |

The memory (the drop of `MemAvailable`) varies by ±0.4 GiB between runs of the same configuration; only the KV cache
and the embedding differences are certain.

### Sampler

The model's sampling settings (`generation_config.json`: temperature 1.0, top-k 64, top-p 0.95) made vLLM sort all
262144 logits for every token: without Triton, `apply_top_k_top_p_pytorch` sorts the whole vocabulary whenever a
top-p is set, 24 ms per token on the 5 big cores, a quarter of a token at 10 t/s. Applying the top-k first (`topk`,
0.7 ms) and the top-p to those 64 logits is the same distribution, as top-p only removes tokens that top-k kept
(identical masks in 300 random cases with up to 262144 logits; ties with the 64th logit are no longer kept).
[vllm-cpu.patch](vllm-cpu.patch) does that when every request has a top-k: chat 9.7 instead of 8.1 t/s (+18 %), and
generation at 6.4k and 16k tokens of context 8.9 and 8.1 instead of 7.9 and 7.3 t/s. The `generation` test is
greedy, which never sorts, so it is unchanged.

### FP8 KV cache (2026-11-29)

vLLM v0.34.0 has an FP8 KV cache on the CPU only on x86 with AVX-512 or AMX. [cpu_attn_quant](cpu_attn_quant/README.md)
ports it to Arm as a separate extension built in the image, and [vllm-cpu.patch](vllm-cpu.patch) routes the
attention ops of an FP8 cache to it. The first port (FP8 decoded to FP32 for the portable `VEC` kernel) was correct
but 3-4x slower than BF16 at long contexts; the final one decodes FP8 to BF16 in the BFMMLA kernel that vLLM uses for
BF16 on Arm, which made it as fast as BF16 (5.9 vs 6.2 ms per decode call at 47k tokens): the attention is limited by
the computation, not by reading the KV cache.

- **Memory:** the same 60061 tokens in 0.5 GiB instead of 1 GiB (or ~120k tokens in 1 GiB, more than the context
  that is affordable to process on this CPU: a 47.5k-token prompt takes 15 min).
- **Speed:** generation as fast; prompt processing 4 % slower at 2048 tokens, 9 % at 6.4k and 16 % at 16k (the
  prefill decodes the FP8 tiles again for every chunk of queries).
- **Quality:** retrieval 81/88 (reference 80/88), but a KL divergence of 0.0030 to the BF16 reference and 4 flipped
  top tokens, above the noise floor (0.0021 and 2).

Not kept: memory is the limit on the Frame, but 0.5 GiB does not change what fits (the context is limited by the
prompt speed, and the system keeps ~1.8-3.4 GiB free either way), and prompts and quality got slightly worse. It is
in [config.yaml](config.yaml) as a commented-out option. Notes for an int8 cache with a scale per token and head
(llama.cpp's `q8_0`, closer to lossless): [INT8_ATTENTION.md](INT8_ATTENTION.md).

### Embeddings

[../agx_ai/vllm/repack/gemma4_qat.py](../agx_ai/vllm/repack/gemma4_qat.py) got `--per-layer-embed-bits` and `--rounding mse` (for
each group, the scale with the smallest squared error among absmax / d for d from 7 to 10, then a least-squares refit;
-21 % squared error for int4 on Gaussian weights, unchanged for int8). The checkpoint with the embedding in int8
(group size 128, +0.3 GiB) and the per-layer embeddings and the lm_head in int4 with MSE rounding (`--embed-bits 8
--per-layer-embed-bits 4 --lm-head-bits 4 --rounding mse`) answered 79/88 retrieval questions, with a KL divergence
of 0.0021 and 2 flipped top tokens to the reference: exactly the noise floor. So the int4 embeddings, the suspected
cause, are not why llama.cpp answers more of them (85/88; see [Quality](#quality-2026-11-27)); the remaining
differences are the int8 activations of KleidiAI's kernels (llama.cpp's GPU kernels use int8 activations too), the
BF16 attention and the order of the operations. Not kept (+0.3 GiB for nothing).

### Front end off the compute cores

The engine core process polls the worker at ~80 % of a core and, like the API server, could run on any core,
including the worker's 3-7. [vllm-cpu.patch](vllm-cpu.patch) pins both processes, with all their threads, to
`VLLM_CPU_FRONTEND_CPUS` once the worker has started (with the worker in its own process; `taskset` on `vllm serve`
cannot be used, as libgomp drops the CPUs outside the inherited mask from `VLLM_CPU_OMP_THREADS_BIND`). With CPUs
0-2: no faster (generation 9.9, chat 9.7 t/s). Not kept: the kernel's scheduler evidently keeps them out of the way of the worker's threads already.

### Huge pages

The 4.6 GiB of weights are read for every token through 4 KiB pages (the host's THP setting is `madvise`).
[vllm-cpu.patch](vllm-cpu.patch) collapses the weights and the KV cache into 2 MiB pages after the warm-up with
`madvise(MADV_HUGEPAGE)` and `MADV_COLLAPSE` (Linux 6.1+, independent of the THP setting), when
`VLLM_CPU_HUGE_PAGES=1`: 1.9 GiB collapsed (2.2 GiB of `AnonHugePages`), 3.1 GiB not, and no speed difference
(10.2 / 9.6 t/s, 8.7 / 8.1 t/s at depth). Not kept: the GEMVs stream the weights in order, which the TLB handles
well. The ranges that failed were not investigated.

### Threads, again

The core speed measurement below showed 6 threads as fast as 5 for an isolated int4 GEMV, so 6 threads (CPUs 2-7)
with the front end on 0-1 were tried again: generation 7.6 instead of 10.1 t/s (repeat of the baseline), prompts
72.7 instead of 67.5 t/s. CPU 2 also runs the system and SteamVR's work (e.g. `gamescope-xwm`, which was seen using a
whole core on CPUs 0-4 on 2026-11-28), and every decode step waits for its slowest thread. Still 5 threads.

## Using the little cores too (2026-11-27)

Could the work be split by the speed of each core, so that the two A520 little cores help instead of holding back
every step? An analysis of the code and of the measurements below (no new benchmarks):

**Why all 8 threads were slow (1.8 t/s):** every parallel loop gives each thread an equal share, and a step ends when
the slowest thread finishes. The A520s run at roughly a third of an A720's speed, so with them a step takes ~3x as
long, as measured (5.3 -> 1.8 t/s in FP16).
- The int4 matrix multiplications (KleidiAI, via PyTorch's `_dyn_quant_matmul_4bit`) run in PyTorch's
  `at::parallel_for`, whose OpenMP implementation (`invoke_parallel` in `ATen/ParallelOpenMP.h`) gives each thread
  exactly one chunk of `ceil(range / threads)`.
- vLLM's own CPU kernels (v0.34.0, `csrc/cpu`: attention, norms, activations) use `#pragma omp parallel for` with
  `schedule(static)`, `schedule(static, 1)` or no clause, which is static in GCC's libgomp too. None uses
  `schedule(dynamic)`, `guided` or `runtime`.
- So no setting can change the split: `OMP_SCHEDULE` only applies to `schedule(runtime)` loops, and neither the
  kernel's scheduler (EAS) nor `VLLM_CPU_OMP_THREADS_BIND` changes how much work a thread gets.

**What it would take:**
1. PyTorch: `invoke_parallel` would have to split the range into many small chunks that the threads take from an
   atomic counter (as llama.cpp does for its matrix multiplications), so that faster cores take more chunks. That
   needs a PyTorch build for aarch64 (hours, but possible on GitHub's arm64 runners).
2. vLLM: its CPU loops would need `schedule(dynamic)` or `guided`, and its C++ extension rebuilt.
3. Without rebuilding: several threads per big core and one per little core, so that equal shares become weighted
   ones. The big cores would then time-share threads, which OpenMP's spinning barriers usually make slower. Not tried.

**Expected gain: small.**
- Generation is not limited by the compute of the cores: a 6th big core (an A720 at 3.15 GHz) made it slower (10.5 ->
  9.7 t/s), so it is limited by the memory bandwidth and the synchronization per step, which more threads do not help.
- llama.cpp, which already splits its matrix multiplications dynamically, shows the likely result on this CPU: with
  all 8 threads, prompt processing was 15 % faster than with the 6 big cores (46 vs 40 t/s), but generation 20 %
  slower than with 4 threads (10.5 vs 13.3 t/s); see [../llama-cpp-frame](../llama-cpp-frame/README.md#llama-bench).
- Prompt processing scaled weakly with the big cores (5 -> 6 cores: +5 %), and the two A520s together add only about
  0.6 of an A720's compute: a few percent at most.
- The CPU already reaches 95 °C and throttles during long prompts; more busy cores make more heat.
- The little cores run the system and SteamVR's background work, which inference on them would slow down.

So the configuration uses the 5 big cores. On this hardware, llama.cpp on the GPU (40-65 % faster than vLLM on the
CPU) is a better use of the effort.

## Quality (2026-11-27)

[`quality_http.py`](../agx_ai/benchmark/quality_http.py) retrieval at 8k and 30k tokens of context (32 single and 12
two-step lookups each, greedy, 20 log-probabilities per answer token; results in
`../benchmark/results/agx-frame-quality.jsonl`):

| Run | Correct (8k / 30k two-step) | Same answers as the reference | Mean KL divergence | Top token differs |
|---|---|---|---|---|
| vLLM, config.yaml (reference) | 80/88 (10/12, 6/12) | - | - | - |
| vLLM, `max-num-batched-tokens: 512` (noise floor) | 80/88 (11/12, 5/12) | 86/88 | 0.0021 | 2 of 628 positions |
| llama.cpp on the GPU (preset without MTP) | **85/88** (11/12, 10/12) | 81/88 | 2.09 (median 0.00002) | 88 of 611 positions |

All single lookups were correct in all runs. llama.cpp answered more two-step lookups at 30k tokens correctly (10 vs
5-6 of 12; few questions, so the difference is uncertain). The cause was not isolated. It is not the int4 embeddings
(llama.cpp has the GGUF's Q6_K): an int8 embedding with better-rounded int4 per-layer embeddings changed nothing
measurable ([Embeddings](#embeddings), 2026-11-29); both engines quantize the activations to 8 bits for the int4
weights. The KL divergence between the engines
is not comparable with the noise floor: the median is tiny, and a few positions disagree completely (formatting
tokens rather than the answers: the first answer tokens differ by only 0.027 on average). BF16 instead of FP16 was not
checked for quality (Gemma 4 is trained in BF16).

## Tuning (2026-11-27)

`bench_http.py` generation (256 tokens) and prompt processing (2048 tokens), 1 GiB KV cache:

| Variant | KV tokens | Memory | Generation | Prompt |
|---|---|---|---|---|
| FP16, 6 threads (CPUs 2-7), chunk 2048 | 35246 | 9.1 GiB | 5.2 t/s | 65.5 t/s |
| FP16, 4 threads (CPUs 4-7) | 35246 | - | 4.7 t/s | 53.1 t/s |
| FP16, 8 threads (CPUs 0-7) | 35246 | - | 1.8 t/s | 36.6 t/s |
| **BF16**, 6 threads, chunk 2048 | 35246 | 9.0 GiB | 9.7 t/s | 71.8 t/s |
| BF16, 6 threads, chunk 1024 | 42366 | 8.5-8.9 GiB | 9.7 / 9.7 t/s | 71.9 / 72.3 t/s |
| BF16, 6 threads, chunk 4096 | 26379 | 8.9 GiB | 9.6 t/s | 71.6 t/s |
| BF16, 5 threads (CPUs 3-7), chunk 2048 | 35246 | 8.8 GiB | 10.5 t/s | 67.6 t/s |
| **BF16, 5 threads, chunk 1024 (config.yaml)** | 42366 | 8.9 GiB | **10.6 t/s** | 68.6 t/s |
| BF16, 5 threads, chunk 512 | 47127 | 8.8 GiB | 10.5 t/s | 67.6 t/s |

- **BF16 instead of FP16** nearly doubled the generation speed. KleidiAI's grouped int4 kernel needs BF16 scales
  either way (the QAT model's FP16 scales are rounded to BF16 in both cases).
- **Threads:** only big cores. With the two A520 little cores (all 8), every step waits for them. 5 cores (the X4 and
  four A720s) generated 9 % faster than 6 in two runs each, but processed prompts 5 % slower; generation matters more,
  and it leaves a core for the VR runtime. Why the little cores cannot simply be given less work: see
  [Using the little cores too](#using-the-little-cores-too-2026-11-27).
- **Prefill chunk** (`max-num-batched-tokens`): no speed difference at 2048 tokens, but the sliding-window layers need
  KV cache for a whole chunk. 1024 instead of 512 for long prompts (fewer re-reads of the KV cache, not measured).
- **Context:** 1 GiB of KV cache held 58434 tokens with `max-model-len` 36864 and 60061 with 49152 (E4B shares the KV
  cache of its last 18 layers, and 35 of its 42 layers have a 512-token sliding window). A 47520-token prompt
  worked: 51.5 t/s (15.5 min), then 6.3 t/s generation; the CPU reached 95 °C. A larger KV cache is not
  affordable.
- **MTP** (Google's 0.16 GB drafter `google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant`): rejected at startup,
  "The CPU model runner without Triton does not yet support: speculative decoding".

## Getting it to run (2026-11-27)

**Checkpoint.** Gemma 4 E4B has per-layer embeddings (262144 x 10752, 2.8B parameters) besides its embedding (0.67B)
and 3.9B parameters in its layers. Google's ready-made checkpoints do not fit: `google/gemma-4-E4B-it-qat-w4a16-ct`
keeps both embeddings in BF16 (11.5 GB), and `google/gemma-4-E4B-it-qat-mobile-ct` quantizes the embeddings to
2 bits and all activations to int8 (a phone format). [`../agx_ai/vllm/repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py)
got `--model e4b`: all linear layers (including the per-layer input gates and projections) bit-exact from Google's Q4_0
GGUF, both embeddings and the untied lm_head with round-to-nearest (the GGUF has them in Q6_K), streamed and quantized
in row chunks so that the build fits in 16 GB.

**Kernels.** vLLM's arm64 CPU build has no kernel for int4 weights with 16-bit activations (`cpu_gemm_wna16` is only
compiled for x86, RISC-V and POWER): a W4A16 checkpoint loads and then fails with `no attribute 'cpu_gemm_wna16'`.
The only int4 kernel on Arm is `Dynamic4bitLinearKernel`, which calls PyTorch's `_dyn_quant_matmul_4bit` (KleidiAI's
i8mm kernels, activations quantized to int8 per token on the fly). vLLM selects it for compressed-tensors' W4A8 int
scheme, which stores the int4 values unpacked (one per int8, as `weight`). [`convert_w4a8.py`](../agx_ai/vllm/frame/convert_w4a8.py)
converts the W4A16 checkpoint without changing any value or scale. An int8 lm_head (W8A16) has no kernel on Arm
(`uint8b128` is not supported), so the lm_head is int4.

**Patches** ([`vllm-cpu.patch`](vllm-cpu.patch), applied in the [Dockerfile](Dockerfile)):

1. Quantized embeddings (`CompressedTensorsEmbeddingWNA16Int`) are looked up only with a Triton kernel; the CPU image
   has a Triton placeholder, so the first forward pass failed with `module 'triton' has no attribute
   'next_power_of_2'`. The patch adds a PyTorch gather with the same bit layout (checked against compressed-tensors'
   packing for int4 and int8: identical).
2. `replace_parameter` copies KleidiAI's repacked weights (~0.56 bytes per weight) into the storage of the loaded int8
   values (1 byte per weight), which never shrinks, so that the weights can be reloaded. The weights then took
   3.9 GiB instead of 2.2 GiB, and the server used 9.8 GiB at 8k context. The patch gives the repacked weights a
   storage of their own and frees the retired scales (no in-place reload).

**Memory.** With int8 embeddings (closer to the GGUF's Q6_K), the server needed ~11 GiB while loading and was stopped
at 1.1 GiB available (a watchdog removed the container below 1.5 GiB, to protect SteamVR). With int4 embeddings it
fits. Per process (anonymous memory, 8k context): API server 1.15 GiB, engine core 0.74 GiB, worker 6.9 GiB (the
weights ~4.6 GiB, the 1 GiB KV cache, the runtime).

| Memory variant (8k context, FP16) | `MemAvailable` drop | Generation | Prompt (2048) |
|---|---|---|---|
| Baseline (the patches, 6 threads, chunk 2048) | 9.8 GiB | 5.3 t/s | 66.7 t/s |
| `TCMALLOC_AGGRESSIVE_DECOMMIT=true`, `mm-processor-cache-gb: 0` | 9.1 GiB | 5.2 t/s | 65.5 t/s |
| One process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `distributed-executor-backend: uni`) | 9.3 GiB | 3.9 t/s | 67.9 t/s |
| `enforce-eager` | 9.3 GiB | 3.9 t/s | 54.7 t/s |

The image preloads tcmalloc, which keeps freed memory without `TCMALLOC_AGGRESSIVE_DECOMMIT`.

## Methods (until 2026-12-22)

Test servers with [`../agx_ai/benchmark/vllm/test_server.py`](../agx_ai/benchmark/vllm/test_server.py), which uses
Podman when Docker is not installed, with the stock image and a patched copy of its `vllm` package mounted (copied
out of the image, [vllm-cpu.patch](vllm-cpu.patch) applied, and `_C_cpu_attn_quant.abi3.so` (named
`_C_cpu_attn_fp8` before the int8 cache) from [cpu_attn_quant/build.sh](cpu_attn_quant/build.sh) added):

```sh
GPUS=none CACHE_VOLUME=vllm-frame-cache DOCKER_ARGS="-v $PWD/patched/vllm:/opt/venv/lib/python3.14/site-packages/vllm:ro \
    -e VLLM_CPU_KVCACHE_SPACE=1 -e VLLM_CPU_OMP_THREADS_BIND=3-7 -e TCMALLOC_AGGRESSIVE_DECOMMIT=true" \
    uv run -m agx_ai.benchmark.vllm.test_server docker.io/vllm/vllm-openai-cpu:v0.35.0 config.yaml llama-cpp/llama-cpp.env
```

or with the built image (`podman build -t vllm-frame -f vllm-frame/Dockerfile .` in the root of the repository) and without the mount
(with the GPU: `--device /dev/dri --group-add keep-groups -e VLLM_FRAME_VK=1` in `DOCKER_ARGS`; since 2026-12-02 also
`-e VLLM_CPU_WORKER_IN_ENGINE_CORE=1`, as in [vllm.container](vllm.container)). A watchdog script removed
the test container when `MemAvailable` fell below 1.5 GiB (0.7 GiB in the later tests).
The memory of each process (2026-12-02): `Anonymous` and `Swap` of `/proc/PID/smaps_rollup` for the processes of
`podman top vllm-test hpid`; the API server's Python objects with `tracemalloc` and `gc` (after `gc.unfreeze()`, as
vLLM freezes its heap after startup) through a `sitecustomize.py` mounted into the image, with a stub
`EngineCoreClient` so that no model is loaded. The same variants were compared one after another, with
the CPU below 60 °C before each start. `VLLM_CPU_KVCACHE_SPACE` must be left out, not set empty, for
`kv-cache-memory-bytes` to apply (vLLM parses it as an integer whenever it is set).

The core speeds: `_dyn_quant_matmul_4bit` of a 10240 x 2560 int4 matrix (group size 32, BF16 scales) with one FP32
token, 300 calls, in the image with `taskset`, `OMP_NUM_THREADS` and `GOMP_CPU_AFFINITY`.
