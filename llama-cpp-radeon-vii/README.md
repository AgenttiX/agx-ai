# llama.cpp on the Radeon VII

llama-server for the Radeon VII (gfx906, 16 GB HBM2) on agx-z2e. The image is
`mixa3607/llama.cpp-gfx906:b12230-rocm-10.1` (see [`docker-compose.yml`](docker-compose.yml), where the model is
selected). **Since 2026-12-10, [`../vllm-radeon-vii`](../vllm-radeon-vii/README.md#gemma-4-kernels-mtp-and-131072-tokens-2026-12-10)
is better for Gemma 4 26B-A4B** (131072 tokens of context, chat 177 vs 125 t/s, faster prompts; llama.cpp encodes images
faster). There are four presets, one model at a time, with MTP speculative decoding and q8_0 K and V caches, the
first two entirely on the GPU:

| Preset | Model | Context | Chat generation | Prompt processing |
|---|---|---|---|---|
| [`preset-gemma-4-26b-a4b-qat.ini`](preset-gemma-4-26b-a4b-qat.ini) (default) | Gemma 4 26B-A4B QAT `UD-Q4_K_XL` | 86016 | ~124 t/s, 61-80 t/s at 36-83k tokens of context | ~1190 t/s at 16k, ~740 t/s at 83k |
| [`preset-qwen3.8-27b.ini`](preset-qwen3.8-27b.ini) | Qwen3.8-27B `UD-IQ4_XS` (Unsloth Dynamic 3.1) | 43008 | ~31 t/s, 24-26 t/s at 30-40k tokens of context | ~250 t/s at 16k, ~220 t/s at 41k |
| [`preset-phai-a1-35b-1m.ini`](preset-phai-a1-35b-1m.ini) | [Phai-A1-35B-1M](#phai-a1-35b-1m-2026-11-21) (Qwen3.6-35B-A3B fine-tune) `IQ4_XS` built locally with a grafted MTP head, experts of 12 layers on the CPU | 112640 | ~64 t/s, 60 t/s at 36k, 48 t/s at 100k; edits 76-85 t/s; slows down when the CPU is busy | ~830 t/s at 16k, ~520 t/s at 100k |
| [`preset-phai-a1-35b-1m-262k.ini`](preset-phai-a1-35b-1m-262k.ini) | The same, [experts of 22 layers on the CPU](#262144-tokens-of-context-2026-11-22) | 262144 | ~50 t/s, 51 t/s at 36k, 42 t/s at 100k, 34 t/s at 200k; edits 68 t/s | ~880 t/s at 16k, ~540 t/s at 100k, 300 t/s at 260k |

All use the whole 16 GB (peak ~16210-16290 MiB of 16368 in the benchmarks). See
[the update to b12230 and Dynamic 3.1](#image-update-to-b12230-and-qwen38-27b-dynamic-31-2026-11-12) for the
latest measurements. Both presets take images and videos, with the vision encoder (mmproj) on the CPU, so that it needs no VRAM and no
context: an image takes ~8 s with Gemma and ~14 s with Qwen, a 20-s video ~80-90 s; see
[images and videos](#images-and-videos-2026-10-29). They are faster and fit more context than with
[`../vllm-radeon-vii`](../vllm-radeon-vii/README.md#images-and-videos-2026-10-29).

[Inkling 2 Mini](#inkling-2-mini-2026-11-22) runs from [`docker-compose-inkling.yml`](docker-compose-inkling.yml)
with [`preset-inkling-2-mini.ini`](preset-inkling-2-mini.ini) (`UD-IQ3_XXS` with Unsloth's DSpark drafter, 90112 tokens
of context, 22-29 t/s in chat, 19 t/s at 90k, code edits 41 t/s, prompts 211-136 t/s, images and videos): its image is
llama.cpp b12627 with the drafter of an open pull request, built for gfx906 ([`../llama-cpp-inkling`](../llama-cpp-inkling)).

[DiffusionGemma](#diffusiongemma-2026-11-20) 26B-A4B, Google's block-diffusion model, runs with the server of a
draft llama.cpp pull request from [`docker-compose-diffusiongemma.yml`](docker-compose-diffusiongemma.yml) (`Q4_K_M`,
experts of 10 layers in RAM, q8_0 KV cache, 16384 tokens of context), but at only 17 t/s in chat, 7 times slower than
autoregressive Gemma 4 26B-A4B. vLLM cannot fit it in 16 GB.

The Gemma context is larger than the 77824 of [`../llama-cpp-rtx3070`](../llama-cpp-rtx3070), so that the same agentic
workloads can be split between the two. Qwen3.8-27B is a dense model, so it is 4 times slower than the
mixture-of-experts Gemma; see [Qwen3.8-27B](#qwen38-27b-2026-10-09). This file has the benchmarks behind the
settings. The tools are in [`../agx_ai/benchmark`](../agx_ai/benchmark); the commands are at the end.

## Hardware

| | |
|---|---|
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-43-generic) |
| CPU | AMD Ryzen Threadripper 3970X (32 cores, 64 threads) |
| RAM | 128 GB DDR4-2666 (8 x 16 GB Kingston 9965745-002.A00G unbuffered DIMMs, ECC), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | AMD Radeon VII, used only for this server (the RTX 3090 in the same machine runs [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090)) |
| GPU architecture | GCN 5.1 (Vega 20, gfx906), 60 CUs, PCIe 3.0 x16 |
| VRAM | 16 GB HBM2 (16368 MiB) |

## Context size and ubatch size (2026-09-26)

Radeon VII (16368 MiB, nothing else on it), `mixa3607/llama.cpp-gfx906:v0.3.0-rocm-7.14`,
[`../agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py) (256 generated tokens, MTP on, 2 slots),
prompt = ctx-size - 1500 tokens, peak VRAM from `amd-smi`:

| Setup | Generation | Prompt processing | 2 concurrent | Peak VRAM |
|---|---|---|---|---|
| ub 512, ctx 75000 (previous) | - | OOM crash | - | 16344 MiB at load |
| ub 512, ctx 51200 | 127.6 t/s | 923 t/s (49700) | 98.5 t/s | 15997 MiB |
| ub 1024, ctx 32768 | 126.7 t/s | 1192 t/s (31268) | 109.7 t/s | 15988 MiB |
| ub 1024, ctx 45000 | 128.6 t/s | 1068 t/s (43500) | 108.4 t/s | 16277 MiB |
| ub 1024, ctx 49152 | 126.2 t/s | 1032 t/s (47652) | 104.4 t/s | 16353 MiB |
| ub 1024, ctx 51200 (used until 2026-09-28) | 127.3 t/s | 1011 t/s (49700) | 108.6 t/s | 16356 MiB |
| ub 1024, ctx 53248 / 56000 | - | OOM crash | - | - |

ctx 51200 was also stress-tested with 3 full-context prompts and 2 concurrent 24000-token prompts (peak 16357 MiB).

`llama bench` pp2048 with ub 256/512/1024/1536: 1133/1501/1851/1842 t/s
(at depth 16384: 879/1073/1203/1151 t/s).

## MTP draft length (2026-09-27)

Six real chat prompts (code, explanations, translation, maths) twice each, with the preset's sampling and
512 generated tokens (the `chat` test of `bench_http.py`). The default generation test's repeated-paragraph
prompt at temperature 0 overstates the draft acceptance. Image v0.3.0.

| `spec-draft-n-max` | 1 | **2 (current)** | 3 | 4 |
|---|---|---|---|---|
| Generation | 120.6 t/s | 123.3 t/s | 118.0 t/s | 114.0 t/s |
| Draft acceptance | 0.78 | 0.69 | 0.61 | 0.56 |

The ranking is the same on Vulkan and on the `-mxxm` image.

## Backend and image comparison (2026-09-27)

The current preset with MTP n-max 2. "Chat" is the chat test above; "depth" is Python source code as context followed
by a question, 512 generated tokens (the `depth` test). Generation / prompt processing in t/s:

| Image | Chat | Depth 6.4k | Depth 16k | Depth 36.5k | `llama bench` pp2048 / tg128 |
|---|---|---|---|---|---|
| gfx906 `v0.3.0-rocm-7.14` (previous) | 123.3 | 109.3 / 1412 | 96.8 / 1299 | 86.6 / 1089 | 1848 / 99.5 |
| gfx906 `b10951-rocm-7.14-mxxm` | 125.6 | - | HTTP 500 | - | 1882 / 102.0 |
| **gfx906 `v0.5.0-rocm-7.14` (current)** | see [below](#image-update-to-v050-2026-09-27) | | | | 1763 / 100.8 |
| ggml-org `full-vulkan` b11176 (RADV) | 135.9 | 105.2 / 1143 | 93.0 / 1070 | 77.0 / 865 | 1478 / 106.0 |

- Vulkan is ~10 % faster for short chats but slower from ~6k tokens of context on, and its prompt processing is
  ~20 % slower throughout, so ROCm stays.
- On Vulkan, flash attention is faster (tg128 at depth 16384: 85-89 vs 73 t/s without it), and ub 2048 crashes with
  `vk::DeviceLostError`.
- The `-mxxm` image uses more VRAM (16340 MiB after load) and failed on a 16k prompt at this ctx-size.

## Image update to v0.5.0 (2026-09-27)

Both images with the preset of that time (ctx 51200, ub 1024, no CPU offload), measured back to back with the same `bench_http.py` run (commands
below). Generation in t/s, prompt processing in parentheses; draft acceptance is given for the chat test:

| Test | `v0.3.0-rocm-7.14` | **`v0.5.0-rocm-7.14` (current)** |
|---|---|---|
| Generation, 256 tokens (repeated text, temperature 0) | 127.1 | 138.2 |
| Prompt processing, 49700 tokens (full context) | (1052) | (1030) |
| Chat, 12 requests | 122.7, acceptance 69 % | 129.8, acceptance 70 % |
| Code context of 6432 tokens | 111.2 (1450) | 114.9 (1430) |
| Code context of 16032 tokens | 96.7 (1369) | 101.8 (1348) |
| Code context of 36532 tokens | 86.7 (1132) | 90.6 (1115) |
| 2 concurrent x 24000-token prompts, per request | 108.4-113.7 | 110.4-111.0 |
| Peak VRAM (amd-smi) | 16256 MiB | 16324 MiB |
| VRAM after loading | 15992 MiB | 16080 MiB |
| `llama bench` pp2048 / tg128 | 1848 / 99.5 | 1768 / 101.1 |
| `llama bench` pp2048 / tg128 at depth 16384 | 1197 / 89.0 | 1167 / 90.0 |

v0.5.0 generates 4-6 % faster with MTP at every depth, and its prompt processing is 1-2 % slower. The generation gain
is larger than in `llama bench` (+1-2 %), which has no speculative decoding. v0.5.0 handles the full-context prompt,
but it uses ~70-90 MiB more VRAM, which leaves only 44 MiB free at the peak; if it runs out of memory, lower `ctx-size`.

## Context size 77824 (2026-09-28)

`ctx-size = 77824` needs ~620 MiB more VRAM than 51200 (the KV cache grows by ~240 MiB per 10240 tokens) and does not
load with the previous settings ("failed to create MTP context"). The variants below free memory by quantizing the KV
cache (`cache-type-k`/`cache-type-v = q8_0`), by moving the experts of the first N layers to the CPU (`n-cpu-moe`), or
with a smaller `ubatch-size` (smaller compute buffers). Each was loaded with `llama_cpp/test_server.py`, stress-tested
with one 76324-token prompt, and then measured with the `chat` and `depth` tests. Generation in t/s, prompt processing
in parentheses; the first row is the previous configuration at ctx 51200:

| Variant | Chat | Depth 6.4k | Depth 16k | Depth 36.5k | Depth 70k | Peak VRAM |
|---|---|---|---|---|---|---|
| ctx 51200, ub 1024 (previous) | 129.8 | 114.9 (1430) | 101.8 (1348) | 90.6 (1115) | - | 16324 MiB |
| f16 KV, ub 1024 | - | - | - | - | - | does not load |
| K q8_0, ub 512 | 117.1 | 103.9 (1290) | 93.3 (1214) | 79.8 (1035) | 66.5 (823) | 16225 MiB |
| K q8_0, ub 768 | 117.6 | 106.3 (1368) | 94.7 (1278) | 81.6 (1080) | 66.9 (850) | 16359 MiB |
| V q8_0, ub 512 (used on 2026-09-28) | 121.7 | 106.2 (1282) | 96.2 (1209) | 77.9 (1030) | 68.0 (818) | 16257 MiB |
| K+V q8_0, ub 512 | 112.5 | 98.8 (1268) | 89.3 (1186) | 77.3 (1011) | 65.0 (806) | 16085 MiB |
| K+V q8_0, ub 1024 | crashed during the tests | | | | | 16331 MiB |
| n-cpu-moe 2, ub 1024 | 106.5 | 96.3 (1296) | 90.7 (1236) | 80.1 (1037) | 66.8 (801) | 16135 MiB |
| n-cpu-moe 1, K q8_0, ub 1024 | 110.2 | 95.4 (1364) | 86.2 (1283) | 79.2 (1072) | 62.4 (835) | 16322 MiB |
| n-cpu-moe 1, ub 512 (used on 2026-09-28 night) | 120.6 | 108.6 (1159) | 97.6 (1101) | 85.0 (953) | 72.2 (768) | 16118 MiB |
| n-cpu-moe 1, ub 512, 16 threads | 116.8 | 108.0 (1158) | 95.8 (1100) | 84.6 (953) | 72.0 (768) | 16125 MiB |

- One layer's experts on the CPU with an f16 KV cache generates fastest at every depth from 6.4k on, and it has the
  most headroom of the variants that fit. A q8_0 KV cache costs more the longer the context is (77-80 vs 85 t/s at
  36.5k), as the quantized cache is slower to read in flash attention. The price is ~10 % slower prompt processing
  than with a q8_0 cache at the same ub 512, probably because the CPU layer's expert weights are copied to the GPU for
  every ubatch.
- Compared with ctx 51200, the extra context costs ~4-8 % in generation at the same depths and ~15-20 % in prompt
  processing (ub 512 and the CPU offload).
- Offloading more layers (n-cpu-moe 2) slows short-context generation by ~12 %; halving the CPU threads (default 32)
  does not help.
- Variants with a peak within ~50 MiB of the 16368 MiB total are too close to crashing (K+V q8_0 with ub 1024 did).
- `load-mode = dio` works with `n-cpu-moe` (no mmap warning, unlike mmap on agx-ai).

The production container with n-cpu-moe 1 and ub 512 (image v0.5.0), measured with the full command below: generation
(256 tokens) 121.4 t/s, two 76324-token prompts at 784 t/s, chat 117.0 t/s, depth 6.4k/16k/36.5k/70k
105.9/95.6/85.2/70.9 t/s (prompt 1157/1103/953/768 t/s), peak 16122 MiB, no errors in the log. The chat test
varies by ~±3 % between runs.

## Entirely on the GPU with a q8_0 V cache (2026-09-28)

This computer is also the desktop where the code written by the agents runs, so the CPU is often busy. With
`n-cpu-moe = 1`, the default 32 threads take up to 26 % of the 64 hardware threads during generation (`llama bench`
tg128 at depth 16384, sampled from `/proc/stat`; 3 % with everything on the GPU). The configuration is therefore the
fastest one that runs entirely on the GPU at ctx 77824: a q8_0 V cache with ub 512 (see the table above). Mixed K/V
types run on the GPU too (this build's `FA_QUANTS` lists only equal pairs, but the host CPU stays at ~3 %).

Quality, with [`../agx_ai/benchmark/quality_http.py`](../agx_ai/benchmark/quality_http.py): each configuration on a
fresh test server at ctx 77824 (MTP on, as served), 176 greedy retrieval questions at 9k/33k/61k/76k tokens of
context (32 single lookups and 12 two-step lookups each), compared with the f16 reference:

| Configuration | Correct | Same answer as the reference | Greedy outputs identical (12) | Mean common prefix |
|---|---|---|---|---|
| f16, n-cpu-moe 1, ub 512 (reference) | 146/176 | - | - | - |
| Same, on a new server | 146/176 | 176/176 | 12 | 1.00 |
| Noise: f16, ub 256 | 143/176 | 160/176 | 6 | 0.56 |
| Noise: f16, n-cpu-moe 2 | 144/176 | 167/176 | 0 | 0.09 |
| V q8_0, all on GPU | 146/176 | 169/176 | 0 | 0.08 |
| K q8_0, all on GPU | 144/176 | 167/176 | 0 | 0.08 |
| K+V q8_0, all on GPU | 146/176 | 166/176 | 0 | 0.06 |
| K+V q4_0, all on GPU | 145/176 | 163/176 | 0 | 0.08 |

All single lookups were correct in every configuration; the two-step lookups (thinking off) are hard for the model
(3-6 of 12 per context length) and make up all the differences. None of the quantized caches is worse than the
noise of settings that are lossless in principle, but neither is q4_0, so this test is not sensitive enough to
separate them; see the token-probability comparison below. Greedy outputs diverge after any numerical change
(0 of 12 identical already with n-cpu-moe 2), so they do not measure quality either.

The more sensitive comparison: the same 176 questions with the top-20 token probabilities of every answer token
(`--logprobs`), on test servers without MTP (drafted tokens have no probabilities; this does not change the main
model's distributions), all on the GPU, compared with the f16 cache position by position while the answers agree.
KLD is the KL divergence of the answer-token distributions from the reference; "first token" is the first answer
token, where the model decides what it retrieved; "Δ log p" is the change of the log-probability of the reference's
token:

| Configuration (ctx 77824, ub 512, no MTP) | Correct | Same answer | Mean KLD | 99 % KLD | First token KLD | Top token changed | Mean \|Δ log p\| |
|---|---|---|---|---|---|---|---|
| f16 (reference) | 144/176 | - | - | - | - | - | - |
| Noise: f16, ub 256 | 146/176 | 166/176 | 0.0102 | 0.181 | 0.034 | 10/998 | 0.0200 |
| Noise: f16, ub 1024 | 147/176 | 162/176 | 0.0080 | 0.198 | 0.027 | 14/974 | 0.0184 |
| V q8_0 | 146/176 | 166/176 | 0.0064 | 0.158 | 0.023 | 10/996 | 0.0149 |
| K q8_0 | 144/176 | 169/176 | 0.0057 | 0.103 | 0.021 | 7/1002 | 0.0150 |
| K+V q8_0 | 146/176 | 164/176 | 0.0084 | 0.182 | 0.030 | 12/988 | 0.0178 |
| K+V q4_0 | 145/176 | 164/176 | 0.0216 | 0.597 | 0.084 | 12/974 | 0.0315 |

q8_0 K and V caches, alone or together, change the answer distributions no more than a different ubatch size does
(which is lossless in principle and only reorders floating-point operations): they are within the noise. The q4_0
cache is clearly above it (2-3 times the KLD, 3 times the 99th percentile), which shows that the comparison can detect
a lossy cache; its retrieval accuracy is nevertheless unchanged. The effect of q8_0 on quality is therefore
negligible here.

`llama-perplexity`'s KL divergence ([`../agx_ai/benchmark/llama_cpp/kld.py`](../agx_ai/benchmark/llama_cpp/kld.py)) is not usable
for this model: on raw text (Python source, also wrapped in the chat template) its perplexity is ~290-370, and a
different ubatch size or flash attention off changes 30 % of the top tokens (mean KLD 0.36), the same as a q8_0 cache.
The same happens with the upstream Vulkan build, so it is the model, not the gfx906 build.

The production container with this configuration, measured with the full command below: generation (256 tokens)
144.1 t/s, two 76324-token prompts at 821 t/s, chat 122.8 t/s, depth 6.4k/16k/36.5k/70k 107.7/96.4/78.3/68.1 t/s
(prompt 1282/1208/1029/818 t/s), peak 16266 MiB, no errors in the log. Compared with n-cpu-moe 1 and an f16
cache, generation is about the same up to 16k tokens and 4-8 % slower at 36-70k, and prompt processing is 7-11 %
faster.

### With a busy CPU

`bench_http.py --tests chat depth --repeat 1 --depth 16000 60000` on a test server, once with an idle CPU
and once while `stress-ng --cpu 64 --cpu-method matrixprod` keeps all 64 hardware threads busy (at normal priority,
like a compile or test run of the agents' code). Generation in t/s, prompt processing in parentheses:

| Configuration | CPU | Chat | Depth 16k | Depth 60k |
|---|---|---|---|---|
| ctx 88064, K+V q8_0, all on GPU (current) | idle | 114.0 | 90.8 (1183) | 65.5 (856) |
| | 64 threads busy | 108.6 (-5 %) | 86.8 (1177) (-4 %) | 62.7 (854) (-4 %) |
| ctx 77824, f16, n-cpu-moe 1 | idle | 122.3 | 99.2 (1101) | 76.1 (815) |
| | 64 threads busy | **27.5 (-78 %)** | **26.2 (1080) (-74 %)** | **25.1 (809) (-67 %)** |

With experts on the CPU, generation collapses to a quarter when the CPU is busy: the default 32 threads have to
synchronize for every token and are preempted by the other work. Entirely on the GPU, only the CPU's share of driving
the GPU and sampling slows down (4-5 %). Prompt processing is unaffected in both cases.

## Context size 88064 with q8_0 K and V caches (2026-09-28)

As the q8_0 K cache does not degrade quality either (above), both caches are q8_0 and the context is as large as the
memory allows. Stress test: load, then one prompt of ctx-size - 1500 tokens (MTP on, as served):

| ctx-size | VRAM after loading | Prompt processing | Peak VRAM |
|---|---|---|---|
| 77824 | 15907 MiB | 805 t/s | 16053 MiB |
| 86016 | 16073 MiB | 765 t/s | 16222 MiB |
| **88064** (until 2026-11-12) | 16113 MiB | 756 t/s | 16262 MiB |
| 90112 | 16155 MiB | 747 t/s | 16301 MiB |
| 94208 | 16237 MiB | 730 t/s | 16331 MiB |
| 98304 / 102400 | 16319 / 16323 MiB | crashes | - |

Memory grows by ~20 MiB per 1024 tokens of context, only a little less than the ~24 MiB with f16 caches (at ctx
30720-51200), so most of the growth is not in the K and V caches themselves; a q8_0 cache for the MTP drafter
(`cache-type-k-draft`/`cache-type-v-draft`) does not change it. 88064 keeps the peak of the
previous configuration, whose full benchmark ran without errors; 90112 and 94208 survive the stress prompt but with
less headroom (a configuration that peaked at 16331 MiB in the stress test crashed later in the benchmarks).

The production container with this configuration, measured with the full command below (prompt 86564 tokens and
depth up to 85k): generation (256 tokens) 124.9 t/s, two 86564-token prompts at 759 t/s, chat 112.8 t/s, depth
6.4k/16k/36.5k/70k/85k 100.5/90.0/77.8/66.1/53.8 t/s (prompt 1265/1183/1009/805/737 t/s), peak 16298 MiB, no
errors in the log. Then the retrieval test at 9k/33k/61k/86k tokens of context (MTP on): 144/176 correct, all
single lookups right except 1 at 61k and 2 at 86k (the f16 reference had 32/32 at 76k; the ub 256 noise run 31/32).
Compared with only the V cache at q8_0 and ctx 77824, generation is ~7 % slower up to 16k tokens of context and 0-3 %
slower beyond, and prompt processing 1-2 % slower. If the extra context is not needed, `cache-type-k = f16` with
`ctx-size = 77824` is the faster choice.

## Image update to v0.6.0 (2026-10-09)

Both images with [`preset-gemma-4-26b-a4b-qat.ini`](preset-gemma-4-26b-a4b-qat.ini) (ctx 88064, K+V q8_0, ub 512),
on a test server, measured twice each in alternating order (v0.5.0, v0.6.0, v0.5.0, v0.6.0) with the full command
below. Means of the two runs; generation in t/s, prompt processing in parentheses:

| Test | `v0.5.0-rocm-7.14` | **`v0.6.0-rocm-7.14`** (until 2026-11-12) | Change |
|---|---|---|---|
| Generation, 256 tokens (repeated text, temperature 0) | 119.0 | 124.2 | +4 % |
| Prompt processing, 86564 tokens (full context) | (759) | (761) | 0 % |
| Chat, 12 requests | 110.3, acceptance 68 % | 113.7, acceptance 68 % | +3 % |
| Code context of 6.4k tokens | 97.4 (1262) | 101.1 (1260) | +4 % |
| Code context of 16k tokens | 87.3 (1182) | 90.5 (1180) | +4 % |
| Code context of 36.5k tokens | 75.9 (1006) | 77.9 (1008) | +3 % |
| Code context of 70k tokens | 65.5 (802) | 66.5 (805) | +2 % |
| Code context of 85k tokens | 51.9 (731) | 53.7 (737) | +3 % |
| VRAM after loading / peak (amd-smi) | 16113 / 16298 MiB | 16122 / 16306 MiB | +9 MiB |
| `llama bench` pp2048 / tg128 (K+V q8_0, ub 512) | 1463 / 90.0 | 1463 / 89.6 | 0 % |
| `llama bench` pp2048 / tg128 at depth 16384 | 1051 / 75.3 | 1052 / 76.3 | 0 / +1 % |

v0.6.0 generates 2-4 % faster with MTP at every depth (the two v0.6.0 runs agreed within 1 %, the v0.5.0 runs within
1-3 %), with the same prompt processing and 9 MiB more VRAM. As with v0.5.0, the gain is not visible in `llama bench`,
which has no speculative decoding. During these tests, a benchmark on the RTX 3090 ran at the same time; it uses
other hardware but adds some CPU load.

## Qwen3.8-27B (2026-10-09)

[`preset-qwen3.8-27b.ini`](preset-qwen3.8-27b.ini): Qwen3.8-27B (dense, 64 layers, of which 16 have full attention
with a KV cache and 48 are Gated DeltaNet layers with a fixed-size state; 262144 tokens of trained context), entirely
on the GPU. Image v0.6.0. Like the Gemma preset, it uses the GPU only, so that the CPU stays free for the desktop and
the agents' code (see [Entirely on the GPU](#entirely-on-the-gpu-with-a-q8_0-v-cache-2026-09-28)).

### Quantization of the weights

The `UD-Q4_K_M` of [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090) is 16.5 GB and does not fit. The candidates are
unsloth's smaller quants of the same repository. `llama bench`, K+V q8_0, ub 512; VRAM after loading
the server with K+V q8_0, ub 512, MTP and the vision encoder on the CPU (amd-smi):

| Quant | Size | pp2048 / tg128 | At depth 16384 | VRAM at ctx 16384 / 32768 |
|---|---|---|---|---|
| **`UD-IQ4_XS` (current)** | 13.26 GiB | **267 / 25.5** | **225 / 21.9** | 14683 / 15387 MiB |
| `UD-Q3_K_XL` | 12.23 GiB | 251 / 22.4 | 219 / 19.8 | 13627 / 14331 MiB |
| `UD-IQ3_S` | 11.20 GiB | 239 / 21.0 | 203 / 18.6 | 12573 / 13277 MiB |

The largest quant is also the fastest on gfx906, so the smaller ones would only buy context (each GiB ~24k tokens)
at the price of both quality and speed. `UD-IQ4_XS` it is.

### Memory

At ctx 16384 with the settings of the preset (K+V q8_0, ub 512, MTP, vision encoder on the CPU), the server uses
14683 MiB after loading. Changes from there:

| Change | VRAM |
|---|---|
| Context, per 1024 tokens: K+V f16 / q8_0 / q4_0 | +72 / +44 / +28 MiB |
| K+V f16 / q4_0 instead of q8_0 at ctx 16384 | +452 / -256 MiB |
| Vision encoder (mmproj, BF16) on the GPU (without `no-mmproj-offload`) | +1138 MiB |
| No MTP | -813 MiB |
| ub 256 / 1024 instead of 512 | -116 / +250 MiB |

Prompt processing and generation add ~180 MiB on top of the memory after loading for a full-context prompt, and up to
~300 MiB in the full benchmark.

### MTP draft length

Chat test (12 requests) and the depth test at 16k tokens, K+V q8_0, ctx 32768. Generation in t/s:

| `spec-draft-n-max` | Chat | Draft acceptance (chat) | Depth 16k |
|---|---|---|---|
| no MTP | 25.4 | - | 21.8 |
| 1 | 29.7 | 65 % | 23.0 |
| **2 (current)** | **29.9** | 53 % | **27.3** |
| 3 | 26.2 | 43 % | 24.3 |
| 4 | 24.5 | 37 % | 21.8 |

MTP with 2 drafted tokens is 18 % faster in chat and 25 % faster at 16k tokens of context than no speculative
decoding, for 813 MiB (~18k tokens of context).

### KV cache type

`llama bench` at depth 16384, ub 512, t/s:

| K \ V | f16 | q8_0 | q4_0 |
|---|---|---|---|
| f16 | 229 / **22.9** | 229 / 21.1 | 229 / 20.6 |
| q8_0 | 229 / 21.0 | 229 / **22.2** | 229 / 20.1 |
| q4_0 | 229 / 20.3 | 229 / 20.0 | 229 / **23.1** |

(pp2048 / tg128.) Prompt processing does not depend on the cache type. Equal K and V types generate fastest; mixed
types are 5-13 % slower, so they are not worth it. On the server (ctx 32768, MTP), generation in t/s, prompt
processing in parentheses:

| KV cache | Generation, 256 tokens | Chat | Depth 6.4k | Depth 16k | Depth 30k | Peak VRAM |
|---|---|---|---|---|---|---|
| f16 | ran out of memory during the benchmark | | | | | |
| **q8_0 (current)** | 34.6 | 29.5 | 28.2 (248) | 27.4 (239) | 24.6 (225) | 15673 MiB |
| q4_0 | 31.3 | 30.1 | 28.9 (249) | 26.9 (238) | 25.3 (226) | 15157 MiB |

Quality with [`../agx_ai/benchmark/quality_http.py`](../agx_ai/benchmark/quality_http.py), as for Gemma above:
132 greedy retrieval questions at 9k/17k/29k tokens of context with the top-20 token probabilities, on test
servers without MTP at ctx 30720 (the f16 reference does not fit at a longer one), compared with the f16 cache:

| Configuration | Correct | Same answer | Mean KLD | 99 % KLD | First token KLD | Top token changed | Mean \|Δ log p\| |
|---|---|---|---|---|---|---|---|
| f16, ub 512 (reference) | 124/132 | - | - | - | - | - | - |
| Noise: f16, ub 256 | 124/132 | 132/132 | 0.00016 | 0.005 | 0.0007 | 0/744 | 0.0016 |
| Noise: f16, ub 1024 | 123/132 | 131/132 | 0.00036 | 0.010 | 0.0015 | 1/740 | 0.0025 |
| **K+V q8_0 (current)** | 123/132 | 131/132 | 0.00028 | 0.010 | 0.0012 | 1/740 | 0.0019 |
| K+V q4_0 | 124/132 | 130/132 | 0.00269 | 0.070 | 0.0110 | 2/735 | 0.0081 |

All single lookups were right in every run (96/96). The q8_0 cache is within the noise of a different ubatch size;
q4_0 is 7-17 times above it (q4_0 is above the noise for this model on the RTX 3090 too, see
[`../llama-cpp-rtx3090/README.md`](../llama-cpp-rtx3090/README.md)), although its retrieval accuracy is unchanged.
Qwen3.8's distributions are much more stable than Gemma 4 26B-A4B's (noise KLD 0.0002-0.0004 vs ~0.01).

The cache is therefore q8_0: with it, the context can be ~47k tokens, compared with ~28k with f16. q4_0 would allow
~63k tokens at the same speed, if the small quality loss is acceptable.

### ubatch size

`llama bench` pp2048, K+V q8_0, t/s:

| ub | 128 | 256 | **512 (current)** | 1024 | 2048 |
|---|---|---|---|---|---|
| Depth 0 | 209 | 250 | **267** | 279 | 281 |
| Depth 16384 | 184 | 217 | **229** | 238 | 239 |

1024 is 4 % faster than 512 but needs 250 MiB more, i.e. ~6k tokens less context.

### Vision encoder on the CPU (`no-mmproj-offload`)

The vision encoder takes 1138 MiB on the GPU, i.e. ~26k tokens of context. On the CPU, an image takes a few seconds
longer to process. The `image` test of [`../agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py)
(a 1280x960 PNG, 1261 prompt tokens with the image, mean of 3):

| Vision encoder | Prompt processing incl. the image | Whole request (32 generated tokens) |
|---|---|---|
| GPU (ctx 16384) | 6.7 s | 8.0 s |
| **CPU (current)** | 11.0 s | 12.4 s |

So the CPU costs ~4 s per image (with the CPU otherwise idle), which is worth the 26k tokens of context here.

### Context size

Stress test: load, then one prompt of ctx-size - 1500 tokens (MTP on, as served), peak from amd-smi:

| ctx-size | VRAM after loading | Prompt processing | Peak VRAM |
|---|---|---|---|
| 45056 | 15915 MiB | 213 t/s | 16095 MiB |
| **47104** (until 2026-11-12) | 16003 MiB | 211 t/s | 16183 MiB |
| 49152 | 16091 MiB | 209 t/s | 16272 MiB |

In the full benchmark (below), ctx 49152 peaked at 16346 MiB, only 22 MiB below the total, so the context is
47104, whose full benchmark peaked at 16298 MiB, the same as the Gemma preset. Both ran without errors.

The production configuration on a test server, measured with the full command below (prompt 45604 tokens, depth up to
43k):

| Test | Result |
|---|---|
| Generation, 256 tokens (repeated text, temperature 0) | 34.7 t/s, draft acceptance 71 % |
| Prompt processing, 45604 tokens (full context) | 211 t/s |
| Chat, 12 requests | 29.9 t/s (25.5-35.1), draft acceptance 53 % |
| Code context of 6.4k / 16k / 30k / 43k tokens | 28.1 / 27.3 / 24.3 / 24.5 t/s (prompt 249 / 240 / 225 / 212 t/s) |
| Image, 1280x960 | 11.2 s prompt processing |
| Peak VRAM | 16298 MiB |

For comparison, the same model in `UD-Q4_K_M` on the RTX 3090 of [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090)
generates ~49 t/s in the chat test and processes prompts at ~1100 t/s.

## Images and videos (2026-10-29)

Both presets load the vision encoder of their GGUF repository (`mmproj-BF16.gguf`, downloaded with the model by `hf`) and keep it on
the CPU (`no-mmproj-offload`). llama.cpp caps Gemma's images at 512 tokens (ubatch-size 512: the image tokens need
non-causal attention in one batch) instead of 1120. Tested with the generated media of
[`../vllm-radeon-vii`](../vllm-radeon-vii/README.md#images-and-videos-2026-10-29) (greedy, without thinking, all answers
correct), as served, VRAM peaks from the amdgpu sysfs counter:

| Preset | Input | Prompt tokens | Time of the request | VRAM peak |
|---|---|---|---|---|
| Gemma | 1280x960 image with text and three shapes | 525 | 8.3 s (again: 1.0 s, from the prompt cache) | 16227 MiB |
| Gemma | 16 1280x960 images, each with its number | 7968 | 98 s | 16227 MiB |
| Gemma | 20-s 640x360 video (a red square moving to the right, "ALPHA" and then "OMEGA") | 8537 | 91 s | 16227 MiB |
| Gemma | 85k tokens of code and the image | 85517 | 123 s | 16227 MiB |
| Qwen | the image | 1229 | 13.7 s | 16149 MiB |
| Qwen | 16 images | 19262 | 166 s | 16149 MiB |
| Qwen | the video | 9172 | 78 s | 16149 MiB |
| Qwen | 44.5k tokens of code and the image | 45722 | 223 s | 16194 MiB |

The peaks are below those of the text-only stress tests (16262 and 16298 MiB), so the contexts stay as they are.
Videos are sent as `video_url` parts like with vLLM. Compared with vLLM on the same GPU, whose vision towers also run
on the CPU: Gemma takes about as long per image (vLLM: 8 s for 297 tokens) and 7 times as long for the video, but vLLM
takes at most 6 frames of a video; Qwen takes half the time per image (vLLM: 32 s) and fits 1.4 times the context.

## Image update to b12230 and Qwen3.8-27B Dynamic 3.1 (2026-11-12)

### Image

The presets of that time (Gemma ctx 88064, Qwen ctx 47104 with the Dynamic 3.0 file), on test servers with the full
benchmark commands below. Generation in t/s, prompt processing in parentheses:

| Test (Gemma 4 26B-A4B) | `v0.6.0-rocm-7.14` | `v0.9.0-rocm-10.1` | **`b12230-rocm-10.1` (current)** |
|---|---|---|---|
| Generation, 256 tokens (repeated text) | 126.1 | 137.3 | 142.3 |
| Prompt processing, 86564 tokens | (758) | (595) | (748) |
| Chat, 12 requests | 115.0, acceptance 68 % | 123.6, acceptance 71 % | 124.7, acceptance 71 % |
| Code context of 6.4k tokens | 101.1 (1261) | 105.1 (758) | 106.5 (1281) |
| Code context of 16k tokens | 91.0 (1178) | 93.9 (709) | 95.0 (1190) |
| Code context of 36.5k tokens | 77.8 (1006) | 80.0 (639) | 79.5 (1008) |
| Code context of 70k tokens | 66.6 (803) | 65.5 (550) | 65.5 (801) |
| Code context of 85k tokens | 54.6 (736) | 57.1 (516) | 57.6 (733) |
| Image, 1280x960 | 6.8 s | 6.9 s | 6.8 s |
| Peak VRAM | 16305 MiB | 16330 MiB | 16331 MiB |

| Test (Qwen3.8-27B, Dynamic 3.0) | `v0.6.0-rocm-7.14` | `v0.9.0-rocm-10.1` |
|---|---|---|
| Chat, 12 requests | 29.9 | 30.6 |
| Code context of 6.4k / 16k / 30k / 43k tokens | 28.7 / 27.3 / 24.7 / 24.5 (248 / 241 / 226 / 213) | 29.5 / 27.7 / 25.5 / 24.5 (257 / 249 / 233 / 219) |
| Peak VRAM | 16297 MiB | 16314 MiB |

v0.9.0 generates 2-7 % faster but processes Gemma's prompts 25-40 % slower. `llama bench` (K+V q8_0, ub 512, t/s)
places the regression in llama.cpp, not ROCm:

| Image | llama.cpp | pp2048 | tg128 |
|---|---|---|---|
| `v0.6.0-rocm-7.14` | v0.6.0 | 1461 | 89.7 |
| `v0.7.0-rocm-7.14` | v0.7.0 | 1461 | 87.8 |
| `v0.7.0-rocm-10.1` | v0.7.0 | 1440 | 85.4 |
| `v0.8.0-rocm-10.1` | v0.8.0 | 838 | 90.4 |
| `v0.9.0-rocm-10.1` | v0.9.0 | 840 | 91.5 |
| **`b12230-rocm-10.1` (current)** | 120 commits after v0.9.0 | **1445** | **92.9** |

`ROCBLAS_USE_HIPBLASLT=0/1` and `GGML_CUDA_DISABLE_GRAPHS=1` did not help v0.9.0 (837-838 t/s); ub 1024 reached 1219 t/s
but does not fit the context. The dense Qwen3.8-27B is not affected (+3 % in pp on v0.9.0). The fix is probably
llama.cpp #31679 ("use highest compiled arch in get_mmvq_mmid_max_batch"), which is in b12230 but not in v0.9.0.

b12230 has v0.6.0's prompt speed and 4-9 % faster generation with MTP (chat +8 %), but needs ~25 MiB more VRAM. With
~21 MiB per 1024 tokens, the Gemma context is now 86016 (2048 less).

### Qwen3.8-27B Dynamic 3.1

Unsloth re-uploaded `UD-IQ4_XS` as Dynamic 3.1 on 2026-11-11 (14352911264 bytes, +95 MiB). Same speed as the Dynamic 3.0
file (b12230, ctx 44032: chat 30.6 t/s, prompt 220-259 t/s). Quality as in [KV cache type](#kv-cache-type): retrieval
at 9k/17k/29k tokens, ctx 30720, no MTP, b12230, compared with the Dynamic 3.0 file:

| Configuration | Correct | Same answer | Mean KLD | 99 % KLD | First token KLD | Top token changed | Mean \|Δ log p\| |
|---|---|---|---|---|---|---|---|
| Dynamic 3.0, ub 512 (reference) | 123/132 | - | - | - | - | - | - |
| Noise: Dynamic 3.0, ub 256 | 124/132 | 130/132 | 0.00015 | 0.0033 | 0.0008 | 2/735 | 0.0014 |
| **Dynamic 3.1 (current)** | 124/132 | 131/132 | 0.0048 | 0.130 | 0.0233 | 1/738 | 0.0069 |

The retrieval accuracy is the same. The KLD is 30 times the noise floor, i.e. the weights differ (as with `UD-Q4_K_M` on
the RTX 3090), but this cannot tell which file is closer to the original BF16 model. The new file was adopted, like on
the RTX 3090.

### Context size

Peak VRAM with prompts of ctx-size - 1500 tokens (b12230; probe = load and one such prompt, full = the full benchmark):

| Preset | ctx-size | Peak, probe | Peak, full benchmark |
|---|---|---|---|
| Gemma | 83968 | 16213 MiB | - |
| Gemma | **86016 (current)** | 16255 MiB | **16291 MiB** |
| Gemma | 88064 | - | 16331 MiB |
| Qwen Dynamic 3.1 | 41984 | 16117 MiB | - |
| Qwen Dynamic 3.1 | **43008 (current)** | 16163 MiB | **16284 MiB** |
| Qwen Dynamic 3.1 | 44032 | - | 16325 MiB |

The production presets on test servers, with the full commands below (prompts and the last depth adjusted to the
contexts):

| Test | Gemma, ctx 86016 | Qwen3.8-27B Dynamic 3.1, ctx 43008 |
|---|---|---|
| Generation, 256 tokens (repeated text) | 141.8 t/s, acceptance 87 % | 35.3 t/s, acceptance 71 % |
| Prompt processing (ctx - 1500 tokens) | 756 t/s | 221 t/s |
| Chat, 12 requests | 123.7 t/s, acceptance 71 % | 30.6 t/s, acceptance 55 % |
| Code context of 6.4k tokens | 106.3 (1280) | 29.1 (259) |
| Code context of 16k tokens | 93.8 (1189) | 27.3 (250) |
| Code context of 30k / 36.5k tokens | 79.6 (1008) at 36.5k | 26.0 (233) at 30k |
| Code context of 70k tokens | 65.8 (801) | - |
| Code context of 83k / 39.5k tokens | 61.1 (742) at 83k | 24.0 (222) at 39.5k |
| Image, 1280x960 | 7.0 s | 10.6 s |
| Peak VRAM | 16291 MiB | 16284 MiB |

No errors in the logs.

## DiffusionGemma (2026-11-20)

[DiffusionGemma 26B-A4B](https://huggingface.co/google/diffusiongemma-26B-A4B-it) is Google's block-diffusion
variant of Gemma 4 26B-A4B: it fills a canvas of 256 tokens at once and refines it over up to 48 denoising steps, each
a forward pass over the whole canvas. It is not in upstream llama.cpp, so
[`docker-compose-diffusiongemma.yml`](docker-compose-diffusiongemma.yml) runs `llama-diffusion-gemma-server` of the
draft pull request [ggml-org/llama.cpp#24427](https://github.com/ggml-org/llama.cpp/pull/24427), built for gfx906 with
the ROCm 10.1 of the image above by [`../llama-cpp-diffusion-gemma`](../llama-cpp-diffusion-gemma/README.md) (one
slot, an OpenAI-compatible API). Its GPU sampling and device denoising loop work with HIP.

The smallest GGUF is Unsloth's `Q4_K_M` (15.6 GiB), and the server also puts an F16 copy of the embedding on the GPU
(1.4 GiB) for the self-conditioning. Its KV cache is full-size in all 30 layers (~1 GiB per 8192 tokens with q8_0). The
pull request's server ignored `--n-cpu-moe` and the KV cache types; the patch of the image passes them on. With them,
the experts of the first layers stay in RAM. The cost per denoising step, from two chat requests each (one and two
blocks), all with a q8_0 KV cache:

| Experts in RAM (`n-cpu-moe`) | Context | Time per step | VRAM |
|---|---|---|---|
| 6 | 4096 | 542-566 ms | 15474 MB |
| 8 | 8192 | 569-600 ms | 15092 MB |
| **10 (current)** | **16384** | 643-672 ms | 15130 MB |
| 12 | 8192 | 663-694 ms | 13156 MB |
| 12 | 24576 | 733 ms | 15167 MB |
| 14 | 32768 | 702-739 ms | 15291 MB |

These probes ran while a CUDA build used all the CPU cores, which slows the experts in RAM down, so the cost of
`n-cpu-moe` is probably overstated (roughly 4 % per layer here). A larger context costs ~4 % per 8192 tokens.
`--diffusion-cuda-mmq-max-x 64` made no difference. 10 layers and 16384 tokens of context are a compromise; with
`n-cpu-moe` 14, 32768 tokens fit at a ~10 % slower step. The experts of 10 layers take ~4.4 GB of RAM (estimated from
the tensor sizes).

`bench_http.py --tests prompt chat depth --depth 6400 14000 --prompt-tokens 8192` with the CPU idle (the raw-completion
`generation` test does not work with this model). "Generation" is the answer tokens over the denoising time, "end to
end" over the wall time of the request, prompt processing included:

| Test | DiffusionGemma, `n-cpu-moe` 10, q8_0 KV, 16384 context |
|---|---|
| Prompt processing, 8192 tokens | 409 t/s |
| Chat, 18 requests up to 512 tokens | 16.9 t/s (13.2-20.4), end to end 16.7 t/s |
| 6.4k-token code context | 14.0 t/s, end to end 9.6 t/s (prompt 390 t/s) |
| 14k-token code context | 10.8 t/s, end to end 5.8 t/s (prompt 353 t/s) |
| Peak VRAM | 15798 MiB of 16368 |

Autoregressive Gemma 4 26B-A4B ([`preset-gemma-4-26b-a4b-qat.ini`](preset-gemma-4-26b-a4b-qat.ini)) is 7 times as fast
in chat (~124 t/s), processes prompts ~3 times as fast and fits 5 times the context, all on the GPU. Each denoising
step of 256 tokens takes ~0.6 s on this GPU, as long as processing ~250 tokens of a prompt, and a block needs 10-35
steps: the Radeon VII has too little compute for block diffusion to pay off. On the RTX 3090, the same server takes
~0.12 s per step (106 t/s in chat), and vLLM is faster still
([`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#diffusiongemma)).

## Phai-A1-35B-1M (2026-11-21)

[Phai-A1-35B-1M](https://huggingface.co/PhaiModelLab/Phai-A1-35B-1M) is a coding and agent fine-tune of
Qwen3.6-35B-A3B with 1M tokens of context. Its GGUF with a grafted MTP head is built locally, see
[`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#phai-a1-35b-1m), which also has the measurements of the KV cache
type (q8_0 is marginally above the noise floor) and the quality of the quants. The image is the same
`mixa3607/llama.cpp-gfx906:b12230-rocm-10.1`.

`IQ4_XS` (17.85 GiB) does not fit in the 16 GB, and `IQ3_XXS` (13.1 GiB) does, but it is clearly lossy (148 instead
of 154 of 176 retrieval answers right, mean KLD 0.068 against `IQ4_XS`, 19 times the noise floor). `llama bench`
(q8_0 K and V):

| Configuration | pp2048 / tg64 at depth 0 | at depth 16384 |
|---|---|---|
| `IQ3_XXS`, all on the GPU, ub 512 | 1073 / 70.5 t/s | 840 / 58.7 t/s |
| `IQ3_XXS`, all on the GPU, ub 1024 | 1415 / 70.6 t/s | 1043 / 58.8 t/s |
| `IQ4_XS`, experts of 12 layers on the CPU, ub 1024 | 968 / 61.6 t/s | 784 / 52.5 t/s |

With 12 layers of experts on the CPU (400 MiB each, ~4.8 GiB of RAM with `load-mode = none`), `IQ4_XS` needs as much VRAM as `IQ3_XXS` entirely on the GPU
(peak 15354 vs 15325 MiB at 65536 tokens of context, ub 1024, vision encoder on the CPU), so both fit the same
context. With MTP (2 drafts), `bench_http.py --tests chat depth`:

| Configuration | Chat | Depth 6.4k | Depth 36.5k | Chat with all 64 threads busy |
|---|---|---|---|---|
| `IQ3_XXS`, all on the GPU, no MTP | 68.2 t/s | 62.6 t/s (1293) | 48.4 t/s (1035) | |
| `IQ3_XXS`, all on the GPU, MTP 2 | 71.9 t/s | 78.9 t/s (1230) | 76.1 t/s (963) | 71.0 t/s |
| `IQ3_XXS`, all on the GPU, MTP 3 | 67.1 t/s | 76.4 t/s (1234) | 78.6 t/s (967) | |
| **`IQ4_XS`, 12 layers on the CPU, MTP 2** | 64.6 t/s | 63.5 t/s (830) | 60.7 t/s (728) | 27.0 t/s (median 12) |

(Prompt processing in parentheses.) `IQ4_XS` is 10-20 % slower and processes prompts ~25 % slower, and it depends on
the CPU: with 64 busy loops running, its chats dropped to 27 t/s (4-68 t/s), whereas `IQ3_XXS` kept 71 t/s. The
preset nevertheless uses `IQ4_XS` for its clearly better output; the `IQ3_XXS` file is a commented-out line in the
preset for when the CPU is needed for other work. Threads for the experts on the CPU (chat / depth 6.4k): 8: 60.7 /
60.4, 16: 63.8 / 62.8, 32 (the default): 64.7 / 63.7 t/s, so the preset uses 16.

Context: peak 15354 MiB at 65536 tokens and 16341 MiB at 116736 (too close to the 16368 MiB); 112640 peaked at
16212 MiB. Results of the preset (`--tests generation prompt chat depth edit image --repeat 2`, with ctx 116736;
the full-context prompt and the chat with 112640):

| Test | Result |
|---|---|
| Chat, 12 requests | 63.5 t/s (60.8-66.9), draft acceptance 56 % |
| Depth 6.4k / 16k / 36.5k / 60k / 100k | 62.8 / 63.7 / 60.1 / 54.6 / 48.0 t/s; prompt 829 / 829 / 727 / 633 / 517 t/s |
| Edit after 2.3k / 34k tokens | 84.8 / 75.7 t/s, acceptance 99 % |
| Full-context prompt (111140 tokens) | 498 t/s |
| Image 1280x960, prompt processing | 10.3 s (vision encoder on the CPU) |
| Peak VRAM | 16212 MiB of 16368 (ctx 112640) |

vLLM runs this model on the Radeon VII only with 7.2 GiB of its 4-bit experts read from RAM over PCIe 3.0 (UVA), and
is clearly slower than llama.cpp, which computes the experts in RAM on the CPU: chat 36 vs 50 t/s with 262144 tokens
of context, prompts 2.8-3.6 times as slow (see
[`../vllm-radeon-vii`](../vllm-radeon-vii/README.md#phai-a1-35b-1m-2026-11-22)).

### 262144 tokens of context (2026-11-22)

[`preset-phai-a1-35b-1m-262k.ini`](preset-phai-a1-35b-1m-262k.ini) keeps the experts of 22 instead of 12 layers in
RAM (~8.6 GiB of RAM). Each layer frees ~400 MiB of VRAM, i.e. ~19k tokens of q8_0 context. With 20 layers and
ubatch 1024, the 260k-token prompt did not finish within the benchmark's timeout (> 15 min), since prompt processing
copies the experts in RAM to the GPU over PCIe 3.0 for every ubatch; 22 layers with ubatch 2048 fit (peak 16144-16201
MiB of 16368) and process the full context at 300 t/s (14.5 min). Variants (chat / depth 6.4k / depth 36.5k / edit,
t/s):

| Variant | Chat | Depth 6.4k | Depth 36.5k | Edit |
|---|---|---|---|---|
| **16 threads, MTP 2** | 49.0 | 53.4 | 48.0 | 67.2 |
| 8 threads | 45.2 | 45.6 | 48.3 | 64.2 |
| 32 threads (the default) | 50.6 | 50.0 | 51.2 | 67.8 |
| MTP 1 | 49.5 | 47.9 | 36.7 | 56.0 |
| MTP 3 (+62 MiB of VRAM) | 48.2 | 50.8 | 50.8 | 73.1 |

32 threads are within the noise of 16, so the preset uses 16 to leave half of the CPU free. MTP 3 would edit 9 %
faster, but its 62 MiB more would leave too little margin at the full context. Results of the preset:

| Test | Result |
|---|---|
| Generation, 256 tokens | 54.2 t/s, draft acceptance 61 % |
| Chat, 6 requests | 49.8 t/s (40.5-57.7), draft acceptance 59 % |
| Depth 6.4k / 16k / 36.5k / 60k / 100k / 200k | 53.3 / 50.3 / 50.9 / 47.2 / 42.1 / 33.6 t/s; prompt 838 / 884 / 767 / 659 / 535 / 362 t/s |
| Edit after 2.3k tokens | 67.6 t/s, acceptance 99.6 % |
| Full-context prompt (260644 tokens) | 302 t/s |
| Image 1280x960, prompt processing | 10.5 s (vision encoder on the CPU) |
| Peak VRAM | 16201 MiB of 16368 |

Compared with the 112640-token preset, chats are ~22 % slower, generation at 100k tokens 12 % slower and prompt
processing about as fast at 16k and 100k tokens. Use the 262k preset only when the longer context is needed.


## Inkling 2 Mini (2026-11-22)

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (see
[`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#inkling-2-mini)) runs from
[`docker-compose-inkling.yml`](docker-compose-inkling.yml) with [`preset-inkling-2-mini.ini`](preset-inkling-2-mini.ini):
Unsloth's `UD-IQ3_XXS` (10.9 GiB) entirely on the GPU, Unsloth's DSpark drafter, the vision encoder on the CPU and
90112 tokens of context. The ROCm image of this directory (mixa3607's b12230) predates the model, so the image is
llama.cpp b12627 with the DSpark drafter of an open pull request, built for gfx906 in mixa3607's ROCm image
([`../llama-cpp-inkling/Dockerfile.gfx906`](../llama-cpp-inkling/Dockerfile.gfx906)). vLLM cannot run the model on
this GPU ([`../vllm-inkling`](../vllm-inkling/README.md#radeon-vii)).

Backend (32768 tokens of context, `bench_http.py`, chat / depth 6.4k, t/s; prompt processing at 6.4k):

| Backend | ubatch | Chat | Depth 6.4k | Prompt |
|---|---|---|---|---|
| Vulkan (upstream `server-vulkan-b12627`) | 64 | 15.3 | 15.0 | 102 t/s |
| Vulkan | 512 | 15.2 | 15.0 | 203 t/s |
| **ROCm (b12627 built for gfx906)** | 64 | 26.1 | 24.9 | 216 t/s |
| ROCm | 512 | 26.1 | 24.8 | 353 t/s |

ROCm generates 1.7 times as fast as Vulkan. The ubatch is 64 for the context, as on the RTX 3090 (the
relative-position bias grows with context x ubatch). DSpark drafter (ROCm, chat / depth 6.4k / edit, t/s):

| Drafts | Chat | Depth 6.4k | Edit | VRAM |
|---|---|---|---|---|
| none | 26.1 | 24.9 | | 12407 MiB |
| **2** | 29.3 | 32.1 | 41.4 | 13078 MiB |
| 3 | 27.5 | 29.2 | 44.4 | 13044 MiB |

Context: 131072 tokens crashed the server during a full-context prompt (16068 MiB already after loading), 98304
peaked at 16358 MiB of 16368, too close; 90112 peaks at 15975 MiB (a 88612-token prompt at 138 t/s). Results with 98304 tokens of context (the speeds apply to the
preset):

| Test | Result |
|---|---|
| Generation, 256 tokens | 35.3 t/s, acceptance 62 % |
| Chat, 6 requests | 22.5 t/s (17.1-34.2), acceptance 44 % |
| Depth 6.4k / 36.5k / 90k | 27.8 / 26.5 / 18.8 t/s; prompt 211 / 177 / 136 t/s |
| Edit after 2.8k tokens | 41.3 t/s, acceptance 93 % |
| Full-context prompt (96804 tokens) | 133 t/s (12 min) |
| Image 1280x960 (794 tokens), vision encoder on the CPU | 5.9 s |
| Video, 20 s 640x360 (11679 tokens), 90112-token preset | 109 s, correct |

`UD-IQ3_XXS` is a 3-bit quant of a model whose loop reuses its middle layers three times; a 4-bit quant would need
the experts of some layers in RAM, which the loop would read three times per token. On the RTX 3090, the model runs
2.3 times as fast with `UD-Q4_K_XL` and more context.

## Commands

```sh
cd ../benchmark
# Serving speed: generation, two full-context prompts (ctx-size - 1500), chat, depth
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9932 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth --prompt-tokens 86564 --repeat 2 --depth 6400 16000 36500 70000 85000 --label "..."
# The same for Qwen3.8 (preset-qwen3.8-27b.ini), with the image test
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9932 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth image --prompt-tokens 45604 --repeat 2 --depth 6400 16000 30000 43000 --label "..."
# Output quality compared with a reference run (on a test server; see ../agx_ai/benchmark/README.md)
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9933 --env-file ../llama-cpp/llama-cpp.env --label "..." \
    --reference "Radeon VII ctx 77824 f16 KV, n-cpu-moe 1, ub 512 (reference)"
# Raw model speed in the running container
uv run -m agx_ai.benchmark.llama_cpp.bench_container --container llama-cpp-radeon-vii --url http://localhost:9932 \
    --env-file ../llama-cpp/llama-cpp.env --label "..." -- -ngl 999 -ncmoe 1 -fa 1 -ub 512 -p 2048 -n 128 -d 0,16384 -r 3
# Raw model speed with another image or backend
uv run -m agx_ai.benchmark.llama_cpp.bench_container --url http://localhost:9932 --env-file ../llama-cpp/llama-cpp.env \
    --image ghcr.io/ggml-org/llama.cpp:full-vulkan --label "..." -- -ngl 999 -ncmoe 1 -fa 1 -ub 512 -p 2048 -n 128 -d 0,16384
# Serving speed with another image or a preset variant (stop the production container first)
docker compose -f ../llama-cpp-radeon-vii/docker-compose.yml stop
# (for a preset variant, edit a copy of the preset and pass it instead)
uv run -m agx_ai.benchmark.llama_cpp.test_server ghcr.io/ggml-org/llama.cpp:full-vulkan ../llama-cpp-radeon-vii/preset-gemma-4-26b-a4b-qat.ini \
    ../llama-cpp/config.ini ../llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests chat depth --repeat 2 --depth 6400 16000 36500 70000 --label "..."
docker rm -f llama-test && docker compose -f ../llama-cpp-radeon-vii/docker-compose.yml start
```
