# llama.cpp on RTX 3090

llama-server on the RTX 3090 of agx-z2e, Mika's desktop computer. The Radeon VII in the same computer runs its own
server, see [`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii).

[`docker-compose.yml`](docker-compose.yml) runs `ghcr.io/ggml-org/llama.cpp:server-cuda13-b12973` (pinned; the first
build with Qwen4 support, see [Qwen4-35B-A3B](#qwen4-35b-a3b); b12242 until 2026-12-05, b10689 until 2026-11-11, see
[Build b12242](#build-b12242)) on port 9931 as a router with one of the presets below, which is
selected by commenting the volume lines in or out. It uses the
shared server-wide settings of [`../llama-cpp/config.ini`](../llama-cpp/config.ini) (one model loaded at a time) and
the API key of `../llama-cpp/llama-cpp.env` (see [`../llama-cpp`](../llama-cpp/README.md)).
The presets other than Qwen4 were measured on b12242 (or earlier) and have not been re-checked on b12973: a build
update can shift the compute buffers, so their tight contexts may need a re-check.

**For both Gemma 4 models, vLLM is better since 2026-12-10** ([`../vllm-rtx3090`](../vllm-rtx3090/README.md#gemma-4-with-vllm-v0350-2026-12-10)):
31B with 76800 tokens of context, chat 114-135 vs 73 t/s and code edits 181 vs 96 t/s on the same day, 26B-A4B with 262144
tokens and 350 t/s in chat. llama.cpp also takes images and starts faster.

All models except Qwen3.8-Flash-Next and Qwen4-35B-A3B run entirely on the GPU with flash attention and MTP speculative
decoding. Qwen3.8-Flash-Next has most of its experts in RAM (see [Qwen3.8-Flash-Next](#qwen38-flash-next)), and
Qwen4-35B-A3B all of them, with the most used ones in a GPU cache (see [Qwen4-35B-A3B](#qwen4-35b-a3b)). The context of each
one is as large as possible while llama-server stays at ~21 GiB of VRAM (peak 21520-21660 MiB in the benchmarks with
full-context prompts), so that ≥1 GiB of the 24 GiB stays free with the desktop session using ~1.9 GiB.

| Preset | Model | KV cache | Context | Chat generation | Prompt processing |
|---|---|---|---|---|---|
| [`preset-qwen3.8-27b.ini`](preset-qwen3.8-27b.ini) | Qwen3.8-27B `UD-Q4_K_M` ([Unsloth Dynamic 3.1](#unsloth-dynamic-31)) | q8_0 | 100352 | 50 t/s, 34 t/s at 60k, 28 t/s at 98k | 1190 t/s at 16k, 890 t/s at 99k |
| [`preset-qwen3.8-27b-uncensored.ini`](preset-qwen3.8-27b-uncensored.ini) | Qwen3.8-27B Uncensored `IQ4_XS` | q8_0 | 118784 | 55 t/s, 38 t/s at 60k, 26 t/s at 116k | 1190 t/s at 16k, 750 t/s at 116k |
| [`preset-gemma-4-26b-a4b-qat.ini`](preset-gemma-4-26b-a4b-qat.ini) | Gemma 4 26B-A4B QAT `UD-Q4_K_XL`, 2 slots | f16 | 159744 | 216 t/s, 148 t/s at 70k, 104 t/s at 163k | 4450 t/s at 16k, 2000 t/s at 163k |
| [`preset-gemma-4-31b-qat.ini`](preset-gemma-4-31b-qat.ini) | Gemma 4 31B QAT `UD-Q4_K_XL` | q8_0 | 60416 | 77 t/s, 48 t/s at 59k | 1020 t/s at 16k, 750 t/s at 59k |
| [`preset-gemma-4-31b-qat-uncensored.ini`](preset-gemma-4-31b-qat-uncensored.ini) | Gemma 4 31B QAT Uncensored `Q4_K_M` | q8_0 | 37888 | 51 t/s, 40 t/s at 36k | 920 t/s at 16k, 790 t/s at 36k |
| [`preset-qwen3.8-flash-next.ini`](preset-qwen3.8-flash-next.ini) | Qwen3.8-Flash-Next GSQ-RCO `IQ3_S` (better than [Unsloth Dynamic 3.1](#unsloth-dynamic-31) `UD-Q3_K_XL`), experts of 42 layers on the CPU, no MTP | q8_0 | 262144 | 31 t/s, 28 t/s at 36k, 23 t/s at 100k | 790 t/s at 16-100k, 940 t/s at 260k |
| [`preset-terminal-rsi-27b.ini`](preset-terminal-rsi-27b.ini) | [Terminal-RSI-27B](#terminal-rsi-27b) bartowski `Q4_K_M`, vision encoder on the CPU, MTP 4 | q8_0 | 98304 | 63 t/s, 58 t/s at 60k, 45 t/s at 96k; edits 76-88 t/s | 1310 t/s at 6.4k, 910 t/s at 96k |
| [`preset-phai-a1-35b-1m.ini`](preset-phai-a1-35b-1m.ini) | [Phai-A1-35B-1M](#phai-a1-35b-1m) (Qwen3.6-35B-A3B fine-tune) `IQ4_XS` built locally with a grafted MTP head, vision encoder on the CPU, MTP 3 | q8_0 | 151552 | 184 t/s, 156 t/s at 36.5k, 111 t/s at 100k; edits 219-263 t/s | 5210 t/s at 6.4k, 2740 t/s at 150k |
| [`preset-phai-a1-35b-1m-262k.ini`](preset-phai-a1-35b-1m-262k.ini) | [Phai-A1-35B-1M](#262144-tokens-of-context-2026-11-22) with 262144 tokens: the same GGUF, experts of 6 layers on the CPU, MTP 3 | q8_0 | 262144 | 114 t/s, 111 t/s at 36.5k, 81 t/s at 100k, 66 t/s at 200k; edits 184 t/s | 3270 t/s at 6.4k, 1650 t/s at 260k |
| [`preset-qwen4-35b-a3b.ini`](preset-qwen4-35b-a3b.ini) (default) | [Qwen4-35B-A3B](#qwen4-35b-a3b) `UD-Q4_K_XL` (Unsloth), all experts in RAM with a 9700 MiB MoE cache on the GPU (`moe-cache-mib`), MTP 3 with the updated MTP head of 2026-12-07 (edits +35 %, chat and depth +9 %, see [The updated MTP head](#the-updated-mtp-head-2026-12-08)); [vLLM](../vllm-rtx3090/qwen4.md) is twice as fast (chat 205 t/s, prompts 7300-7980 t/s) with 129024 tokens, and with the Radeon VII 1.6-4 times as fast with 1048576 tokens (chat 166-171 t/s, prompts 7590-8230 t/s) | q8_0 | 262144 | 103 t/s, 93 t/s at 36.5k, 78 t/s at 100k, 64 t/s at 200k; edits 122 t/s | 1750-1960 t/s at 6.4-100k, 2440 t/s at 260k |
| [`preset-qwen4-35b-a3b-512k.ini`](preset-qwen4-35b-a3b-512k.ini) | [Qwen4-35B-A3B](#524288-tokens-of-context) with 524288 tokens: the same GGUF, a 6100 MiB MoE cache, ub 1024, vision encoder on the CPU | q8_0 | 524288 | 91 t/s, 88 t/s at 36.5k, 73 t/s at 100k; edits 123 t/s (3 drafted tokens with the updated MTP head) | 1070-1120 t/s, 1430-1480 t/s at 520k |
| [`preset-qwen3.8-27b-draft-4b.ini`](preset-qwen3.8-27b-draft-4b.ini) (experimental, [`docker-compose-draft.yml`](docker-compose-draft.yml)) | Qwen3.8-27B `UD-Q4_K_M` with NVIDIA's [external 4B draft model](#external-draft-model-2026-11-23) `IQ4_XS` instead of MTP, 6 drafts, vision encoder on the CPU; **slower than the MTP preset with 40 % of its context** | q8_0 | 40960 | 35 t/s, 28 t/s at 16k, 25 t/s at 36.5k; edits 68 t/s | 1040 t/s at 6.4k, 970 t/s at 39k |

[DiffusionGemma](#diffusiongemma) 26B-A4B, Google's block-diffusion model, is not in upstream llama.cpp. It runs with
the server of a draft pull request from
[`docker-compose-diffusiongemma.yml`](docker-compose-diffusiongemma.yml) (`Q4_K_M`, q8_0 KV cache, 16384 tokens of
context, 106 t/s in chat), but vLLM is 2.7 times as fast for it on this GPU and fits 6 times the context
([`../vllm-rtx3090`](../vllm-rtx3090/README.md#diffusiongemma)).

[Inkling 2 Mini](#inkling-2-mini) runs from [`docker-compose-inkling.yml`](docker-compose-inkling.yml) with
[`preset-inkling-2-mini.ini`](preset-inkling-2-mini.ini) (`UD-Q4_K_XL`, Unsloth's DSpark drafter, vision encoder on
the CPU, 118784 tokens of context, 51 t/s in chat, 46 t/s at 36.5k and 31 t/s at 100k, code edits 80 t/s, prompts
495-240 t/s): its image is upstream's b12627 with the drafter of an open pull request
([`../llama-cpp-inkling`](../llama-cpp-inkling)). vLLM ([`../vllm-inkling`](../vllm-inkling)) is 2.5 times as fast
for it with 98304 tokens of context and fits up to 262144 with experts in RAM.

The vision encoder (mmproj) is on the GPU for the Qwen models and Gemma 4 26B-A4B and on the CPU
(`no-mmproj-offload = 1`) for the Gemma 4 31B models. Each preset has the context size for the other choice as a
comment; see [Vision encoder on the CPU](#vision-encoder-on-the-cpu-no-mmproj-offload).

The rest of this file has the measurements behind the settings. They were made with the tools in
[`../agx_ai/benchmark`](../agx_ai/benchmark/README.md) on 2026-10-09 unless noted otherwise, with test servers from
[`../agx_ai/benchmark/llama_cpp/test_server.py`](../agx_ai/benchmark/llama_cpp/test_server.py) and the production container stopped.
The results are in `../benchmark/results/agx-z2e-kubuntu*.jsonl` (labels starting with "z2e").
VRAM figures are those of the llama-server process (`nvidia-smi --query-compute-apps`), i.e. without the desktop.

## Hardware

| | |
|---|---|
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-38-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-2666 (8 x 16 GB Kingston 9965745-002.A00G unbuffered DIMMs, ECC), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop (~1.2-2.0 GiB of VRAM, ~1.9 GiB on 2026-10-09); driver 610.43.02 (CUDA 13.3), power limit 350 W (default) |
| GPU architecture | Ampere (GA102, sm_86), PCIe 4.0 x16 |
| VRAM | 24 GB GDDR6X (24576 MiB) |
| Other GPUs | AMD Radeon VII ([`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii)), NVIDIA GeForce GTX TITAN (Kepler, not supported by the driver, unused) |

## Memory

VRAM of llama-server after loading (the peak with a full-context prompt is only 20-75 MiB higher on CUDA), with
ub 512 and MTP on, as a base and the cost of each setting:

| | Qwen3.8-27B | Qwen3.8-27B Uncensored | Gemma 4 26B-A4B | Gemma 4 31B | Gemma 4 31B Uncensored |
|---|---|---|---|---|---|
| Weights (GGUF) | 15.4 GiB (Dynamic 3.1; 15.3 GiB before) | 14.6 GiB | 13.3 GiB | 16.1 GiB | 17.4 GiB |
| Base: K+V q8_0, mmproj on the GPU | 18496 MiB at 32k | 17770 MiB at 32k | 17088 MiB at 64k | 20108 MiB at 16k | 21444 MiB at 16k |
| Per 1024 tokens of context, K+V f16 | 69 MiB | 69 MiB | 22 MiB | ~120 MiB | ~120 MiB |
| Per 1024 tokens of context, K+V q8_0 | 43 MiB | 43 MiB | 21 MiB | 61 MiB | 61 MiB |
| Per 1024 tokens of context, K+V q4_0 | 27 MiB | 27 MiB | 16 MiB | 41 MiB | 41 MiB |
| Vision encoder (mmproj) on the GPU | 1138 MiB | 1138 MiB | 1292 MiB | 1298 MiB | 1298 MiB |
| MTP drafter | 896 MiB (f16) | 814 MiB | 596 MiB | 486 MiB | 486 MiB |
| ub 256 / 1024 / 2048 instead of 512 | -122 / +242 / +766 MiB | -122 / +242 / +766 MiB | -144 / +288 / +868 MiB | -206 / +480 / +1514 MiB | -206 / - / - |

- The Qwen models have a KV cache in only 16 of their 64 layers (the others are Gated DeltaNet layers with a
  fixed-size state), and the Gemma models in only the global-attention layers (5 of 30 or 10 of 60; the others are
  sliding-window layers of 1024 tokens). All five have 262144 tokens of trained context.
- A quantized KV cache saves less than its size suggests: the CUDA flash attention converts the quantized cache of a
  layer back to f16 in a temporary buffer for prompt processing (and for the multi-token batches of MTP), and the
  model and the MTP drafter each reserve such a buffer, which grows with the context. With Gemma 4 26B-A4B, whose
  KV cache is small, a q8_0 cache therefore saves only 7 % per token.
- With an f16 cache, Gemma 4 31B fits only up to ~20k tokens (21106 MiB at 16k), and the uncensored one not even at
  16k.

## KV cache type

### Supported types

`llama bench` with Qwen3.8-27B (`ghcr.io/ggml-org/llama.cpp:full-cuda13-b10689`, the build of the server image), t/s:

| K / V | pp512 / tg32 | pp2048 / tg64 at depth 16384 |
|---|---|---|
| f16 / f16 | 1298 / 41.9 | 1129 / 40.1 |
| bf16 / bf16 | 1286 / 41.6 | |
| q8_0 / q8_0 | | 1112 / 37.9 |
| q4_0 / q4_0 | | 1111 / 37.0 |
| q8_0 / f16, f16 / q8_0 | 926 / 39.7, 820 / 39.4 | |
| q8_0 / q4_0 | | 17 / 7.4 |
| q4_1, q5_0, q5_1, iq4_nl (K = V) | 818, 487, 461, 362 / 39-40 | |

This build's CUDA flash attention handles only equal f16 (or bf16), q8_0 and q4_0 K and V types efficiently
(apparently it was not built with `GGML_CUDA_FA_ALL_QUANTS`). Other types and mixed pairs fall back to the CPU for parts of the attention, which is
catastrophic at long contexts (q8_0/q4_0: 17 t/s prompt processing at depth 16384). The candidates are therefore
f16, q8_0 and q4_0.

### Speed

Qwen3.8-27B at ctx 65536 (the largest context where f16 fits), ub 512, MTP, with
`bench_http.py --tests generation prompt chat depth`. Means of two runs; generation in t/s, prompt
processing in parentheses:

| KV cache | Chat | Depth 6.4k | Depth 16k | Depth 36.5k | Depth 60k | Prompt 60000 | VRAM |
|---|---|---|---|---|---|---|---|
| f16 | 49.0 | 55.5 (1154) | 51.6 (1133) | 46.3 (1022) | 43.5 (913) | 934 t/s | 21606 MiB |
| q8_0 | 48.2 (-2 %) | 52.5 (-5 %) | 50.1 (-3 %) | 41.9 (-10 %) | 36.8 (-15 %) | 913 t/s | 19902 MiB |
| q4_0 | 48.6 (-1 %) | 53.2 (-4 %) | 46.7 (-9 %) | 42.4 (-8 %) | 36.9 (-15 %) | 911 t/s | 18878 MiB |

The two runs agreed within 1-4 %. A quantized cache slows down generation more the longer the context is, as
reading it needs dequantization (and the f16 conversion of the whole cache for MTP's multi-token verification
batches); prompt processing is only 2-3 % slower. q4_0 is no faster than q8_0. For Gemma 4 26B-A4B, the earlier
measurement in its preset showed the same: tg128 at depth 16384 122 t/s with q8_0 vs 142 t/s with f16.

### Quality

With [`../agx_ai/benchmark/quality_http.py`](../agx_ai/benchmark/quality_http.py), the method of
[`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii/README.md#entirely-on-the-gpu-with-a-q8_0-v-cache-2026-09-28):
greedy retrieval questions (single and two-step lookups of facts hidden in Python source) with the top-20 token
probabilities of every answer token, on test servers without MTP (drafted tokens have no probabilities) and with the
vision encoder on the CPU, each compared with an f16 cache. The noise floor is a different ubatch size, which is
lossless in principle and only reorders floating-point operations. KLD is the KL divergence of the answer-token
distributions from the f16 run, "first token" the KLD of the first answer token, and "top token changed" the
positions where the most likely token differs.

| Model (contexts of the questions) | Configuration | Correct | Same answer | Mean KLD | 99 % KLD | First token KLD | Top token changed |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B (9k/33k/61k/76k, ctx 77824) | f16 (reference) | 166/176 | - | - | - | - | - |
| | Noise: ub 256 / ub 1024 | 165 / 164 | 175 / 174 | 0.00075 / 0.00097 | 0.012 / 0.020 | 0.0027 / 0.0044 | 1 / 2 |
| | **q8_0** | 166 | 174 | **0.00051** | 0.017 | 0.0019 | 2 |
| | q4_0 | 164 | 171 | 0.00190 | 0.043 | 0.0082 | 5 |
| Qwen3.8-27B Uncensored (same) | f16 (reference) | 165/176 | - | - | - | - | - |
| | Noise: ub 256 / ub 1024 | 166 / 164 | 175 / 175 | 0.00038 / 0.00034 | 0.008 / 0.008 | 0.0012 / 0.0014 | 1 / 1 |
| | **q8_0** | 164 | 175 | **0.00029** | 0.007 | 0.0011 | 1 |
| | q4_0 | 165 | 174 | 0.00215 | 0.066 | 0.0087 | 2 |
| Gemma 4 26B-A4B (same, 1 slot) | f16 (reference) | 145/176 | - | - | - | - | - |
| | Noise: ub 256 / ub 1024 | 145 / 145 | 166 / 167 | 0.0028 / 0.0024 | 0.067 / 0.063 | 0.011 / 0.008 | 10 / 9 |
| | q8_0 | 147 | 159 | 0.0041 | 0.095 | 0.013 | 17 |
| | q4_0 | 145 | 166 | 0.0195 | 0.372 | 0.081 | 10 |
| Gemma 4 31B (9k/17k/29k, ctx 30720) | f16 (reference) | 128/132 | - | - | - | - | - |
| | Noise: ub 256 / ub 1024 | 128 / 128 | 132 / 132 | 0.00047 / 0.00021 | 0.014 / 0.005 | 0.0014 / 0.0005 | 0 / 0 |
| | **q8_0** | 128 | 132 | **0.00058** | 0.019 | 0.0023 | 0 |
| | q4_0 | 130 | 130 | 0.00694 | 0.036 | 0.039 | 2 |
| Gemma 4 31B Uncensored (9k/21k, ctx 22528) | f16 (reference) | 86/88 | - | - | - | - | - |
| | Noise: ub 256 / ub 1024 | 86 / 86 | 88 / 88 | 0.00041 / 0.00027 | 0.005 / 0.003 | 0.0011 / 0.0015 | 0 / 0 |
| | **q8_0** | 86 | 88 | **0.00029** | 0.007 | 0.0012 | 0 |
| | q4_0 | 88 | 86 | 0.00183 | 0.048 | 0.0093 | 2 |

The Gemma 4 31B runs use shorter contexts because the f16 reference has to fit on the GPU. All single lookups were
right in every run except one or two of Gemma 4 26B-A4B's 128 (in the noise runs too); the differences in the
"Correct" column are in the two-step lookups, which are hard for the models with thinking off.

- **q8_0 is within the noise for every model**, except for Gemma 4 26B-A4B, where it is slightly above it
  (1.5 times the noise KLD, 17 vs 9-10 changed top tokens). The same comparison on the Radeon VII put this model's
  q8_0 cache within the noise, so the effect is marginal at most.
- **q4_0 is clearly above the noise for every model**: 2-6 times the noise KLD for the Qwen models, 4-30 times for
  the Gemma models, and the first answer token, where the model decides what it retrieved, is affected the most.
  The retrieval accuracy is nevertheless unchanged, so the loss is small, but it is measurable.

### Choice

- **Qwen3.8-27B (both): q8_0.** The quality is unaffected, and the context grows from ~64k (f16) to 102400
  (118784 for the smaller uncensored GGUF). The price is slower generation at long contexts: 2-5 % up to 16k tokens,
  10 % at 36k and 15 % at 60k. The f16 cache could not reach those lengths anyway beyond 64k. For mostly short
  conversations where 64k suffices, `cache-type-k/v = f16` with `ctx-size = 63488` would be 3-15 % faster.
- **Gemma 4 26B-A4B: f16.** q8_0 saves only 7 % of the memory per token (~10k tokens of context), is 14 % slower
  and slightly above the noise. q4_0 saves 30 % but is clearly lossy.
- **Gemma 4 31B (both): q8_0**, which was already used so that all layers fit on the GPU; it is within the noise.

## ubatch size

`llama bench` pp2048 with the KV cache type of the preset, t/s at depth 0 / depth 16384:

| ub | Qwen3.8-27B | Qwen3.8-27B Uncensored | Gemma 4 26B-A4B | Gemma 4 31B | Gemma 4 31B Uncensored (q4_0) |
|---|---|---|---|---|---|
| 256 | 1252 / 1047 | 1325 / 1105 | 3224 / 2696 | 1219 / 905 | 1139 / 856 |
| 512 | 1293 / 1080 | 1371 / 1135 | 4459 / 3442 | 1237 / 908 | 1157 / 860 |
| 1024 | 1309 / 1117 | 1383 / 1170 | 5459 / 3918 | 1279 / 955 | 1199 / 906 |
| 2048 | 1317 / 1132 | 1388 / 1184 | 5972 / 4204 | 1289 / 970 | 1199 / 915 |

For the dense models, 1024 is only 1-5 % faster than 512 and costs 240-480 MiB (6-8k tokens of context), so they
use 512 (Gemma 4 31B used 1024 before). For the mixture-of-experts Gemma 4 26B-A4B, larger batches matter: 2048 is
22-34 % faster than 512 for 868 MiB (~40k tokens of context), so it keeps 2048. The `batch-size` stays at the
default 2048.

## MTP draft length

Chat test (12 requests of up to 512 tokens) and depth test at 16k tokens, generation in t/s:

| `spec-draft-n-max` | Qwen3.8-27B | Qwen3.8-27B Uncensored | Gemma 4 26B-A4B | Gemma 4 31B | Gemma 4 31B Uncensored |
|---|---|---|---|---|---|
| 1 | 50.2 / 46.4 | 53.9 / 50.4 | 211.0 / 172.3 | 56.1 / 45.3 | 45.2 / 36.6 |
| 2 | **49.5 / 51.6** | **55.7 / 53.1** | **219.4 / 177.2** | 64.2 / 57.5 | 50.6 / 43.6 |
| 3 | 46.7 / 49.2 | 54.0 / 52.0 | 215.9 / 165.7 | 67.7 / 62.5 | **51.0 / 44.8** |
| 4 | | | | **77.9 / 67.5** | 51.7 / 43.6 |
| 5 | | | | 70.9 / 62.2 | 49.9 / 41.9 |

A repeated comparison of 3 and 4 for Gemma 4 31B (two runs each, alternating) confirmed 4: chat 70.9-74.6 vs 78.3-78.4
t/s, depth 16k 62.5-62.8 vs 68.2 t/s, depth 36k 54.0-54.1 vs 57.1-57.3 t/s. The Gemma 4 31B drafter is accepted
more often than the others (64 % of 3 drafted tokens vs 44 % for Qwen), so longer drafts pay off for it. For the
uncensored Gemma 4 31B, 2-4 are within ~2 %; it uses 3. The others use 2.

## Vision encoder on the CPU (`no-mmproj-offload`)

The vision encoder takes 1138 MiB (Qwen) or ~1295 MiB (Gemma) of VRAM. On the CPU, it frees that for context:

| Model | Context with the encoder on the GPU | On the CPU | Gain |
|---|---|---|---|
| Qwen3.8-27B | **102400** | 129024 | +26 % |
| Qwen3.8-27B Uncensored | **118784** | 145408 | +22 % |
| Gemma 4 26B-A4B | **165888** | 212992 | +28 % |
| Gemma 4 31B | 38912 | **61440** | +58 % |
| Gemma 4 31B Uncensored | 16384 | **38912** | +138 % |

(Bold: the preset's choice.) The cost is the time to encode an image, measured with the `image` test of
[`bench_http.py`](../agx_ai/benchmark/README.md) (a 1280x960 PNG, mean of 2-3 requests):

| Model | Prompt tokens | Prompt processing incl. the image, encoder on the GPU | On the CPU |
|---|---|---|---|
| Qwen3.8-27B | 1261 | 1.8 s | 6.7 s |
| Gemma 4 26B-A4B | 291 | 1.7 s | 4.2 s |
| Gemma 4 31B | 291 | 0.8 s | 3.4 s |

On the CPU, each image takes 3-5 s longer (with the CPU otherwise idle; longer when it is busy). For the Gemma 4 31B
models, the context is otherwise too small, so they keep the encoder on the CPU, as before. For the others, the
context is large already, and the encoder stays on the GPU for fast image input; the presets have the larger
`ctx-size` as a comment.

## Context size

Stress test: load, then one prompt of ctx-size - 1500 tokens (for Gemma 4 26B-A4B with its 2 slots also two
concurrent prompts of half that), peak VRAM of llama-server. The target is a peak of at most ~21500 MiB.

| Model | Setting | ctx-size | VRAM after loading | Peak | Prompt processing |
|---|---|---|---|---|---|
| Qwen3.8-27B | q8_0, mmproj GPU | 90112 / 94208 / 98304 | 20930 / 21106 / 21282 MiB | 20954 / 21130 / 21306 MiB | 810 / 792 / 779 t/s |
| | q8_0, mmproj CPU | 118784 / 122880 / 126976 | 21024 / 21200 / 21376 MiB | 21048 / 21224 / 21400 MiB | 720 / 710 / 700 t/s |
| Qwen3.8-27B Uncensored | q8_0, mmproj GPU | 106496 / 110592 / 114688 | 20908 / 21084 / 21260 MiB | 20944 / 21120 / 21296 MiB | 779 / 765 / 754 t/s |
| | q8_0, mmproj CPU | 135168 / 139264 / 143360 | 21002 / 21178 / 21354 MiB | 21038 / 21214 / 21390 MiB | 699 / 689 / 678 t/s |
| Gemma 4 26B-A4B | f16, ub 2048, mmproj GPU | 147456 / 155648 / 163840 | 20880 / 21104 / 21328 MiB | 20954 / 21178 / 21402 MiB | 2166 / 2096 / 2025 t/s |
| | f16, ub 2048, mmproj CPU | 212992 / 221184 / 229376 | 21380 / 21604 / 21828 MiB | 21454 / 21678 / 21902 MiB | 1689 / 1644 / 1602 t/s |
| Gemma 4 31B | q8_0, mmproj CPU | 49152 / 53248 / 57344 | 20746 / 20988 / 21230 MiB | 20764 / 21008 / 21248 MiB | 815 / 784 / 763 t/s |
| | q8_0, mmproj GPU | 28672 / 32768 / 36864 | 20834 / 21076 / 21318 MiB | 20854 / 21096 / 21338 MiB | 941 / 915 / 886 t/s |
| Gemma 4 31B Uncensored | q8_0, mmproj CPU | 28672 / 30720 / 32768 | 20872 / 20994 / 21114 MiB | 20892 / 21014 / 21132 MiB | 895 / 882 / 869 t/s |
| | q8_0, mmproj GPU | 16384 / 18432 | 21444 / 21566 MiB | 21464 / 21586 MiB | 974 / 964 t/s |

The context sizes of the presets are extrapolated from these by the memory per token and confirmed by the final
benchmarks below (peaks 21520-21556 MiB). With the desktop using 1935 MiB, that leaves 1085-1121 MiB free. The
desktop's share varies (1.2-2.2 GiB was seen); if it grows beyond ~2 GiB, less than 1 GiB remains, but llama-server
does not need more than its peak.

Gemma 4 26B-A4B has 2 slots with a unified KV cache (`kv-unified` in `config.ini`): both slots share the 165888 tokens,
so two long conversations at the same time cannot both be kept in VRAM. When a slot switches to a conversation saved
in the host RAM prompt cache (`cache-ram`) while the other slot holds a long context, restoring it fails ("failed to
find N available cells in kv cache") and the prompt is processed again; this is logged as an error but harmless.

## Qwen3.8-Flash-Next

Added on 2026-10-12, with build b11552 of the `server-cuda13` image. Qwen3.8-Flash-Next is supported since
[ggml-org/llama.cpp#27742](https://github.com/ggml-org/llama.cpp/pull/27742) (2026-08-27), with fixes and
optimizations since then; MTP for it is not merged yet
([ggml-org/llama.cpp#27836](https://github.com/ggml-org/llama.cpp/pull/27836)). It is a 125B
MoE (512 experts of which 10 are active, 6B active parameters) with a 51B-parameter n-gram embedding table and 48
layers, of which 12 have a KV cache (Qwen Sparse Attention) and 36 a fixed-size Gated DeltaNet state. The same model
runs with vLLM in [`../vllm-rtx3090`](../vllm-rtx3090/README.md#qwen38-flash-next).

**Quantization.** [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
`IQ3_S`: a quantization type per tensor chosen by a gradient-based search (3.5 bits per weight on average, 54.8 GB),
and the n-gram table in IQ4_NL (28.8 GB). Its model card reports the BF16 model's scores on AIME25, GPQA-Diamond and
LiveCodeBench v6 (93.26 vs 93.12 on average), and it is the most downloaded GGUF of the model. Unsloth's `UD-Q4_K_XL`
(111 GB) and `UD-IQ4_XS` (94 GB) would leave too little RAM for the desktop: the weights that are not on the GPU are
in RAM (`load-mode = none`, ~66 GB). Unsloth's Dynamic 3.1 `UD-Q3_K_XL` (89.5 GB) fits, but is slower and less
accurate (see [Unsloth Dynamic 3.1](#unsloth-dynamic-31)).

**Memory.** The KV cache takes ~29 KiB per token with q8_0 (1852 MiB per 65536 tokens), so the full trained context
of 262144 tokens costs 7.2 GiB, about as much as 7 layers of experts (~1.05 GiB each). The vision encoder takes ~1 GiB.

| Experts on the CPU (of 48 layers) | Context | Threads | Chat | Gen. 6.4k | Gen. 32k | Prompt 32k | Peak VRAM |
|---|---|---|---|---|---|---|---|
| 40 | 131072 | 32 | 27.6 | 28.8 | 25.9 | 847 | 17926 MiB |
| 37 | 131072 | 32 | 30.0 | 28.6 | 26.6 | 882 | 21012 MiB |
| 42 | 262144 | 32 | 28.0 | 28.0 | 25.9 | 824 | 19434 MiB |
| 41 | 262144 | 32 | 28.2 | 28.1 | 25.7 | 839 | 20496 MiB |
| 41 | 262144 | 24 | 28.1 | 27.9 | 25.7 | 837 | 20496 MiB |

The vision encoder on the CPU, ubatch 2048, q8_0 KV cache. Generation is bound by the memory bandwidth of the CPU (4
channels of DDR4-2666): five more layers of experts on the GPU make it only 7 % faster, and 24 threads are as fast
as 32. The preset therefore uses the full context, 24 threads, and the vision encoder on the GPU with the experts of
42 layers on the CPU. ubatch 4096 does not fit even with 43 layers on the CPU.

Results of the preset (`--tests generation prompt chat depth image --prompt-tokens 260000`):

| Test | Result |
|---|---|
| Generation, 256 tokens | 27.6 t/s |
| Chat, 6 requests | 27.6 t/s (27.0-27.9) |
| Depth 6.4k / 16k / 36.5k / 100k | 26.6 / 26.3 / 24.9 / 20.4 t/s (prompt 604 / 684 / 687 / 689 t/s) |
| Prompt of 260000 tokens | 778 t/s |
| Image 1280x960, prompt processing | 3.2 s |
| Peak VRAM of llama-server | 20618 MiB |

## Results of the current presets

Each preset as it is, on a test server, with
`bench_http.py --tests generation prompt chat depth image --repeat 2` (prompt = ctx-size - 1500 tokens).
Generation in t/s, prompt processing in parentheses; "generation" is the raw-completion test with repeated text at
temperature 0, which flatters MTP, "chat" the realistic one:

| Test | Qwen3.8-27B | Qwen3.8-27B Uncensored | Gemma 4 26B-A4B | Gemma 4 31B | Gemma 4 31B Uncensored |
|---|---|---|---|---|---|
| ctx-size | 102400 | 118784 | 165888 | 61440 | 38912 |
| Generation, 256 tokens | 61.3 | 72.3 | 210.3 | 76.9 | 52.1 |
| Chat, 12 requests (range) | 49.2 (38-56) | 54.8 (44-68) | 216.3 (197-241) | 76.9 (63-103) | 51.2 (43-62) |
| Draft acceptance (chat) | 54 % | 53 % | 71 % | 59 % | 67 % |
| Depth 6.4k | 54.7 (1156) | 62.2 (1212) | 183.1 (4410) | 72.7 (1060) | 48.3 (983) |
| Depth 16k | 51.9 (1137) | 53.5 (1191) | 175.7 (4449) | 68.1 (1022) | 43.9 (923) |
| Depth 36.5k | 41.7 (1029) | 46.9 (1073) | 169.1 (3903) | 55.8 (876) | 39.7 (793) |
| Depth 60k (59k for Gemma 4 31B) | 36.2 (917) | 37.7 (954) | | 48.4 (749) | |
| Depth 70k | | | 148.4 (3127) | | |
| Depth 100k / 116k / 120k | 25.9 (776) | 26.3 (751) | 121.3 (2405) | | |
| Depth 163k | | | 103.5 (2008) | | |
| Full-context prompt | 773 t/s (100900) | 749 t/s (117284) | 2027 t/s (164388) | 758 t/s (59940) | 836 t/s (37412) |
| 2 concurrent requests | | | 231 t/s in total, 154-156 each | | |
| Image 1280x960, prompt processing | 1.8 s | 1.8 s | 1.7 s | 3.4 s (CPU) | 3.5 s (CPU) |
| Peak VRAM of llama-server | 21556 MiB | 21542 MiB | 21532 MiB | 21520 MiB | 21526 MiB |

No errors other than the harmless prompt cache message above were logged.

## Earlier results (from the presets)

These were in the preset files before 2026-10-09. RTX 3090 with the desktop session using ~1.2 GiB, build b10689,
`agx_ai/benchmark/bench_http.py` (256 generated tokens, MTP on); the peak VRAM includes the desktop.

### Gemma 4 26B-A4B QAT (2026-09-26)

2 slots. With ub 2048, ctx 200000 peaked at 23.7 of 24.6 GiB, which was too tight with a desktop; 163840 was used.

| Setup | Generation | Prompt 45k | 2 concurrent | Peak VRAM |
|---|---|---|---|---|
| ub 512, ctx 200000 | 196.0 t/s | 2973 t/s | 184 t/s | 21767 MiB |
| ub 1024, ctx 200000 | 193.5 t/s | 3291 t/s | 204 t/s | 22358 MiB |
| ub 2048, ctx 200000 | 194.6 t/s | 3523 t/s | 206 t/s | 23690 MiB |
| ub 2048, ctx 163840 (used until 2026-10-09) | 194.0 t/s | - | 204 t/s | 22780 MiB |
| ub 2048, ctx 131072 | 195.6 t/s | 3564 t/s | 205 t/s | 21860 MiB |
| ub 2048, ctx 100000 | 196.1 t/s | 3604 t/s | 206 t/s | 21022 MiB |

The KV cache takes ~26 MiB per 1000 tokens of context. With ctx 163840, a 150000-token prompt was processed at
1997 t/s without running out of memory (the peak VRAM above is from that run). Flash attention off was 14-22 % slower
in prompt processing and 33 % slower in generation at depth 16384. A q8_0 KV cache was slower (tg128 at depth 16384:
122 vs 142 t/s).

### Gemma 4 31B QAT (2026-09-25/26)

| Setup | Generation | Prompt 16k | Prompt 45k | Peak VRAM |
|---|---|---|---|---|
| ngl 53, f16 KV (the preset before) | 29.1 t/s | 801 t/s | - | 21505 MiB |
| ngl all, q8_0 KV, ub 512 | 63.1 t/s | 971 t/s | 773 t/s | 22146 MiB |
| ngl all, q8_0 KV, ub 1024 (used until 2026-10-09, ctx 50000) | 62.1 t/s | - | 817 t/s | 22620 MiB |
| ngl all, q8_0 KV, ub 2048 | 62.4 t/s | - | 845 t/s | 23645 MiB |

With an f16 KV cache, only 53 of the 60 layers fit; the q8_0 cache lets all of them fit, which doubles the generation
speed. ub 1024 sped up prompt processing by 6 % vs 512 for +530 MiB; 2048 by 9 % (3 % vs 1024) but peaked at
23.6 of 24.6 GiB. `llama bench`, ngl 53, pp2048/tg128 at depth 16384: flash attention on 660/13.2 t/s, off
530/11.6 t/s (off was 20-50 % slower).

### Gemma 4 31B QAT Uncensored (2026-09-26)

| Setup | Generation | Prompt | Peak VRAM |
|---|---|---|---|
| ngl 50, f16 KV, ctx 50000 (the preset before) | 24.1 t/s | 677 t/s 16k | 22360 MiB |
| ngl 57, q8_0 KV, ctx 50000 | 35.9 t/s | 654 t/s 45k | 22834 MiB |
| ngl all, q8_0 KV, ctx 50000 | 49.7 t/s | 728 t/s 45k | 23872 MiB |
| ngl all, q8_0 KV, ctx 32768 (used until 2026-10-09) | 48.5 t/s | 780 t/s 30k | 22983 MiB |

With all layers and q8_0 KV, ctx 50000 peaked at 23.9 of 24.6 GiB, which was too tight with a desktop.

### Qwen3.8-27B (2026-09-26)

Measured with 2 slots (the preset has had 1 slot since 2026-09-27), ctx 50000, f16 KV:

| Setup | Generation | Prompt 45k | 2 concurrent | Peak VRAM |
|---|---|---|---|---|
| ub 512 (used until 2026-10-09) | 63.8 t/s | 919 t/s | 63.3 t/s | 22331 MiB |
| ub 1024 | 62.3 t/s | 943 t/s | 63.1 t/s | 22689 MiB |

ub 1024 gave +2.6 % prompt processing (within the noise) for +360 MiB, so it was not used. `llama bench`
pp2048/tg128 at depth 16384: flash attention on 1031/36.8 t/s, auto 1003/33.6 t/s, off 827/25.7 t/s (off was 20 %
slower in prompt processing and 30 % slower in generation).

## Build b12242

On 2026-11-11, the image was updated from build b10689 (the floating `server-cuda13` tag) to b12242 and pinned. Each
existing preset was checked on a test server with a prompt of `ctx-size - 1500` tokens and the `chat` test
(`bench_http.py --tests prompt chat --repeat 1`), with the GPU unlock (the table above was measured on b10689 without
it):

| Preset | Peak VRAM b10689 -> b12242 | Context | Full-context prompt | Chat |
|---|---|---|---|---|
| Qwen3.8-27B | 21556 -> 21554 MiB | 102400 | 773 -> 918 t/s | 49.2 -> 51.3 t/s |
| Qwen3.8-27B Uncensored | 21542 -> 21544 MiB | 118784 | 749 -> 902 t/s | 54.8 -> 55.9 t/s |
| Gemma 4 26B-A4B | 21532 -> 21656 MiB; **21488 MiB at 159744** | 165888 -> **159744** | 2027 -> 2583 t/s | 216 -> 240 t/s |
| Gemma 4 31B | 21520 -> 21576 MiB; **21516 MiB at 60416** | 61440 -> **60416** | 758 -> 835 t/s | 76.9 -> 80.6 t/s |
| Gemma 4 31B Uncensored | 21526 -> 21582 MiB; **21522 MiB at 37888** | 38912 -> **37888** | 836 -> 912 t/s | 51.2 -> 63.9 t/s |
| Qwen3.8-Flash-Next | 19576 MiB | 262144 | 690 -> 941 t/s | 28 -> 30.9 t/s |

The compute buffers of the Gemma models grew by 56-124 MiB, so their contexts were reduced by the measured cost per
token to keep the peak at ~21.5 GiB. The faster prompt processing is partly the GPU unlock, which was not active for
the earlier measurements. The contexts given in the presets for the other vision-encoder placement are from b10689.
[`../agx_ai/benchmark/llama_cpp/test_server.py`](../agx_ai/benchmark/llama_cpp/test_server.py) now also recognizes the
new "model loaded" log line of b12242.

## Terminal-RSI-27B

[Teriminal-RSI/Terminal-RSI-27B](https://huggingface.co/Teriminal-RSI/Terminal-RSI-27B) is a terminal-agent finetune
of Qwen3.8-27B (the same architecture). Of its GGUFs (bartowski, mradermacher, SolsticeAI), bartowski's imatrix
quants include the MTP layer and an mmproj. Measured on 2026-11-11 with build b12242
(`server-cuda13-b12242`), the GPU unlock and test servers, with `bench_http.py --tests generation prompt chat depth
edit image --repeat 2 --edit-depth 0 32000` and a prompt of `ctx-size - 1500` tokens; q8_0 K and V, ub 512 and flash
attention as for Qwen3.8-27B. Generation in t/s:

| Quant, vision encoder, drafts | Context | Chat | 6.4k / 16k / 36.5k / 60k / ~100k | Edit (short / after 32k) | Prompt 6.4k / full | Image | Peak VRAM |
|---|---|---|---|---|---|---|---|
| Q4_K_M, GPU, 2 | 81920 | 67.6 | 69.8 / 64.8 / 55.9 / 43.8 / - | 69.7 / 57.0 | 1311 / 1010 | 1.7 s | 21716 MiB (too much) |
| IQ4_XS, GPU, 2 | 122880 | 70.6 | 76.0 / 72.5 / 59.3 / 49.6 / 43.6 | 80.8 / 65.3 | 1440 / 895 | 1.6 s | 21636 MiB |
| Q4_K_M, CPU, 2 | 104448 | 60.8 | 67.7 / 61.3 / 52.4 / 45.2 / 36.4 | 67.3 / 58.2 | 1308 / 896 | 6.5 s | 21480 MiB |
| Q4_K_M, CPU, 3 | 104448 | 60.9 | 71.2 / 67.4 / 58.3 / 47.5 / 45.7 | 80.5 / 68.0 | 1312 / 897 | 6.3 s | 21632 MiB (too much) |
| Q4_K_M, CPU, 3 | 100352 | 60.9 | 71.2 / 67.6 / 58.8 / 48.3 / - | 77.6 / 67.4 | 1306 / 905 | - | 21456 MiB |
| Q4_K_M, CPU, 4 | 96256 | 65.1 | 73.9 / 69.9 / 60.8 / 56.6 / - | 85.2 / 77.6 | 1305 / 928 | - | 21430 MiB |
| **Q4_K_M, CPU, 4 (final)** | **98304** | 62.7 | 73.4 / 69.6 / 62.7 / 57.6 / 44.5 | 88.2 / 76.0 | 1312 / 918 | 6.4 s | 21518 MiB |

- **Quant:** IQ4_XS is 4-12 % faster and fits ~40k more tokens, but with `quality_http.py --tests retrieval --logprobs
  20` (176 questions at 10k-77k tokens, MTP off, ctx 81920) against Q4_K_M, its answer distributions differ by 14
  times the noise floor (Q4_K_M with ub 256): mean KLD 0.0078 vs 0.00054, 99 % KLD 0.21 vs 0.007, first token 0.036
  vs 0.0027, 8 vs 3 changed top tokens, 168 vs 173 same answers. The accuracy is the same (166, 167 and 166 of 176
  for Q4_K_M, the noise run and IQ4_XS; the base Qwen3.8-27B `UD-Q4_K_M` got 166 too). Q4_K_M was kept as the more
  precise quant, with the vision encoder on the CPU to win back context.
- **MTP draft length:** this finetune accepts long drafts (98-99 % in the edits, 65-80 % otherwise), so 4 drafts are
  the fastest, unlike 2 for the base Qwen3.8-27B (see [MTP draft length](#mtp-draft-length)): +8-27 % over 2 drafts at
  depth and +31 % in edits, for ~150 MiB (6k tokens of context). Chat varies too much between runs (61-65 t/s) to
  tell the draft lengths apart.
- The bartowski Q4_K_M is 0.9 GiB larger than Unsloth's `UD-Q4_K_M` of the base model, which is why the context is
  smaller than that of [`preset-qwen3.8-27b.ini`](preset-qwen3.8-27b.ini) despite the vision encoder on the CPU.
- vLLM is much faster for this model on this GPU: HyperQwen in
  [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md#terminal-rsi-27b) gives chat 126 t/s, 130 t/s at
  32k and 227-243 t/s in edits with 124928 tokens of context (a GPTQ W4A16 quantized from the BF16 checkpoint; 164/176
  in the same retrieval test).

## Unsloth Dynamic 3.1

Unsloth re-uploaded its GGUFs of Qwen3.8-Flash-Next (2026-11-04) and Qwen3.8-27B (2026-11-11) as "Dynamic 3.1". Measured
on 2026-11-12 with build b12242, the GPU unlock and test servers, with `bench_http.py --tests generation prompt chat
depth image --repeat 2` and a prompt of `ctx-size - 1500` tokens, and `quality_http.py --tests retrieval --logprobs
20` (176 questions at 9k-76k tokens, greedy, MTP off). Generation in t/s, prompt processing in parentheses.

**Qwen3.8-27B `UD-Q4_K_M`** (16.56 GB instead of 16.46 GB; q8_0 K and V, ub 512, MTP 2, vision encoder on the GPU):

| File, context | Chat | Depth 6.4k | 16k | 36.5k | 60k | ~100k | Full prompt | Image | Peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| Dynamic 3.0, 102400 (before) | 50.9 | 57.8 (1235) | 47.0 (1227) | 41.4 (1092) | 35.1 (1055) | 28.8 (904) | 865 | 1.65 s | 21652 MiB |
| Dynamic 3.1, 102400 | 51.6 | 54.8 (1344) | 49.3 (1330) | 41.5 (1190) | 33.6 (1050) | 28.7 (889) | 914 | 1.67 s | 21748 MiB |
| **Dynamic 3.1, 100352 (preset)** | 50.4 | 52.8 (1284) | 47.4 (1192) | 41.6 (1053) | 34.4 (1012) | 28.4 (806) | 891 | 1.64 s | 21660 MiB |

- The speeds are the same within the noise. The new file takes 96 MiB more VRAM, so the context was reduced by 2048
  tokens to keep the peak where the old file had it today. (The old file peaked at 21652 MiB, 98 MiB above its
  measurement on 2026-11-11, so the peaks vary by ~100 MiB between days; the desktop left 1.2 GiB of the 24 GiB
  free.)
- Quality (f16 KV, ctx 77824, vision encoder on the CPU): 165/176 for Dynamic 3.1, 166/176 for Dynamic 3.0 and 164/176
  for Dynamic 3.0 with ub 256 (the noise floor). Against Dynamic 3.0, the answer distributions of Dynamic 3.1 differ
  by a mean KLD of 0.0037 (99 %: 0.090, first token 0.016, 4 changed top tokens), 12 times the noise floor (0.00031;
  99 %: 0.0055, 4 changed top tokens), as expected for different weights. Without a BF16 reference this does not
  tell which file is closer to the original; the accuracy is the same.
- Dynamic 3.1 was adopted, as Unsloth reports it to be more accurate in agentic benchmarks and it costs nothing
  measurable here but 2k tokens of context.

**Qwen3.8-Flash-Next `UD-Q3_K_XL`** vs ISTA's GSQ-RCO `IQ3_S` (the preset as it is: experts of 42 layers on the
CPU, ctx 262144, q8_0 K and V, ub 2048, 24 threads):

| Quant | Size | Chat | Depth 6.4k | 16k | 36.5k | 100k | Prompt 260k | Image | Peak VRAM | Retrieval |
|---|---|---|---|---|---|---|---|---|---|---|
| **ISTA `IQ3_S` (preset)** | 83.6 GB | 31.3 | 30.8 (680) | 29.9 (787) | 27.6 (795) | 22.8 (807) | 942 | 2.9 s | 19678 MiB | 169/176 |
| Unsloth `UD-Q3_K_XL` | 89.5 GB | 30.3 | 29.4 (622) | 28.7 (725) | 26.3 (732) | 21.6 (727) | 872 | 3.2 s | 19688 MiB | 162/176 |

- `UD-Q3_K_XL` is 3-5 % slower in generation and 7-10 % slower in prompt processing, and it answered 7 fewer of the
  retrieval questions (all in the two-step lookups, at every depth; mean KLD 0.014 and 9 changed top tokens against
  `IQ3_S`). It used ~5 GB more RAM (52 GB still available with the desktop). The preset therefore keeps ISTA's
  `IQ3_S`. The larger Dynamic 3.1 quants (`UD-IQ4_XS` 94 GB, `UD-Q4_K_XL` 111 GB) would not leave enough RAM.
- With the build b12242 and the GPU unlock, the ISTA quant now generates 31 t/s in chat and 23 t/s at 100k (28 and
  20 t/s on 2026-10-12). vLLM is still faster for this model on this GPU
  ([`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next)): chat 32 t/s, 32 t/s at 100k, 2050 t/s of prompt
  processing at 260k.

## DiffusionGemma

[DiffusionGemma 26B-A4B](https://huggingface.co/google/diffusiongemma-26B-A4B-it) (2026-11-20) is Google's
block-diffusion variant of Gemma 4 26B-A4B: it fills a canvas of 256 tokens at once and refines it over up to 48
denoising steps, each a forward pass over the whole canvas. It is not in upstream llama.cpp, so
[`docker-compose-diffusiongemma.yml`](docker-compose-diffusiongemma.yml) runs `llama-diffusion-gemma-server` of the
draft pull request [ggml-org/llama.cpp#24427](https://github.com/ggml-org/llama.cpp/pull/24427), built by
[`../llama-cpp-diffusion-gemma`](../llama-cpp-diffusion-gemma/README.md) (one slot, an OpenAI-compatible API) with
Unsloth's `Q4_K_M` (15.6 GiB). The server also keeps an F16 copy of the embedding on the GPU (1.4 GiB), and its KV
cache is full-size in all layers (~200 KiB per token with f16), so only 8192 tokens of context fit with an f16 KV
cache and 16384 with q8_0 (-c 32768 failed to allocate the compute buffers).

Probes (two chat requests, one and two 256-token blocks; the time per denoising step from the server's timings):

| Setting | Time per step | VRAM with the desktop |
|---|---|---|
| f16 KV, 4096 context | 115-119 ms | 21206 MiB |
| f16 KV, 8192 context | 113-117 ms | 22104 MiB |
| q8_0 KV, 8192 context | 122-127 ms | 21247 MiB |
| **q8_0 KV, 16384 context (current)** | 122-128 ms | 22140 MiB |
| `--diffusion-cuda-mmq-max-x 64` (recommended in the pull request) | no change | |

The q8_0 KV cache costs ~8 % per step; it was chosen for twice the context. The number of steps per block depends on
the content (10-35 in the probes), so the speed of single requests varies by a factor of 2-3.

`bench_http.py --tests prompt chat depth --depth 6400 14000 --prompt-tokens 8192` (the raw-completion `generation`
test does not work with this model, see [`../llama-cpp-diffusion-gemma`](../llama-cpp-diffusion-gemma/README.md)).
"Generation" is the answer tokens over the denoising time (`timings.predicted_per_second`), "end to end" the answer
tokens over the wall time of the request, prompt processing included:

| Test | DiffusionGemma, q8_0 KV, 16384 context |
|---|---|
| Prompt processing, 8192 tokens | 2474 t/s |
| Chat, 18 requests up to 512 tokens | 106.8 t/s (62.7-177.3), end to end 105.6 t/s |
| 6.4k-token code context | 73.6 t/s, end to end 53.1 t/s (prompt 2461 t/s) |
| 14k-token code context | 62.2 t/s, end to end 34.7 t/s (prompt 2180 t/s) |
| Peak VRAM of the server | 20030 MiB |

Autoregressive Gemma 4 26B-A4B with MTP ([`preset-gemma-4-26b-a4b-qat.ini`](preset-gemma-4-26b-a4b-qat.ini)) is 2 times
as fast in chat (216 t/s), 2.5 times as fast at 6.4k tokens of context, processes prompts 1.8 times as fast and fits
10 times the context. vLLM runs DiffusionGemma at 281 t/s end to end in chat with 98304 tokens of context
([`../vllm-rtx3090`](../vllm-rtx3090/README.md#diffusiongemma)).

## Phai-A1-35B-1M

Added on 2026-11-21 with build b12242. [PhaiModelLab/Phai-A1-35B-1M](https://huggingface.co/PhaiModelLab/Phai-A1-35B-1M)
is a coding and agent fine-tune of Qwen3.6-35B-A3B (a 35B MoE with 256 experts of which 8 are active, 3B active
parameters; 40 layers, of which 10 have a KV cache and 30 a fixed-size Gated DeltaNet state) with YaRN (factor 4) for
1M tokens of context. The same model runs with vLLM in [`../vllm-rtx3090`](../vllm-rtx3090/README.md#phai-a1-35b-1m)
and on the Radeon VII in [`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii/README.md#phai-a1-35b-1m-2026-11-21).

**The GGUF is built locally.** The published checkpoint declares an MTP layer in its config but has no MTP weights,
and none of the published GGUFs has both an MTP layer and an imatrix. [`../agx_ai/vllm/graft_mtp.py`](../agx_ai/vllm/graft_mtp.py)
copies the MTP head of the base model Qwen3.6-35B-A3B into a checkpoint directory whose other files are symlinks to
the Phai checkpoint (1.7 GB of new data), which `convert_hf_to_gguf.py` converts (to Q8_0, as the disk had no room for
the 70 GB BF16 GGUF), and `llama-quantize` quantizes with mradermacher's imatrix of the model to `IQ4_XS` (17.85 GiB,
18280 MiB). The imatrix has no entries for the grafted MTP layer, which is fine for `IQ4_XS`; `IQ3_XXS` needs
`--tensor-type 'blk\.40\.=iq4_xs'` for it. The grafted head drafts well: 50-65 % of the drafts are accepted in chats
and at depth, 99 % in code edits. The commands are [at the end](#commands).

Measured with test servers and `bench_http.py`, q8_0 K and V caches and the vision encoder on the CPU unless noted:

| Setting | Result |
|---|---|
| ubatch (`llama bench` pp2048 at depth 0 / 16k, q8_0) | 512: 5338 / 4414, 1024: 6518 / 5247, 2048: 7309 / 5761 t/s; tg 169 / 149 t/s for all |
| KV cache (`llama bench` tg64 at depth 16k / 65k, ub 2048) | f16: 162 / 134 t/s, q8_0: 144 / 101 t/s (-11 % / -24 %); pp2048 3 % / 2 % slower |
| Memory at 65536 tokens of context (peak with a full-context prompt) | q8_0, ub 2048, vision encoder on the GPU: 21680 MiB; f16: +596 MiB; ub 512: -892 MiB; vision encoder on the CPU: -1108 MiB |
| Memory per 1024 tokens of context | q8_0: 21 MiB (with the f16 conversion buffers of the CUDA flash attention), f16: ~30 MiB |
| Largest context at a peak of ~21.5 GiB (q8_0, vision encoder on the CPU) | ub 2048: ~113k, ub 1024: ~153k, ub 512: ~181k tokens; with f16 and ub 2048: ~80k |
| MTP draft length (chat / depth 6.4k / 36.5k, t/s) | 1: 185 / 177 / 142, 2: 184 / 181 / 155, 3: 183 / 183 / 157, 4: 167 / 158 / 152; without MTP: 159 / 148 / 114 |
| MTP 2 vs 3 in code edits (after 2.3k / 34k tokens) | 244 / 199 vs 263 / 219 t/s |

- **KV cache:** with `quality_http.py --tests retrieval --logprobs 20` (176 questions at 8k-75k tokens, MTP off,
  ctx 77824, ub 1024), q8_0 is slightly above the noise floor: mean KLD 0.0062 vs 0.0036 for ub 512, 99 % 0.149 vs
  0.113, first token 0.029 vs 0.017, 8 vs 7 changed top tokens, 168 vs 169 answers the same as with f16. The
  accuracy is the same (156, 154 and 154 of 176 for q8_0, f16 and the noise run; all single lookups right, the
  two-step lookups at 60-75k tokens are hard for the model with thinking off). As for Gemma 4 26B-A4B (also an MoE
  model), the effect is marginal, and q8_0 fits 1.4 times the context of f16 (ub 2048: ~113k vs ~80k), so the preset
  uses q8_0 and gives up 11-24 % of generation speed at long contexts.
- **ubatch 1024** is the compromise between prompt processing (+19-22 % over 512) and context (2048 would cost ~40k
  tokens).
- **MTP 3 drafts:** 2 and 3 are equal in chats and at depth; 3 is 8-10 % faster in code edits for 38 MiB more.
- **Vision encoder on the CPU** (`no-mmproj-offload`): frees 1108 MiB, ~52k tokens of context; an image of 1280x960
  takes 5.3-5.6 s (not measured with the encoder on the GPU; ~1.8 s for Qwen3.8-27B). The preset has the context for the GPU as a comment.
- `IQ3_XXS` (13.1 GiB) is clearly lossy: 148/176 right, mean KLD 0.068 against `IQ4_XS` (19 times the noise floor),
  29 changed top tokens. The other published 4-bit quants (`Q4_K_S` 19.9 GB, `Q4_K_M` 21.2 GB) are too large for a
  useful context.

Results of the preset (`--tests generation prompt chat depth edit image --repeat 2`, with 2 drafts; 3 drafts measured
with chat, depth 36.5k/100k and edits):

| Test | Phai-A1-35B-1M, MTP 3 (MTP 2) |
|---|---|
| ctx-size | 151552 |
| Chat, 12 requests | 184.5 (180.8) t/s |
| Depth 6.4k / 16k / 36.5k / 60k / 100k | 182.9 / - / 155.8 / - / 111.3 (180.6 / 173.1 / 153.8 / 136.9 / 112.8) t/s; prompt 5208 / 5158 / 4565 / 3954 / 3221 t/s |
| Edit after 2.3k / 34k tokens | 263.4 / 219.1 (240.5 / 197.2) t/s, acceptance 99 % |
| Full-context prompt (150052 tokens) | 2736 t/s |
| Image 1280x960, prompt processing | 5.3 s (vision encoder on the CPU) |
| Peak VRAM of llama-server | 21612 MiB (21574 MiB with 2 drafts) |

The logs show only `common_download_get_hf_plan: no GGUF files found in repository mradermacher/Phai-A1-35B-1M-i1-GGUF`,
as the router lists the Hugging Face cache, where only the imatrix of that repository is; it is harmless.

**vLLM is faster for this model on this GPU** ([`../vllm-rtx3090`](../vllm-rtx3090/README.md#phai-a1-35b-1m)): chat
215-227 vs 184 t/s, 228 vs 156 t/s at 36.5k tokens of context, 186 t/s at 94k vs 111 t/s at 100k, code edits 341-360
vs 219-263 t/s and prompt processing 1.4-1.7 times as fast. llama.cpp fits 1.5 times the context (151552 vs 98304)
and keeps the vision encoder.

### 262144 tokens of context (2026-11-22)

[`preset-phai-a1-35b-1m-262k.ini`](preset-phai-a1-35b-1m-262k.ini) fits 262144 tokens (the context of the base model
Qwen3.6-35B-A3B) by keeping the experts of 6 of the 40 layers in RAM, computed by the CPU (`n-cpu-moe = 6`, ~2.4 GiB of
RAM, `load-mode = none`). Each layer of experts frees ~400 MiB of VRAM, ~19k tokens of q8_0 context.

`llama bench` (q8_0, ub 1024, tg64 / pp2048; mmap):

| `n-cpu-moe` | depth 0 | depth 65536 |
|---|---|---|
| 0 | 155 / 5990 t/s | 91 / 2907 t/s |
| 6 | 120 / 3064 t/s | 76 / 2025 t/s |
| 8 | 113 / 2637 t/s | 79 / 1807 t/s |
| 12 | 98 / 2045 t/s | 69 / 1459 t/s |

- **Generation** costs ~0.3 ms per token for each layer of experts on the CPU (Threadripper 3970X, DDR4-2666 in 4
  channels), more than estimated from the Radeon VII, because the RTX 3090 itself is 2.5 times as fast.
- **Prompt processing** copies the experts in RAM to the GPU for every ubatch, so larger ubatches help (pp4096 with
  `n-cpu-moe = 6`, pinned RAM: ub 1024 3827, ub 2048 4939, ub 4096 5908 t/s; with mmap, 1024 is 21 % slower). But
  ubatch 2048 needs 3 more layers on the CPU for the same context, and 4096 another 5 (`n-cpu-moe = 11` with ub 4096
  did not even fit the MTP context's buffers).
- **Threads** for the experts on the CPU (chat / depth 36.5k / edit, t/s): 8: 113 / 107 / 178, 12: 114 / 108 / 180,
  16: 118 / 111 / 184, 32 (the default): 106 / 100 / 169.
- **MTP drafts** (32 threads; chat / depth 36.5k / edit, t/s): none: 105 / 81 / 109, 1: 115 / 99 / 129, 2: 111 / 96 /
  152, 3: 106 / 100 / 169. The verification of several tokens reads more experts from RAM, so MTP gains less in chats
  than with everything on the GPU, but 3 drafts are still best for code edits.

| Variant at 262144 tokens (16 threads, MTP 3) | Chat | Depth 6.4k / 36.5k | Edit | Prompt 6.4k / 36.5k / 260k | Peak VRAM |
|---|---|---|---|---|---|
| **`n-cpu-moe = 6`, ub 1024 (preset)** | 118 t/s | 119 / 111 t/s | 184 t/s | 3282 / 3092 / 1510 t/s | 21272 MiB |
| `n-cpu-moe = 9`, ub 2048 | 108 t/s | 108 / 107 t/s | 164 t/s | 3741 / 3667 / 1735 t/s | 21252 MiB |
| `n-cpu-moe = 14`, ub 4096 | | | | 1810 t/s at 260k | 21764 MiB (too much) |

Results of the preset (`--tests generation prompt chat depth edit image`):

| Test | 262144 tokens, `n-cpu-moe = 6` | 151552 tokens, all on the GPU |
|---|---|---|
| Chat, 6 requests | 114.3 t/s | 184.5 t/s |
| Depth 6.4k / 16k / 36.5k / 60k / 100k / 200k | 116.2 / 117.4 / 110.7 / 110.0 / 80.6 / 65.6 t/s; prompt 3268 / 3339 / 3094 / 2814 / 2419 / 1775 t/s | 182.9 / - / 155.8 / - / 111.3 / - t/s; prompt 5208 / 5158 / 4565 / 3954 / 3221 / - t/s |
| Edit after 2.3k tokens | 184.0 t/s | 263.4 t/s |
| Full-context prompt | 1653 t/s (260644 tokens, 2.6 min) | 2736 t/s (150052 tokens) |
| Image 1280x960 | 8.5 s (vision encoder on the CPU, 16 threads) | 5.3 s |
| Peak VRAM of llama-server | 21272 MiB | 21612 MiB |

The 262k preset is 35-40 % slower up to ~60k tokens of context and 30 % slower in code edits; use it only when the
extra context is needed.

## External draft model (2026-11-23)

[`nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`](https://huggingface.co/nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft) (2026-11-17) is a
complete 4.2B Qwen3.5 model (24 Gated DeltaNet and 8 attention layers, the vocabulary of Qwen3.8) trained to draft
tokens for Qwen3.8-27B. NVIDIA reports 5.58 accepted tokens per step with 16 drafts, vs 3.81 for the MTP head, but on
an LPU, where the draft is cheap. Used with
[bartowski's GGUFs](https://huggingface.co/bartowski/Qwen3.5-4B-Qwen3.8-27B-Draft-GGUF) (`spec-type = draft-simple`).
They have fused tensors (`attn_qkv_gate`, `ssm_beta_alpha`) that the pinned build b12242 cannot read
(`tensor 'blk.0.ssm_beta.weight' not found`), so everything here is b12627.

**Result: it works, but it is slower than the MTP head on this GPU and leaves 40 % of the context**, so the default
preset keeps MTP. The draft costs ~20 % of a target step per drafted token, while the MTP head is almost free, and in
real chats its acceptance is only a little higher than MTP's. [`preset-qwen3.8-27b-draft-4b.ini`](preset-qwen3.8-27b-draft-4b.ini)
is the best configuration found, kept as an experiment ([`docker-compose-draft.yml`](docker-compose-draft.yml)).
vLLM v0.33.0 cannot use this draft at all (see
[`../vllm-rtx3090`](../vllm-rtx3090/README.md#external-draft-model-qwen35-4b-qwen38-27b-draft-2026-11-23)).

Measured with test servers and `bench_http.py` (chat: 6 requests, depth: code context, edits: a 2.2k-token file copied
with one rename), q8_0 K and V caches, without the vision encoder unless noted. Generation in t/s, prompt processing
in parentheses:

| Configuration | Context | Chat | Depth 6.4k | Depth 16k | Edit | Peak VRAM |
|---|---|---|---|---|---|---|
| MTP 2 (the default preset), b12627 | 100352 | **59.0** (acc. 57 %) | **55.5** (1193) | **52.1** (1213) | **75.9** | 20420 MiB |
| No speculative decoding, b12627 | 32768 | 34.5 | 33.2 (1233) | | | 16600 MiB |
| Draft `IQ4_XS`, 6 drafts, b12627 upstream (greedy) | 32768 | 21.4 (acc. 35 %) | 19.2 (1134) | 17.6 (1102) | | 19768 MiB |
| The same, probabilistic drafting | 32768 | 20.4 (32 %) | 18.3 (1116) | | | 19766 MiB |
| **Draft `IQ4_XS`, 6 drafts, probabilistic, [patched](../llama-cpp-draft/README.md)** | 32768 | **35.7** (41 %) | 30.9 (1127) | 29.3 (1072) | | 20964 MiB |
| The same, 4 drafts | 32768 | 34.1 (51 %) | 31.8 (1101) | | | 20496 MiB |
| The same, 3 drafts | 32768 | 33.6 (57 %) | 30.1 (1075) | | | 20296 MiB |
| The same, 2 drafts | 32768 | 31.9 (66 %) | 30.0 (1095) | | | 20096 MiB |
| The same, 10 drafts | 32768 | 29.7 (30 %) | | | 81.1 | 21762 MiB |
| Draft `Q8_0`, 6 drafts, patched | 16384 | 31.5 (44 %) | 28.8 (1093) | | | 21930 MiB |
| Draft `Q4_K_M` on the Radeon VII (Vulkan), 2 drafts, patched | 32768 | 22.1 (65 %) | 21.8 (708) | | | 16900 MiB |
| The same, 4 drafts | 32768 | 22.9 (53 %) | 19.7 (702) | | | 17200 MiB |
| **[The preset](preset-qwen3.8-27b-draft-4b.ini)** (6 drafts, patched, vision encoder on the CPU) | 40960 | 35.0 (41 %) | 29.7 (1040) | 28.5 (1025) | 68.3 | 21484 MiB |

The preset also generated 24.5 t/s at 36.5k tokens of context (960 t/s prompt processing), processed a 39460-token
prompt at 973 t/s and an image of 1280x960 in 7.0 s (vision encoder on the CPU). One run each, two for the preset.

- **Upstream llama.cpp is slower with this draft than without speculative decoding**: it gives a separate draft model
  no rollback snapshots for recurrent states, so after each partially accepted draft, it restores host checkpoints of
  both models and runs the accepted tokens through the target a second time (~116 ms per step instead of ~50).
  [`../llama-cpp-draft`](../llama-cpp-draft/README.md) builds b12627 with a 13-line patch that gives the draft the
  snapshots of the MTP drafter: +70 % (35.7 instead of 21.4 t/s in chat).
- **Even then, a step costs twice as much as with MTP.** With 2 drafts, the draft is accepted at 84 % / 65 % at the two
  positions (2.49 tokens per step, MTP 2.13), but a step takes ~70 ms instead of ~36 ms: 3 draft decodes (14.8 ms in
  total, measured), the 27B verification (~30 ms), the draft's pass over the verified tokens and its host checkpoint.
  Even without any overhead, 2 drafts would give ~49 t/s, below MTP's 59. `llama bench`: the draft generates 193 t/s
  (`IQ4_XS`) or 133 t/s (`Q8_0`) and the target 40.8 t/s, so a drafted token costs 21 % of a target step.
- **Longer drafts only pay off when the model copies text:** 10 drafts edit code at 81 t/s (MTP 76) with 99.5 %
  acceptance, but chat at 30 t/s, and their snapshots leave only 32k tokens of context.
- **`Q8_0` is not better than `IQ4_XS`:** slightly higher acceptance (44 vs 41 %), but slower drafting and 1.9 GiB more.
  **Greedy and probabilistic drafting** (`spec-draft-sampling`) performed the same.
- **VRAM:** the draft (2.3 GiB), its KV cache (17 KiB per token in q8_0, on top of the target's 34 KiB) and the
  snapshots of both models (~1.2 GiB for 6 drafts) leave 40960 tokens of context instead of 100352 with MTP.
- **MTP on b12627 vs b12242** (the default preset unchanged, with the vision encoder on the GPU, two rounds in
  alternating order on 2026-11-23; generation in t/s, prompt processing in parentheses):

  | Build | Chat | Depth 6.4k | 16k | 36.5k | 60k | 98k | Edit | Full prompt (98850) | Peak VRAM |
  |---|---|---|---|---|---|---|---|---|---|
  | b12242, round 1 | 51.3 | 53.4 (1240) | 47.9 (1219) | 40.5 (1092) | 33.5 (993) | 27.5 (917) | 69.7 | 883 | 21660 MiB |
  | b12627, round 1 | 54.9 | 56.7 (1311) | 50.9 (1301) | 40.8 (1197) | 35.9 (1069) | 30.5 (909) | 74.5 | 931 | 21654 MiB |
  | b12627, round 2 | 59.6 | 57.6 (1290) | | 44.5 (1206) | | | 77.0 | | |
  | b12242, round 2 | 58.3 | 58.1 (1309) | | 46.9 (1220) | | | 73.8 | | |

  The two builds are within the run-to-run variation (the second run of each round was faster), except perhaps
  code edits (+4-7 % in both rounds), so the default preset stays on the pinned b12242. (A single earlier run of
  b12627, 59.0 t/s in chat, had suggested a larger gain against the older results of the preset.)

### Draft model on the CPU or the Radeon VII

The idea: the draft model on another device frees VRAM of the RTX 3090 for context and takes work off it. But
speculative decoding is serial (draft, then verify), so a slower drafting device makes every step longer, and the
draft also has to process every prompt before generation starts.

- **CPU (Threadripper 3970X, 4-channel DDR4-2666):** `llama bench` of the `IQ4_XS` draft: 16.6-16.9 t/s with 8-32
  threads, i.e. 59 ms per drafted token, 2.4 times a whole target step (24.5 ms), and 209 t/s of prompt processing (a
  100k-token prompt would take 8 minutes). Slower than no speculative decoding with any draft length; not tried
  end to end.
- **Radeon VII (Vulkan, b12627):** the draft generates 109-121 t/s (`IQ4_XS`, `Q4_K_M`, `Q8_0`: 8.3-9.4 ms per token,
  1.6-1.8 times the RTX 3090) and processes prompts at 1550-1770 t/s. End to end, with the target on `CUDA0` and the
  draft on `Vulkan0` in one llama-server (the patched image built with the Vulkan backend too, see
  [`../llama-cpp-draft`](../llama-cpp-draft/README.md#draft-model-on-another-gpu)): 22-23 t/s in chat and 700 t/s of
  prompt processing, at 16.9-17.2 GiB on the RTX 3090 with 32768 tokens. Without speculative decoding, the RTX 3090
  alone is faster (34.5 t/s, 1233 t/s) with less VRAM (16.6 GiB), so the Radeon VII placement loses on both counts.
  It would also take the Radeon VII away from its own server.
- For more context than the MTP preset, the cheaper option is therefore no speculative decoding (34.5 t/s in chat; by
  the measurements above an estimated ~1.5 GiB or ~45k tokens more than with MTP), or the vision encoder on the CPU (127k tokens with MTP, see
  [the preset](preset-qwen3.8-27b.ini)); vLLM fits 155k tokens with MTP at 66 t/s at 100k
  ([`../vllm-rtx3090`](../vllm-rtx3090/README.md)).

## Inkling 2 Mini

[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (2026-11-20) is a 26B MoE (128
experts, 8 active) whose middle 12 of 24 layers run three times per token with shared weights, with a DSpark block
drafter. Added on 2026-11-22 with [`preset-inkling-2-mini.ini`](preset-inkling-2-mini.ini) and
[`docker-compose-inkling.yml`](docker-compose-inkling.yml).

**Image.** Upstream llama.cpp runs the model since b12611 (b12627 is the first release image), but its NVFP4-derived
GGUFs give gibberish before [#32704](https://github.com/ggml-org/llama.cpp/pull/32704), and the DSpark drafter is in
the open [#32218](https://github.com/ggml-org/llama.cpp/pull/32218). The image of
[`../llama-cpp-inkling`](../llama-cpp-inkling) is b12627 with that pull request. The GGUF is Unsloth's `UD-Q4_K_XL`
(16.4 GiB, the file of `Mainline_Support/`, as the top-level files need Unsloth's fork), the drafter Unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf` (0.4 GB) and the vision encoder ggml-org's `mmproj-Inkling-2-Mini-BF16.gguf`
(0.6 GB), linked into `local-gguf/Inkling-2-Mini/`.

**Memory.** Each pass through the loop has its own KV cache, so the 4 global-attention layers (2 of them in the loop)
store 8 layers of KV, 17 KiB per token with q8_0. The relative-position bias of those layers is passed to the
attention as a `[heads x context x ubatch]` F32 tensor (`kq_b` in `src/models/inkling2.cpp`), ~210 bytes per token of
context and of the ubatch: 6.6 GiB at 32768 tokens with the default ubatch of 1024, 25 GiB at 131072. So the preset
uses ubatch 64 (1.7 GiB at 131072). Prompt processing at 15k tokens by ubatch (all on the GPU, 16384 tokens of
context):

| ubatch | 64 | 128 | 256 | 512 |
|---|---|---|---|---|
| Prompt processing | 493 t/s | 572 t/s | 696 t/s | 759 t/s |
| Context that fits | ~131k | ~98k | ~61k | ~35k |

The small ubatch costs 35 % of the prompt speed against 512, but fits 3.7 times the context. Without the drafter,
131072 tokens fit (peak 20536 MiB of llama-server; chat 48.0 t/s, 40.0 / 32.5 t/s at 36.5k / 100k, edits 46.0 t/s,
130k-token prompt 212 t/s).

**DSpark drafter** (65536 tokens of context, chat / depth 6.4k / depth 36.5k / edit, t/s):

| Drafts | Chat | Depth 6.4k | Depth 36.5k | Edit | Acceptance (chat / edit) |
|---|---|---|---|---|---|
| none (131072 tokens) | 48.0 | 44.9 | 40.0 | 46.0 | |
| **3** | 53.6 | 49.1 | 47.1 | 78.7 | 37 / 87 % |
| 5 | 43.1 | 49.3 | 44.4 | 88.3 | 23 / 81 % |
| 7 | 36.7 | 44.6 | 32.9 | 87.7 | 17 / 74 % |

3 drafts are 12 % faster in chats, 18 % at 36.5k tokens of context and 71 % in code edits. The drafter takes ~1 GiB
with its buffers, so the preset has 118784 tokens of context instead of 131072. Results of the preset:

| Test | Result |
|---|---|
| Generation, 256 tokens | 57.1 t/s, acceptance 41 % |
| Chat, 6 requests | 51.3 t/s (40.1-64.0), acceptance 37 % |
| Depth 6.4k / 36.5k / 100k | 49.1 / 46.4 / 30.8 t/s; prompt 495 / 365 / 240 t/s |
| Edit after 2.8k tokens | 79.7 t/s, acceptance 87 % |
| Full-context prompt (117284 tokens) | 219 t/s (8.9 min) |
| Image 1280x960 (794 tokens), vision encoder on the CPU | 3.8 s |
| Video, 20 s 640x360 (11679 tokens, a red square moving to the right, "ALPHA" and then "OMEGA") | 64 s, correct |
| Peak VRAM of llama-server | 21360 MiB |

Prompt processing is slow for a model of this size, as every token passes 48 layers and the small ubatch reads the
experts more often. **vLLM** ([`../vllm-inkling`](../vllm-inkling), with patches for sm_86 and int8 attention and LM
head weights) generates 2.5 times as fast with 98304 tokens of context (129 t/s in chat; 336 t/s in code edits with its
drafter and 57344 tokens) and processes prompts 6-9 times as fast; with experts in RAM, it fits 131072 tokens at 96
t/s or 262144 tokens at 48 t/s (33 t/s after 259k tokens, prompts ~900-1100 t/s), with a BF16 KV cache.

## Qwen4-35B-A3B

Added on 2026-12-04 with build b12973 (`server-cuda13-b12973`, the first image with Qwen4 support,
[llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626)). [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
has the architecture of Qwen3.8-Flash-Next at a smaller size (llama.cpp calls both `qwen4exp`):

- 40 layers, 30 Gated DeltaNet and 10 sparse-attention (QSA) layers, whose indexer selects 2048 tokens per query;
- 256 experts with 8 active (3B active parameters);
- a 20B-parameter n-gram embedding table, hyper-connections, an MTP head;
- 1048576 tokens of trained context.

[`preset-qwen4-35b-a3b.ini`](preset-qwen4-35b-a3b.ini) uses Unsloth's `UD-Q4_K_XL`
([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)):

- 24.7 GB of weights including the MTP head;
- the 11.5 GB n-gram table (IQ4_NL) as the second shard, which llama.cpp keeps in RAM like the token embeddings
  (no `override-tensor` rule is needed);
- its BF16 vision encoder.

The weights do not fit next to a useful context in the ~21.5 GiB of this GPU: the non-expert weights take 2.8 GiB on
the GPU, and each layer of experts 545 MiB.

vLLM is not configured for this model: its Qwen4 support is still an open pull request
([vllm-project/vllm#71659](https://github.com/vllm-project/vllm/pull/71659)), and none of the published 4-bit
checkpoints fits one 24 GB GPU (~24 GiB of weights besides the n-gram table, which vLLM reads from disk).

### The MoE cache (`moe-cache-mib`)

Build b12973 has `moe-cache-mib`: with all experts in RAM (`n-cpu-moe = 40`), it keeps the most used ones in a GPU
cache of that size and uploads the misses. The same VRAM spent this way is much faster than keeping the experts of
fixed layers on the GPU (`n-cpu-moe = 18`). Both use 262144 tokens, q8_0, ubatch 1024 and MTP 2:

| Experts | Chat | Depth 6.4k / 36.5k | Edit | Prompt 6.4k / 36.5k | Peak VRAM |
|---|---|---|---|---|---|
| Experts of 18 layers in RAM | 74.2 t/s | 73.0 / 68.4 t/s | 88.2 t/s | 1638 / 1684 t/s | 21718 MiB |
| **All experts in RAM, 11900 MiB cache** | **113.7 t/s** | **109.2 / 98.9 t/s** | **135.9 t/s** | 1394 / 1436 t/s | 21670 MiB |
| All in RAM, 11900 MiB cache, `moe-cache-cpu-share = 0.5` | 104.1 t/s | 106.1 / 95.0 t/s | 128.8 t/s | 1390 / 1424 t/s | 21680 MiB |
| All in RAM, 11900 MiB cache, `moe-cache-cpu-share = 1` | ~85 t/s | 88.0 / 81.5 t/s | 94.2 t/s | 1395 / 1425 t/s | 21680 MiB |
| 10 layers on the GPU, 5350 MiB cache (ub 2048) | 102.2 t/s | 102.5 / 97.5 t/s | 117.1 t/s | 1926 / 2109 t/s | 21812 MiB |

- The cache gains +45-54 % in chats, at depth and in code edits. Prompts are 15 % slower at the same ubatch: the
  experts of every layer are uploaded for each ubatch, not only those of 18 layers.
- `moe-cache-cpu-share` lets the CPU compute a share of the misses instead of uploading them, which was slower.
  Generation hardly depends on the cache size beyond ~9 GiB (chat 104-115 t/s with 9250-12700 MiB), so the VRAM is
  better spent on larger ubatches.
- 10 layers of experts statically on the GPU plus a smaller cache were 6-9 % slower in generation and 5 % faster in
  prompts than the cache alone (ub 2048, 10800 MiB).

`llama bench` (static `n-cpu-moe`, depth 0, q8_0, pinned RAM), for comparison:

| `n-cpu-moe` | ub 1024: pp2048 / tg64 | ub 2048: pp2048 / tg64 |
|---|---|---|
| 10 | 2862 / 81 t/s | 3785 / 85 t/s |
| 14 | 2619 / 76 t/s | 3528 / 78 t/s |
| 18 | 2362 / 71 t/s | 3250 / 67 t/s |

### Memory

From the server's log at 262144 tokens with q8_0, one slot:

| Part | VRAM |
|---|---|
| Weights on the GPU (all experts in RAM) | 2891 MiB |
| KV cache: K+V of the 10 attention layers, the indexer's compressed keys | 2720 + 680 MiB (13.3 MiB per 1024 tokens) |
| Gated DeltaNet states | 68 MiB (272 MiB with the default of 4 slots) |
| Compute buffer at ub 1024 / 2048 / 4096 | 1691 / ~2700 / 4171 MiB |
| MTP drafter: KV cache f16 / q8_0, compute buffer at ub 1024 / 256 | 640 / 340 MiB, 1784 / 803 MiB |
| Vision encoder on the GPU | ~1.1 GiB |

- **The compute buffers grow with ubatch x context**, as the indexer scores each query against all compressed keys.
  At 524288 tokens, the main compute buffer is 5.0 GiB at ub 2048 (3.0 GiB at 1024); 1048576 tokens do not fit (13.6
  GiB of KV cache plus an 8 GiB compute buffer).
- **The MTP drafter has its own context** with an f16 cache and a compute buffer of the main ubatch by default
  (2.5 GiB at 262144 tokens). `spec-draft-type-k/v = q8_0` and `spec-draft-n-ubatch = 256` halve it to 1.2 GiB.
- The first variants with static `n-cpu-moe = 18` all showed 22078 MiB in `nvidia-smi` through the router, with or
  without the drafter; the sizes above are from the log of `llama-server` started directly (`-lv 4`).
- RAM: llama-server's RSS is ~44 GB, with the experts (21.8 GB pinned), the n-gram table (11 GB) and the prompt cache.

### Settings

Measured with test servers, `bench_http.py --tests chat depth edit --depth 6400 36500`, all experts in RAM with the MoE
cache filling the remaining VRAM (peak 21.6-21.9 GiB):

| Setting | Chat | Depth 6.4k / 36.5k | Edit | Prompt 6.4k / 36.5k |
|---|---|---|---|---|
| MTP 1 (ub 1024, cache 11900) | 113.7 | 104.4 / 98.0 | 119.9 | 1374 / 1428 |
| **MTP 2** (ub 1024, cache 11900) | 113.7 | 109.2 / 98.9 | 135.9 | 1394 / 1436 |
| MTP 3 (ub 1024, cache 11900) | 105.6 | 100.8 / 93.6 | 123.5 | 1382 / 1438 |
| No MTP (ub 1024, cache 13100) | 94.8 | 89.2 / 77.6 | 93.0 | 1540 / 1596 |
| ub 512 (cache 12700) | 114.7 | 108.0 / 97.5 | 139.4 | 985 / 985 |
| **ub 2048** (cache 10800) | 109.4 | 106.0 / 96.6 | 128.2 | 1840 / 2015 |
| ub 4096 (cache 9250) | 104.4 | 100.1 / 89.7 | 118.7 | 2365 / 2594 |
| f16 KV cache (ub 2048, cache 7400) | 95.2 | 95.0 / 94.1 | | 1603 / 1806 |
| 8 threads instead of 16 (ub 1024, cache 10800) | 109.3 | 106.3 / 96.2 | 129.5 | 1314 / 1358 |
| 32 threads (ub 1024, cache 10800) | 111.2 | 103.2 / 96.6 | 129.5 | 1304 / 1355 |
| **Vision encoder on the GPU** (ub 2048, cache 9700) | 105.0 | - / 94.7 | 123.3 | - / 1933 |

- **MTP 2 drafts**, as for the other Qwen models; without MTP, the 1.2 GiB more MoE cache does not make up for it.
- **ubatch 2048**: prompts +32-40 % over 1024 for 2-6 % less generation. 4096 is another +28 % in prompts, but
  -5-7 % in generation.
- **q8_0 KV cache**: at 100k tokens, f16 generated 80.6 vs 76.0 t/s (+6 %), but at short contexts the 3.4 GiB less
  MoE cache cost 3-13 %. Quality (`quality_http.py --tests retrieval --logprobs 20`, 176 questions at 8k-75k tokens,
  MTP off, ctx 81920; reference f16 ub 512):

  | Run | Retrieval | Mean KLD | 99 % KLD | First token | Flips |
  |---|---|---|---|---|---|
  | f16 ub 512 (reference) | 161/176 | | | | |
  | f16 ub 1024 (noise floor) | 163/176 | 0.0179 | 0.457 | 0.088 | 14 |
  | q8_0 ub 1024 | 164/176 | 0.0130 | 0.321 | 0.062 | 11 |

  The noise floor is several times that of the other models here (Phai-A1-35B-1M: 0.0036), probably because the
  MoE cache changes which experts are computed from which buffer, and the order of the additions, from run to run.
- **Threads** hardly matter once the GPU computes all experts (16 kept).
- **Vision encoder on the GPU**: an image of 1280x960 in 1.1 instead of 10.1 s for 2-5 % less generation (1.1 GiB less
  MoE cache).

### Results

Each preset as it is (`--tests generation prompt chat depth edit image`, a prompt of `ctx-size - 1500` tokens;
`--repeat 2` for 262144 tokens):

| Test | 262144 tokens ([`preset-qwen4-35b-a3b.ini`](preset-qwen4-35b-a3b.ini)) | 524288 tokens ([`preset-qwen4-35b-a3b-512k.ini`](preset-qwen4-35b-a3b-512k.ini)) |
|---|---|---|
| MoE cache, ubatch, vision encoder | 9700 MiB, 2048, GPU | 6100 MiB, 1024, CPU |
| Generation, 256 tokens | 122.5 t/s | 100.4 t/s |
| Chat (draft acceptance) | 102.7 t/s (52 %) | 85.5 t/s (52 %) |
| Depth 6.4k / 16k / 36.5k / 60k / 100k / 200k | 100.1 / 102.9 / 93.4 / 85.8 / 78.4 / 63.9 t/s | 85.8 / - / 79.3 / - / 64.7 / 52.9 t/s |
| Prompt processing at these depths | 1752 / 1962 / 1940 / 1924 / 1904 / 1805 t/s | 1071 / - / 1123 / - / 1114 / 1083 t/s |
| Edit after 2.3k tokens (acceptance) | 122.1 t/s (84 %) | 94.1 t/s (83 %) |
| Full-context prompt | 2438 t/s (260644 tokens, 1.8 min) | 1476 t/s (522788 tokens, 5.9 min) |
| Image 1280x960, prompt processing | 1.1 s | 10.4 s |
| Peak VRAM of llama-server | 21732 MiB | 21566 MiB |

The same preset with the vision encoder on the CPU and a 10800 MiB cache: chat 107.6 t/s, depth 104.0 / 103.0 / 98.1
/ 88.2 / 78.5 / 66.1 t/s, edit 129.9 t/s, full-context prompt 2459 t/s, image 10.1 s, peak 21668 MiB.
No errors were logged.

### The updated MTP head (2026-12-08)

Qwen updated the MTP weights of Qwen4-35B-A3B on 2026-12-07 ("to improve generation speed; the main model weights
remain unchanged"), and Unsloth replaced the first shard of each quant with the new MTP layer (`blk.40`) the same day.
The snapshots are `85a51187...` (old) and `252c8a4e...` (new); `hf =` loads the newest. The presets take the mmproj from
`3260a77d...` (2026-12-09), which has the same GGUFs and adds only DFlash drafters. If Unsloth updates the repository
again, update the snapshot in their `mmproj` paths.
Measured on test servers, one run each, **with light desktop use** (a video call during all runs; a realistic
estimate of everyday use, a few % below a free GPU), generation in t/s (draft acceptance):

| GGUF, drafted tokens | Chat | Code context 6.4k / 36.5k / 100k | Edits | Peak VRAM of llama-server |
|---|---|---|---|---|
| Old MTP head, 2 | 100.8 (52 %) | 96.0 / 86.9 / 73.9 | 115.8 (84 %) | |
| New MTP head, 2 | 109.5 (60 %) | 105.4 / 95.8 / 80.5 | 129.4 (99.9 %) | |
| **New MTP head, 3** | **109.6 (52 %)** | **107.3 / 100.5 / 76.9** | **155.8 (99.5 %)** | 21724 MiB with a 260644-token prompt (2234 t/s) |

The new head is ~9-12 % faster with 2 drafted tokens, and 3 drafted tokens now pay (+20 % in edits, the same in chat
and depth; with the old head, 3 were slower than 2), at the same peak VRAM. A first run of the old GGUF crashed once (llama-server's 23.5 GB core
dump filled the disk; its log was lost); the rerun and the new GGUF ran without errors.

The 524288-token preset with the new head (2026-12-08, 2 alternating runs each, no video call):

| Drafted tokens | Chat | Code context 6.4k / 36.5k / 100k | Edits | Peak VRAM of llama-server |
|---|---|---|---|---|
| 2 | 91.2 (60 %) | 92.4 / 84.0 / 70.2 | 112.8 (99.9 %) | 21552 MiB |
| **3** | **91.5 (52 %)** | **92.0 / 87.9 / 73.2** | **122.9 (99.5 %)** | **21552 MiB** with a 522788-token prompt (1433 t/s) |

3 drafted tokens: edits +9 %, code context +4-5 % at 36.5k and 100k, chat the same; the preset now drafts 3 too.

### 524288 tokens of context

[`preset-qwen4-35b-a3b-512k.ini`](preset-qwen4-35b-a3b-512k.ini) fits 524288 tokens: the KV cache and the compute
buffers take 4.4 GiB more than at 262144 tokens, so the MoE cache is 6100 MiB, the ubatch 1024, the drafter's ubatch
128 (its compute buffer 1336 instead of 1575 MiB at 256) and the vision encoder on the CPU. It is ~17-20 % slower in
generation (23 % in edits) and ~40 % slower in prompts (results above); use it only when the extra context is needed.

## Commands

```sh
cd ../benchmark
# Stop the production server, then start a test server on port 9935 with a preset or a variant of it
docker compose -f ../llama-cpp-rtx3090/docker-compose.yml stop
NAME=llama-test-cuda DOCKER_ARGS="--gpus all" uv run -m agx_ai.benchmark.llama_cpp.test_server ghcr.io/ggml-org/llama.cpp:server-cuda13-b12973 \
    ../llama-cpp-rtx3090/preset-qwen4-35b-a3b.ini ../llama-cpp/config.ini ../llama-cpp/llama-cpp.env 9935
# Serving speed with a full-context prompt, chat, depth and an image
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth image --prompt-tokens 100900 --repeat 2 --depth 6400 16000 36500 60000 100000 \
    --label "..."
# Output quality of a KV cache type (on test servers without MTP, see ../agx_ai/benchmark/README.md)
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file ../llama-cpp/llama-cpp.env \
    --tests retrieval --label "..." --reference "z2e Qwen3.8-27B quality f16 ub 512 (reference)"
docker rm -f llama-test-cuda && docker compose -f ../llama-cpp-rtx3090/docker-compose.yml start
# Raw model speed (llama bench) of a GGUF with the same build
uv run -m agx_ai.benchmark.llama_cpp.bench_container --image ghcr.io/ggml-org/llama.cpp:full-cuda13-b10689 --docker-arg=--gpus=all \
    --model /root/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF/snapshots/.../Qwen3.8-27B-UD-Q4_K_M.gguf \
    --keep-loaded --label "..." -- -ngl 999 -fa 1 -ctk q8_0 -ctv q8_0 -ub 256,512,1024,2048 -p 2048 -n 0 -d 0,16384
# Phai-A1-35B-1M: graft the MTP head of the base model, convert, quantize with mradermacher's imatrix
hf download PhaiModelLab/Phai-A1-35B-1M
hf download Qwen/Qwen3.6-35B-A3B model-00025-of-00026.safetensors model-00026-of-00026.safetensors model.safetensors.index.json
hf download mradermacher/Phai-A1-35B-1M-i1-GGUF Phai-A1-35B-1M.imatrix.gguf
uv run ../agx_ai/vllm/graft_mtp.py PhaiModelLab/Phai-A1-35B-1M Qwen/Qwen3.6-35B-A3B ~/.cache/vllm-models/Phai-A1-35B-1M-mtp
D=~/.cache/huggingface/hub/local-gguf/Phai-A1-35B-1M-MTP && mkdir -p $D
IMAGE=ghcr.io/ggml-org/llama.cpp:full-cuda13-b12242
docker run --rm --user 1000:1000 -v ~/.cache:$HOME/.cache --entrypoint python3 $IMAGE /app/convert_hf_to_gguf.py \
    ~/.cache/vllm-models/Phai-A1-35B-1M-mtp --outtype q8_0 --outfile $D/Phai-A1-35B-1M-MTP-Q8_0.gguf
docker run --rm --user 1000:1000 -v ~/.cache:$HOME/.cache --entrypoint python3 $IMAGE /app/convert_hf_to_gguf.py \
    ~/.cache/vllm-models/Phai-A1-35B-1M-mtp --mmproj --outtype f16 --outfile $D/mmproj-F16.gguf
docker run --rm --user 1000:1000 -v ~/.cache:$HOME/.cache --entrypoint /app/llama-quantize $IMAGE --allow-requantize \
    --imatrix $(readlink -f ~/.cache/huggingface/hub/models--mradermacher--Phai-A1-35B-1M-i1-GGUF/snapshots/*/Phai-A1-35B-1M.imatrix.gguf) \
    $D/Phai-A1-35B-1M-MTP-Q8_0.gguf $D/Phai-A1-35B-1M-MTP-IQ4_XS.gguf IQ4_XS 64
# The external 4B draft model (experimental): the draft GGUF, the patched image, then a test server or the compose file
hf download bartowski/Qwen3.5-4B-Qwen3.8-27B-Draft-GGUF Qwen3.5-4B-Qwen3.8-27B-Draft-IQ4_XS.gguf
docker build --build-arg CUDA_ARCHITECTURES=86 -t ghcr.io/agenttix/agx-ai/llama-cpp-draft:latest ../llama-cpp-draft
NAME=llama-test-cuda DOCKER_ARGS="--gpus all" uv run -m agx_ai.benchmark.llama_cpp.test_server ghcr.io/agenttix/agx-ai/llama-cpp-draft:latest \
    ../llama-cpp-rtx3090/preset-qwen3.8-27b-draft-4b.ini ../llama-cpp/config.ini ../llama-cpp/llama-cpp.env 9935
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit image --prompt-tokens 39460 --repeat 2 --depth 6400 16000 36500 --label "..."
# The raw speed of the draft on the CPU and on the Radeon VII (stop llama-cpp-radeon-vii first)
uv run -m agx_ai.benchmark.llama_cpp.bench_container --image ghcr.io/ggml-org/llama.cpp:server-cuda13-b12627 \
    --model /root/.cache/huggingface/hub/models--bartowski--Qwen3.5-4B-Qwen3.8-27B-Draft-GGUF/snapshots/.../Qwen3.5-4B-Qwen3.8-27B-Draft-IQ4_XS.gguf \
    -- -ngl 0 -dev none -fa 1 -p 64 -n 32 -t 8,16,24,32
uv run -m agx_ai.benchmark.llama_cpp.bench_container --image ghcr.io/ggml-org/llama.cpp:server-vulkan-b12627 \
    --model /root/.cache/huggingface/hub/models--bartowski--Qwen3.5-4B-Qwen3.8-27B-Draft-GGUF/snapshots/.../Qwen3.5-4B-Qwen3.8-27B-Draft-Q4_K_M.gguf \
    -- -ngl 99 -fa 1 -p 512 -n 64
# Qwen4-35B-A3B (build b12973): the GGUF and the vision encoder; the VRAM breakdown of a variant from llama-server's log
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --include mmproj-BF16.gguf
docker run --rm --gpus all -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub:ro --entrypoint /app/llama-server \
    ghcr.io/ggml-org/llama.cpp:server-cuda13-b12973 -m /root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/.../UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 262144 -ub 2048 -ncmoe 40 --moe-cache-mib 9700 -lm none -fit off -np 1 -lv 4 \
    --spec-type draft-mtp --spec-draft-n-max 2 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 256 2>&1 | grep -E "CUDA0 (model|KV|RS|compute)"
# Inkling 2 Mini: Unsloth's GGUFs for upstream llama.cpp (Mainline_Support/; the Radeon VII uses UD-IQ3_XXS), its
# DSpark drafter and ggml-org's vision encoder, linked with the names of the presets
hf download unsloth/Inkling-2-Mini-GGUF --include "Mainline_Support/*UD-Q4_K_XL*" "Mainline_Support/*UD-IQ3_XXS*" \
    dspark-Inkling-2-Mini-Q8_0.gguf
hf download ggml-org/Inkling-2-Mini-GGUF mmproj-Inkling-2-Mini-BF16.gguf
cd ~/.cache/huggingface/hub && mkdir -p local-gguf/Inkling-2-Mini && cd local-gguf/Inkling-2-Mini
for q in UD-Q4_K_XL UD-IQ3_XXS; do
    ln -sf ../../$(cd ../.. && ls -d models--unsloth--Inkling-2-Mini-GGUF/snapshots/*/Mainline_Support/Inkling-2-Mini-$q.gguf_file | tail -1) Inkling-2-Mini-$q.gguf
done
ln -sf ../../$(cd ../.. && ls -d models--unsloth--Inkling-2-Mini-GGUF/snapshots/*/dspark-Inkling-2-Mini-Q8_0.gguf | tail -1) dspark-Q8_0.gguf
ln -sf ../../$(cd ../.. && ls -d models--ggml-org--Inkling-2-Mini-GGUF/snapshots/*/mmproj-Inkling-2-Mini-BF16.gguf | tail -1) mmproj-BF16.gguf
```
