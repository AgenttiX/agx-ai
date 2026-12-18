# OpenVINO Model Server with Qwen3.5-9B on the ThinkPad L14 Gen 5

OpenVINO Model Server (OVMS) for the ThinkPad L14 Gen 5 (Intel Core Ultra 5 125U), serving Qwen3.5-9B on the iGPU,
or alternatively Qwen3-8B on the NPU (Meteor Lake NPU 3720), which cannot run Qwen3.5.
The llama.cpp server for the CPU and iGPU is in [../llama-cpp-l14](../llama-cpp-l14),
Gemma 4 E4B (also with OVMS) in [../openvino-l14-e4b](../openvino-l14-e4b),
and EmbeddingGemma 2 on the NPU in [../openvino-l14-embeddinggemma2](../openvino-l14-embeddinggemma2).
How the CPU, the iGPU and the NPU can be used together is investigated [below](#using-the-cpu-the-igpu-and-the-npu-together).

| Model | Device | Context | GPU/NPU memory | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B, INT4 asymmetric, group size 128 ([OpenVINO/Qwen3.5-9B-int4-ov](https://huggingface.co/OpenVINO/Qwen3.5-9B-int4-ov)) | **iGPU (default)** | 30k tokens tested (2 GB cache, ~60k tokens in f16) | shared RAM | 7.6 GB | 12.2–12.7 t/s (chat test 12.1), 13.1 t/s after a 30k prompt | 0.55 s for short prompts, 4.6–5.0 s for 781 tokens, 148–154 t/s at 3.7k, 163–164 t/s at 7.7k, 124–136 t/s at 14k and 100 t/s at 27k tokens (f16 KV cache) | images too (3.2–4.3 s to the first token); 80/80 arithmetic |
| Qwen3-8B, INT4 channel-wise ([OpenVINO/Qwen3-8B-int4-cw-ov](https://huggingface.co/OpenVINO/Qwen3-8B-int4-cw-ov)) | NPU (`ovms-qwen3-npu`) | prompt 8192 + answer | shared RAM | 13.6 GB | 7.3–8.0 t/s (chat test 7.3), 5.2 t/s after an 8k prompt | 5.4 s for any prompt up to 1k tokens, ~120 t/s at 8k | leaves the iGPU and the CPU free |

- Qwen3.5-9B replaced Qwen3-8B on the iGPU on 2026-11-26. It generates 10 % slower (12.1 vs 13.5 t/s in the chat
  test), but it is a newer and larger model that also reads images, uses less RAM (7.6 vs 10 GB), and processes long
  prompts about twice as fast (26.5 vs 45 s at 4k tokens, 65 vs 150 s at 8k tokens): only 8 of its 32 layers use
  full attention, the others linear attention (Gated DeltaNet) with a state of a fixed size.
- Symmetric INT4 ([convert_int4_sym.py](../agx_ai/openvino/convert_int4_sym.py)) processes long prompts 10–35 % faster
  and generates as fast, but answered slightly worse and less reliably, so the official model is kept
  ([see below](#symmetric-int4-2026-12-01)).
- The KV cache is kept in f16 instead of the iGPU's default of 4 bits since 2026-12-02: long prompts are processed
  25–50 % faster (100 vs 65 t/s at ~30k tokens), with the same answers ([see below](#kv-cache-precision-2026-12-02)).
- The iGPU generates 1.7x as fast as the NPU, and short prompts get the first token 10x sooner.
  The NPU leaves the iGPU free, e.g. for [../llama-cpp-l14](../llama-cpp-l14).
- The CPU generates Qwen3-8B at 8.5–8.9 t/s with OpenVINO, but takes 28 s for a 780-token prompt.
- llama.cpp on the CPU generates 16 t/s with Qwen3-4B Q4_K_M (see [the model comparison](#model-comparison-on-the-npu)).

## Hardware and software
- Computer: Lenovo ThinkPad L14 Gen 5 (Intel)
- OS: Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.0.0
- CPU: Intel Core Ultra 5 125U (Meteor Lake, 2 P-cores with HT + 8 E-cores + 2 LP E-cores)
- RAM: 32 GB (2 x 16 GB DDR5-5600 SO-DIMM), shared by the CPU, the iGPU and the NPU
- GPU: Intel Graphics (Meteor Lake iGPU, Xe-LPG architecture, 4 Xe cores), no dedicated VRAM (uses the shared RAM),
  kernel driver i915
- NPU: Intel AI Boost (Meteor Lake NPU 3720), kernel driver intel_vpu, user-mode driver 1.38.0 in the OVMS image
- OVMS 2026.5.0 (weekly build of 2026-11-25, OpenVINO 2026.5.0), the same image as in
  [../openvino-l14-e4b](../openvino-l14-e4b). Updated from the build of 2026-11-19 on 2026-11-29, which has the same
  OpenVINO and OpenVINO GenAI versions: the speeds of Qwen3.5-9B, Gemma 4 E4B and EmbeddingGemma 2 did not change.

## Usage
```sh
docker compose up -d
```
- The `pull-qwen35` service downloads the model from Hugging Face to `/home/mika/.cache/ovms` on the first start
  (6.3 GB) and writes its `graph.pbtxt` with the serving options, then exits; `ovms-qwen35` waits for it, and is
  restarted by `docker compose up -d` when the options of `pull-qwen35` have changed (`depends_on` with `restart: true`;
  otherwise the running server would keep the old options).
- Every start compiles the model for the iGPU (24 s) into an emptied cache directory
  (`/home/mika/.cache/ovms/.ov_cache_qwen35`, 5.8 GB), as the compiled model loaded from the cache gives wrong
  answers (see [below](#igpu-settings)). The old `.ov_cache` directory is only used by the NPU variant.
- The default sampling parameters (for requests that do not set them) are in
  [generation_config.json](generation_config.json), which is mounted over the downloaded file: Qwen's recommendation for thinking mode (temperature 1.0, top_p 0.95,
  top_k 20) without its `presence_penalty` 1.5 (see below). The downloaded file has no sampling parameters.
- The API is OpenAI-compatible at http://localhost:9931/v3 on the iGPU and http://localhost:9932/v3 on the NPU
  (also `/v1`, e.g. `/v1/chat/completions`).
  The model id is `qwen/qwen3.5-9b` (`qwen/qwen3-8b-npu` on the NPU).
- The NPU variant is started instead with `docker compose up -d ovms-qwen3-npu` (stop the other one first:
  they use different ports, but both together were not tested and would take ~21 GB of RAM).
- Thinking can be disabled per request with `"chat_template_kwargs": {"enable_thinking": false}`.
  This is recommended for interactive use, as Qwen3 and Qwen3.5 often think for over 1000 tokens.
- Thinking and tool calls are returned in the separate `reasoning_content` and `tool_calls` fields (tested with both
  models; Qwen3.5 uses the `qwen3coder` tool parser, as its tool calls are in XML).
- Images can be sent to Qwen3.5 as `image_url` content parts (base64 data URLs).
- Qwen3.5 uses 7.6 GB of RAM (`free` before and after loading; `docker stats` shows 7.2 GB, and 12.2 GB including
  the page cache after a 30k-token prompt). Qwen3-8B used 10 GB on the iGPU. Do not run this at the same time as
  [../llama-cpp-l14](../llama-cpp-l14) or [../openvino-l14-e4b](../openvino-l14-e4b): Qwen3-8B and Gemma 4 E4B
  together exhausted the 32 GB of RAM and the kernel killed the desktop session. It can run with
  [../openvino-l14-embeddinggemma2](../openvino-l14-embeddinggemma2) on the NPU.

## iGPU settings
Measured on 2026-11-25 (Qwen3-8B) and 2026-11-26 (Qwen3.5-9B) with
[`agx_ai/benchmark/chat_stream.py`](../agx_ai/benchmark/chat_stream.py) `--no-thinking`
(short prompts and a 781-token prompt), the chat test of [`agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py)
(`--tests chat --repeat 1`, six prompts with thinking, up to 512 tokens; results in
`../benchmark/results/agx-l14-kubuntu.jsonl`), an ad-hoc long-prompt test (a password hidden in the middle of
a repeated text, found in all of the tests), and 80 arithmetic questions with greedy decoding as a check of the output.
- `--cache_size 2`: with the default dynamic KV cache, prompts of a few thousand tokens stalled with Qwen3-8B: a
  3.4k-token prompt had not finished after 6 minutes, with one CPU thread at 100 % and the iGPU idle, both with
  continuous batching and with the stateful pipeline (`--pipeline_type LM`). OpenVINO GenAI without OVMS processed
  a 4.5k-token prompt in 27 s on the same iGPU. Qwen3.5 needs only 32 KiB of KV cache per token in f16 (8 layers with
  4 KV heads of 256 dimensions; 8 KiB in u4, the default of the iGPU, see [below](#kv-cache-precision-2026-12-02)),
  and the same budget also holds the linear-attention states
  (~50 MB per sequence and per prefix-cache checkpoint), so 2 GB was enough for a 30k-token prompt.
- `--max_num_batched_tokens 256`: the prompt is processed in chunks of this size. The i915 driver resets GPU jobs that
  do not finish in time (`/sys/class/drm/card1/engine/*/preempt_timeout_ms` 7500 and `heartbeat_interval_ms` 2500),
  and the kernel log showed "Fence expiration time out" for OVMS with longer jobs. With 512-token chunks, OVMS crashed
  once with a "GPU hang" (`CL_OUT_OF_RESOURCES`) with Qwen3-8B while the NPU was in use, and the prompt processing
  was not faster with either model. Gemma 4 E4B also hung once at a 16k-token prompt with 256-token chunks;
  Qwen3.5 processed a 30k-token prompt without problems.
- Prefix caching is on by default. With Qwen3.5, the linear-attention states can be reused only from checkpoints:
  the same 4.1k-token text with another question reused 2592 tokens, and the first token came after 11.9-12.3 s
  instead of 28.7-29.6 s; at 16k tokens it reused 15552 of 16149 tokens (10.3 s instead of 174 s).
  `--cache_interval_multiplier` (tested on 2026-11-29) sets how often the states are saved: with 4-16, a repeated
  4.1k-token prompt reused 4096 tokens (0.9 s) and a 16k-token prompt 16128 tokens (0.9 s instead of 10.3 s), but the
  saved states fill the cache: with multiplier 1-4 at 6.5k tokens, 8 at 16k tokens and 16 at 21k tokens (2 GB) or
  30k tokens (3 GB), the answers were empty without an error (`finish_reason` `stop`, 0 tokens), and with a 4 GB cache
  the container used over 16 GB of RAM. So the default is kept: the last ~1k tokens are recomputed (~10 s), but the
  2 GB cache holds a 30k-token prompt.
- `--max_num_seqs` 1 and 4 (default 256) did not change the speed, the RAM use or the prefix reuse.
- **No compiled-model cache** (found on 2026-11-29): when the compiled model was loaded from `--cache_dir`, the answers
  to the 80 arithmetic questions were wrong in a way that differed between starts (37, 57, 62, 67, 72, 78 and 79/80,
  e.g. "877 * 29" = 25423 or 26313), but stayed the same within a start. Compiled at the start into an empty cache
  directory, it answered 80/80 in all of 14 starts. Without any cache directory, the GPU plugin compiles the model
  differently: 78/80 in 6 of 6 starts and ~10 % slower generation in an A/B test. The weightless cache
  (`"CACHE_MODE":"OPTIMIZE_SIZE"`) gave 53-76/80 even when compiled. The compose file therefore empties the cache
  directory at every start. Gemma 4 E4B ([../openvino-l14-e4b](../openvino-l14-e4b)) seemed unaffected at first
  (76/80 with and without the cache in 4 starts), but on 2026-11-30 the official model gave 40/80 and the converted
  QAT models 37-79/80 when loaded from the cache, so it is compiled at every start too. The wrong answers of the MTP head on 2026-11-26 (see
  [below](#qwen35-9b)) were measured with the cache and may have had the same cause; MTP was not tested again.
- Sampling defaults: OVMS takes the defaults from the model's `generation_config.json` (with `top_k` 1 in it, all
  answers to an unset request were identical). With Qwen's `presence_penalty` 1.5 and `do_sample` in it, the
  penalty also applied to greedy requests (temperature 0), and `"presence_penalty": 0` in the request did not turn it
  off: 77-78/80 arithmetic answers instead of 80/80 (repeated digits are penalized). It is left out of the defaults;
  set it in the request for long thinking.
- After hours of benchmarks (the CPU package at 81 °C), the generation was ~10 % slower (10.7-10.9 t/s) than in the
  table above, in all configurations.
- The prompt processing slows down with the length of the context: with Qwen3-8B from 185 t/s at 1.4k tokens to
  57 t/s at 8.5k tokens, with Qwen3.5 from 149 t/s at 3.9k tokens to 65 t/s at 30k tokens.

| Configuration | Generation (chat test) | Short prompt | 781 tokens | 4.1k tokens | 8.5k tokens | Answers |
|---|---|---|---|---|---|---|
| **Qwen3.5-9B INT4, iGPU, continuous batching, 256-token chunks (this)** | 12.2–12.7 t/s (12.1) | 0.55 s | 4.6–5.0 s | 26.5 s (3.9k) | 65 s (8.1k), 141 s (15k), 470 s (30k) | 80/80 |
| Qwen3.5-9B, the same with 512-token chunks | | | | 26.9 s (3.9k) | 65 s (8.1k) | |
| Qwen3.5-9B with its MTP head as the draft model (see below) | 9.6–19 t/s, depending on the text | 0.6–0.75 s | 5.0 s | 28 s (3.9k) | out of memory | 5–78/80 |
| Qwen3.5-9B NF4 ([OpenVINO/Qwen3.5-9B-nf4-ov](https://huggingface.co/OpenVINO/Qwen3.5-9B-nf4-ov)) | out of memory while loading | | | | | |
| Qwen3-8B INT4 channel-wise, iGPU, 256-token chunks (until 2026-11-26) | 13.8–14.0 t/s (13.5) | 0.5 s | 4.8 s | 45 s | 150 s | |
| Qwen3-8B, the same with 512-token chunks | 14.0–14.2 t/s (13.5) | 0.5 s | 4.9 s | 48 s | 160 s | |
| Qwen3-8B, 512-token chunks, draft model on the CPU (see below) | (13.5) | | | | | |
| Qwen3-8B, 512-token chunks, draft model on the iGPU | (12.7) | | | | | |
| Qwen3-8B, stateful pipeline (OpenVINO GenAI without OVMS) | 14.5 t/s | 0.4 s | 4.3 s | 27 s (4.5k) | | |
| Qwen3-8B, NPU, `max_prompt_len` 4096 | 7.7–8.5 t/s (7.3) | 5.3 s | 5.3 s | | | |
| Qwen3-8B, CPU (OpenVINO GenAI) | 8.5–8.9 t/s | 0.7–1.3 s | 28 s | | | |

## Qwen3.5-9B
Tested on 2026-11-26 with the OVMS 2026.5 weekly build.
- **The NF4 version** ([OpenVINO/Qwen3.5-9B-nf4-ov](https://huggingface.co/OpenVINO/Qwen3.5-9B-nf4-ov), channel-wise
  NF4, made for the NPU) cannot be used on this laptop. On the iGPU, OVMS used over 20 GB of RAM while loading
  (apparently the NF4 weights are expanded to FP16, as the INT4 version of the same size needs only 7.6 GB):
  the first attempt exhausted the 32 GB of RAM and the kernel killed the desktop session, and the second was killed
  at the `docker run --memory 20g` limit (the iGPU's buffers are not counted in the container's limit, so the limit
  alone does not protect the desktop). On the NPU, the compilation failed immediately
  (`ZE_RESULT_ERROR_INVALID_ARGUMENT` from `vclAllocatedExecutableCreate4`): according to the model card, the NPU
  version is for the Core Ultra 200V and Series 3, and this is the previous generation (NPU 3720).
  The INT4 version (asymmetric, group size 128) is the same format as the Gemma 4 E4B model that works well on this
  iGPU.
- **MTP speculative decoding**: the model has a multi-token prediction head (`openvino_mtp_model.xml`), which OVMS
  uses as the draft model with `--draft_model_path` set to the model's own directory ("Draft model strategy: MTP").
  It requires `--enable_prefix_caching false` and a smaller `--max_num_seqs` (e.g. 4; the default 256 reserves more
  linear-attention states than the draft's cache can hold), and the number of draft tokens can be set per request
  (`num_assistant_tokens`) or as a default in the model's `generation_config.json` (the default is 5, which was slower
  than without MTP; 2 was the fastest). Code and long answers were generated up to 50 % faster, but the output is
  wrong: with greedy decoding the answers differ from those without MTP ("322 + 68" = "400", "80 * 86" = "70480"),
  and the number of correct answers to 80 arithmetic questions varied between server starts (5, 67 and 78/80,
  compared to 80/80 without MTP). Also, the memory grew with long prompts until the container was killed at its
  16 GB limit at an 8k-token prompt. So the MTP head is not used, and the chat test results with it were discarded.
- **MTP again on 2026-11-29**, with the model compiled at every start (see [iGPU settings](#igpu-settings)): the answers
  were right (80/80 in both starts), so the wrong answers above were probably caused by the compiled-model cache.
  With 2 draft tokens (`"num_assistant_tokens": 2` in `generation_config.json`), it generated 14.3 t/s in the chat
  test (12.7-15.4) and 16.5 t/s for long answers, compared to 10.7 t/s without MTP in the same (warm) state of the
  laptop, i.e. +33 %. But the memory still grows with the longest prompt so far and is not released: the container
  used 10.1 GB after loading, 14.4 GB after a 2k-token prompt, 15.3 GB after 4k and 16.8 GB after 6.7k tokens (~0.5 GB
  per 1k tokens), and was killed at its 16 GB limit at 8k tokens. A 30k-token prompt would exhaust the RAM of the
  laptop, and OVMS has no prompt length limit for the iGPU, so MTP is still not used. It could be used with a memory
  limit (`mem_limit`) for short prompts only, with `--draft_model_path` set to the model directory,
  `--enable_prefix_caching false` and `--max_num_seqs 4`.
## Symmetric INT4 (2026-12-01)
With Gemma 4 E4B, symmetric INT4 was as fast as or faster than asymmetric INT4 on this iGPU
([../openvino-l14-e4b](../openvino-l14-e4b/README.md#qat-version-on-the-igpu-2026-11-30)), so the language model of
[OpenVINO/Qwen3.5-9B-fp16-ov](https://huggingface.co/OpenVINO/Qwen3.5-9B-fp16-ov) was compressed to symmetric INT4
with [convert_int4_sym.py](../agx_ai/openvino/convert_int4_sym.py) (data-free, ~40 s and up to 20 GB of RAM, 16 GB
download), with the other files of the official INT4 model. Measured with fresh compiles in alternating rounds with
the official model, with [`chat_stream.py`](../agx_ai/benchmark/chat_stream.py) `--no-thinking`, the chat test of
[`bench_http.py`](../agx_ai/benchmark/bench_http.py) (in `../benchmark/results/agx-l14-kubuntu.jsonl`), an ad-hoc
long-prompt test (a password hidden in the middle, always found) and 80 arithmetic questions with greedy decoding
(seed 1234; seeds 77 and 99 once). The laptop was warm (CPU at ~86 °C), so all generation speeds are ~10 % lower than
in the summary table:

| Model on the iGPU | Arithmetic | Chat test | Short prompts | 3.7k / 7.7k / 15k / 28.6k tokens | RAM (container) |
|---|---|---|---|---|---|
| **Official INT4, asymmetric, group 128 (this)** | 80/80 in 4 starts (14 of 14 earlier); seeds 77 and 99: 76, 78 | 10.7–11.8 t/s | 10.7–12.1 t/s | 142–146 / 123–126 / 96 t/s / 65 t/s (2026-11-26) | 7.6 GB |
| INT4_SYM group 128 | 79/80 in 7 starts, 78/80 in 1, 68/80 in 1; seeds 77 and 99: 77, 75 | 10.6–10.7 t/s | 10.5–11.4 t/s | 159 / 168–169 / 115 / 85 t/s | 7.4 GB |
| INT4_SYM group 64 | 79/80 in 2 starts | 10.4–10.6 t/s | 10.5–11.6 t/s | 156–160 / 167–170 t/s | 7.4–7.5 GB |

- The symmetric INT4 processes long prompts faster (by 10 % at 3.7k tokens and 35 % at 7.7k tokens), and generates as
  fast with a group size of 128 (4 % slower with 64).
- But it answered slightly worse in every start (231/240 vs 234/240 over three seeds), once much worse (68/80 in the
  first start of the production configuration; compiled fresh, as always), and the first 28.6k-token prompt in that
  start made the i915 driver reset the GPU ("GPU hang", `CL_OUT_OF_RESOURCES`), after which Docker restarted OVMS; the
  same prompt worked after the restart (335 s instead of 470 s with the official model). The official model gave
  80/80 in all fresh starts, and the symmetric INT4 with the same group size gave wrong answers with Gemma 4 E4B on
  this iGPU ([../openvino-l14-e4b](../openvino-l14-e4b)), so the official model is kept. Worth testing again with newer
  OVMS builds; the converter is kept for that:
  `python -m agx_ai.openvino.convert_int4_sym OUTPUT --int4-repo OpenVINO/Qwen3.5-9B-int4-ov --int4-revision
  ee5a3761d4524966dd6c1f1037694ebc581cb196 --fp16-repo OpenVINO/Qwen3.5-9B-fp16-ov --fp16-revision
  c974e33b853f0a14a117184cfbc976bdffe19ec6` in the converter container (see
  [../openvino-npu-convert](../openvino-npu-convert)).

## KV cache precision (2026-12-02)
The iGPU stores the KV cache of Qwen3.5-9B in 4 bits by default (`KV_CACHE_PRECISION: u4` of "LLM with Paged
Attention" with `--log_level DEBUG`), as the model does not set a precision in its `runtime_options` (the Gemma 4 E4B
export sets f16). The precision is set with `--plugin_config '{"KV_CACHE_PRECISION":"f16"}'` (`"u8"` gives an 8-bit
cache, reported as i8). Measured with the production settings, compiled fresh for each run, with the tests above and
the retrieval test of [`quality_http.py`](../agx_ai/benchmark/quality_http.py) (`--tests retrieval agreement --depth
4000 8000 --lookups 12 --pairs 4 --agreement-depth 4000 --agreement-n-predict 256 --logprobs 0`, results in
`../benchmark/results/agx-l14-kubuntu-quality.jsonl`; OVMS returns no top log-probabilities):

| KV cache | Short prompts | Chat test | 3.7k / 7.7k / 14.3k tokens | Arithmetic (3 seeds) | Retrieval at 4.5k and 8.5k tokens |
|---|---|---|---|---|---|
| **f16 (this)** | 11.4–12.5 t/s | 11.2 t/s | 154 / 164 / 136 t/s | 234/240 (80, 76, 78) | 28/32 (answers identical 30/32), 238 s |
| u4 (default, until 2026-12-02) | 11.8–12.3 t/s | 11.4 t/s | 148 / 125 / 109 t/s | 234/240 (80, 76, 78) | 28/32, 489 s |
| u8 | 12.0–12.4 t/s | 11.1 t/s | 148 / 146 / 114 t/s | 234/240 (80, 76, 78) | 26/32 (answers identical 28/32), 363 s |

- f16 processes long prompts 25–30 % faster than the default u4 (the quantization of the cache costs time in the
  prefill) and answers the same, and the generation speed does not change, so it is used (set in `pull-qwen35`).
  The production check is [below](#production-check-of-the-f16-kv-cache).
- It needs no more memory, as `--cache_size 2` fixes the size of the cache, which holds ~60k tokens in f16
  (32 KiB per token: 8 of the 32 layers with 4 KV heads of 256 dimensions) and also the linear-attention states.
- u8 was not better than u4, and with Gemma 4 E4B it broke long contexts completely
  ([../openvino-l14-e4b](../openvino-l14-e4b/README.md#8-bit-kv-cache-on-the-igpu-2026-12-02)).
- The retrieval test was run with fewer questions and contexts than with E4B: with the defaults of 44 questions per
  context at 4k and 16k tokens, one run with u4 had not finished after 30 minutes.

### Production check of the f16 KV cache
`docker compose up -d` with the option in `pull-qwen35` (which writes it as `plugin_config` into `graph.pbtxt`):
short prompts 11.2–11.6 t/s (0.6 s to the first token), the chat test 11.2 t/s, 80, 76 and 78 of 80 arithmetic
questions, and the password found in prompts of 3.7k (148 t/s), 7.7k (163 t/s), 14.3k (124 t/s) and 27.3k tokens
(274 s, 100 t/s; u4: 61–65 t/s at 28.6–30k tokens) without a GPU hang. After the 27k-token prompt, the container
had 0.9 GB of anonymous memory and 11.7 GB of GPU buffers (`shmem` in `memory.stat`; not measured this way with u4),
plus the page cache of the model files.

## Using the CPU, the iGPU and the NPU together
Investigated on 2026-11-25 with the OVMS 2026.5 weekly build and Qwen3-8B (for Qwen3.5-9B, see [above](#qwen35-9b)). In short: no way of splitting one model between the
devices made it faster, as all of them share the same memory bandwidth, and the speculative decoding with the NPU
gives wrong output. The fastest way to use all of them is to run each model on the device that suits it best
at the same time: the LLM on the iGPU and the embeddings on the NPU.

- **Speculative decoding with the main model on the NPU** and a draft model on the CPU or the iGPU
  (`--draft_source_model OpenVINO/Qwen3-0.6B-int4-ov --draft_device CPU`, OpenVINO GenAI's stateful "FastDraft",
  which requires the NPU for one of the models): up to 2–4x faster for some prompts (19–35 t/s), but the output is
  wrong. The answers do not stop at the end of the turn ("Jupiter\n\n**Answer:**  \nJupiter..."), tokens are lost
  ("39" instead of "391"), and OVMS ignores `max_tokens`. The same happened with OpenVINO GenAI's Python API without
  OVMS, also with one draft token at a time, so the NPU computes the verification of several tokens at once wrongly,
  like the chunked prefill of Gemma 4 E4B ([../openvino-l14-e4b](../openvino-l14-e4b)).
  `NPUW_LLM_GENERATE_HINT` `BEST_PERF` failed to compile.
- **The draft model on the NPU** (Qwen3-0.6B INT8) and the main model on the CPU: 0.25 t/s, 13–21 s to the first
  token, and the same wrong end of the answers.
- **Speculative decoding on the iGPU** (continuous batching, which uses another implementation than the NPU) with
  Qwen3-0.6B INT4 as the draft model, on the CPU or on the iGPU: the output is correct, and code was generated
  50 % faster (20–22 t/s), but prose was slower (10–13 t/s), so the chat test was not faster:
  13.5 t/s with the draft on the CPU and 12.7 t/s with it on the iGPU, compared to 13.5 t/s without.
- Gemma 4's own MTP drafters (e.g. [google/gemma-4-E4B-it-assistant](https://huggingface.co/google/gemma-4-E4B-it-assistant))
  run only on the CPU and the iGPU in OpenVINO GenAI ("Gemma4 MTP stateful speculative decoding currently supports
  CPU/GPU only"). There is no exporter for them yet: the target model needs extra outputs, and the pair has to be
  stitched by hand. According to
  [openvinotoolkit/openvino.genai#4594](https://github.com/openvinotoolkit/openvino.genai/issues/4594), this
  experimental pipeline spends most of its time trimming the KV cache, and a continuous batching version is in
  development. Not tested.
- Splitting the layers of a model between the devices (`HETERO`) cannot be faster than the fastest device alone,
  as the layers run one after another and the devices share the memory bandwidth.
  The NPU plugin can offload parts of its graphs to the CPU (`NPUW_DEVICES`), but not to the iGPU.
- **Running models on different devices at the same time** (measured with Gemma 4 E4B on the iGPU and
  EmbeddingGemma 2, 500-token texts continuously): with the embeddings on the NPU, the generation slowed from
  13.8 to 11.5–12.9 t/s and the embeddings ran at 2000–2100 t/s. With the embeddings also on the iGPU, the generation
  slowed to half (6.4 t/s), and the embeddings ran at 1600–2500 t/s.
  So the NPU adds throughput when it runs another model, even though the memory bandwidth is shared.
- Embeddings on the NPU and the iGPU behind one endpoint (round robin over two servers) were not faster than the
  iGPU alone, as the NPU is 5x slower for short texts (see
  [../openvino-l14-embeddinggemma2](../openvino-l14-embeddinggemma2)).
- **Qwen3.6-35B-A3B** (tested on 2026-11-29) fails on the iGPU like Gemma 4 26B A4B (a crash while compiling, or over
  20 GB of RAM while loading), and works on the CPU (9.4–9.8 t/s, 28 t/s prompt processing at 3.7k tokens), but with
  ~23 GB of RAM, see [../openvino-l14-35b-a3b](../openvino-l14-35b-a3b).
- Gemma 4 26B A4B: only the official INT4 model on the CPU works, see [../openvino-l14-26b-a4b](../openvino-l14-26b-a4b)
  (tested again on 2026-11-29). The QAT version cannot run with OpenVINO on this laptop:
  - Google's QAT GGUFs can be loaded with the GGUF frontend of OpenVINO GenAI (preview, `GGUF_READER` `FRONTEND`),
    which supports Gemma 4 and MoE models, but the iGPU failed to compile the MoE layers of
    [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) UD-Q4_K_XL
    ("No layout format available for gathermatmul"), and with
    [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)
    it ran out of memory (over 22 GB of RAM + 8 GB of swap, limited with `docker run --memory`), as did the CPU with
    the UD-Q4_K_XL. The converted model uses a `GatherMatmul` operation of the GGUF frontend, so it cannot be saved
    as an IR for OVMS either.
    OVMS 2026.5 can serve GGUF files directly (`--gguf_filename`), but its default GGUF reader failed to load the
    Google QAT Q4_0 ("The default legacy GGUF reader failed to load this model"), and with the frontend
    (`--plugin_config '{"GGUF_READER":"FRONTEND"}'`; the environment variable has no effect in OVMS) the CPU ran out of
    its 22 GB container limit while loading (2026-11-29).
  - The official INT4 model ([OpenVINO/gemma-4-26b-a4b-it-int4-ov](https://huggingface.co/OpenVINO/gemma-4-26b-a4b-it-int4-ov),
    not QAT, 15 GB) crashed the GPU runtime while loading ("Abort was called at 90 line in file:
    .../linear_stream.h"), and with `GPU_ENABLE_LARGE_ALLOCATIONS` it used over 30 GB of RAM. With the OVMS build of
    2026-11-25, it used over 20 GB of RAM while loading on the iGPU and was stopped at 4.3 GB of free RAM.
    It works on the CPU ([../openvino-l14-26b-a4b](../openvino-l14-26b-a4b)).
    Converting the QAT weights ([google/gemma-4-26B-A4B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized))
    would need over 52 GB of RAM for the BF16 weights.
  - A draft model on the NPU would need to be much faster than the 26B A4B on the iGPU or the CPU (9–13 t/s with
    llama.cpp), which no Gemma 4 model is on this NPU (E4B: 9 t/s), and the draft model support with the NPU gives
    wrong output (see above). Use [../llama-cpp-l14](../llama-cpp-l14) for this model.

## Model comparison on the NPU
Measured on 2026-09-26 with OVMS 2026.4.0, `max_prompt_len` 4096, greedy decoding, thinking off.
TTFT = time to first token; decode = generation speed after the first token;
quality = correct answers to 8 short reasoning and knowledge questions when asked to answer with the result only
(a rough check that mostly measures following the answer format).

| Model (Hugging Face)                         | Size | Load  | Decode      | TTFT short / 1.1-1.6k | RAM   | Quality |
|----------------------------------------------|------|-------|-------------|-----------------------|-------|---------|
| OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov    | 3.8B | 21 s  | 13.5 t/s    | 3.8 s / 7.4 s         | 6 GB  | -       |
| FluidInference/qwen3-4b-int4-ov-npu          | 4B   | 25 s  | 11.3 t/s    | 3.8 s / 7.5 s         | 5 GB  | 4/8     |
| OpenVINO/Mistral-7B-Instruct-v0.3-int4-cw-ov | 7B   | 33 s  | 9.8 t/s     | 6.0 s / 11.6 s        | 6 GB  | -       |
| OpenVINO/Qwen3-8B-int4-cw-ov                 | 8B   | 30 s  | 8.1-8.7 t/s | 5.7 s / 11.1 s        | 11 GB | 4/8     |
| llmware/phi-4-npu-ov                         | 14B  | 115 s | 4.3 t/s     | 10.7 s / 20.7 s       | 11 GB | 4/8     |
| Echo9Zulu/Qwen3-14B-int4_sym-ov (group-wise) | 14B  | 100 s | 3.3 t/s     | 19.6 s / 37.7 s       | 13 GB | 6/8     |

Phi-3.5 and Mistral were run with an earlier, lenient version of the quality check: 2/4 and 3/4 correct.

- Qwen3-8B was chosen as the best balance: according to published benchmarks it is clearly smarter than the
  3.8-7B models and roughly on par with Phi-4, while generating ~2x faster than the 14B models,
  which would take minutes for a typical 500-token thinking phase.
  Qwen3-14B is the smartest option if ~3.5 t/s is acceptable.
- The load time is the NPU compilation; later starts use the compiled blobs in the cache directory.
- For comparison, llama.cpp on the CPU generates 16 t/s with Qwen3-4B Q4_K_M,
  and the NPU is several times slower than the CPU with llama.cpp's OpenVINO backend.
- llama.cpp's OpenVINO backend compiles a static graph for the whole context, which makes it unusable on the NPU
  beyond ~512 tokens of context (see [../llama-cpp-l14/README.md](../llama-cpp-l14/README.md)).
  OVMS uses OpenVINO GenAI's NPU LLM pipeline instead,
  which handles the KV cache inside the NPU model ("stateful") and processes the prompt in chunks.
  It requires models with symmetric INT4 weights, preferably channel-wise (`-cw-ov` on Hugging Face).

## NPU settings
- `GENERATE_HINT=BEST_PERF` made decoding slower (6.0 vs 8.7 t/s), and `NPUW_LLM_PREFILL_CHUNK_SIZE=256` crashed OVMS.
- `max_prompt_len` (the NPU prompt size limit) 8192: a 7987-token prompt took 66 s to the first token (~120 t/s),
  and then decoded at 5.2 t/s; short prompts are as fast as with 4096.
  The container used 13.6 GB of RAM after loading and 17.0 GB after a 7.8k-token prompt
  (docker stats, including the page cache), with 14.9 GB still available.
- `max_prompt_len` 16384 works too (a 16166-token prompt: 202 s to the first token, then 5.6 t/s,
  and it found a password hidden in the middle), but the container grew to 26.2 GB
  with only 2.7 GB of RAM left available, which risks running out of memory with a desktop session.
- These were measured with OVMS 2026.4.0. With the 2026.5 weekly build, the NPU generated at 7.7–8.5 t/s with the
  same 5.3 s to the first token (`max_prompt_len` 4096).
