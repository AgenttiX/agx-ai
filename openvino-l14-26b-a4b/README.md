# OpenVINO Model Server with Gemma 4 26B A4B on the ThinkPad L14 Gen 5

OpenVINO Model Server (OVMS) for the ThinkPad L14 Gen 5 (Intel Core Ultra 5 125U), serving Gemma 4 26B A4B on the CPU.
**[../llama-cpp-l14](../llama-cpp-l14) is the recommended server for this model**: it runs the QAT version on the
iGPU, generates faster and processes prompts 3.5x as fast. This configuration exists because OpenVINO cannot run
the QAT version or use the iGPU for this model on this laptop (see [below](#why-not-qat-or-the-igpu)).

| Model | Device | Context | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| Gemma 4 26B A4B, INT4 asymmetric, group size 128 ([OpenVINO/gemma-4-26b-a4b-it-int4-ov](https://huggingface.co/OpenVINO/gemma-4-26b-a4b-it-int4-ov), not QAT) | CPU | 28.6k tokens tested (4 GB KV cache) | 21.5 GB | 8.3–8.6 t/s for short prompts, 7.9–8.2 t/s after 780 tokens (chat test 8.0) | 1.8 s for short prompts, 21 s for 780 tokens, 35 t/s at 3.7k, 23 t/s at 15k and 19 t/s at 28.6k tokens | images too (18–19 s to the first token); 80/80 arithmetic |
| For comparison: Gemma 4 26B A4B QAT UD-Q4_K_XL with llama.cpp ([../llama-cpp-l14](../llama-cpp-l14)) | iGPU (Vulkan) | 50000 | 24.8 GB at 45.5k tokens | 8.5–9.2 t/s | 125–129 t/s at 3.5k | |

## Hardware and software
- Computer: Lenovo ThinkPad L14 Gen 5 (Intel)
- OS: Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.0.0
- CPU: Intel Core Ultra 5 125U (Meteor Lake, 2 P-cores with HT + 8 E-cores + 2 LP E-cores)
- RAM: 32 GB (2 x 16 GB DDR5-5600 SO-DIMM), shared by the CPU, the iGPU and the NPU
- GPU: Intel Graphics (Meteor Lake iGPU, Xe-LPG architecture, 4 Xe cores), no dedicated VRAM (uses the shared RAM),
  kernel driver i915 (not used by this configuration)
- NPU: Intel AI Boost (Meteor Lake NPU 3720) (not used by this configuration)
- OVMS 2026.5.0 (weekly build of 2026-11-25, OpenVINO 2026.5.0), the same image as in [../openvino-l14](../openvino-l14)

## Usage
```sh
docker compose up -d
```
- The `pull-gemma4-26b` service downloads the model from Hugging Face to `/home/mika/.cache/ovms` on the first start
  (15 GB) and writes its `graph.pbtxt` with the serving options, then exits; `ovms-gemma4-26b` waits for it.
- Every start compiles the model for the CPU (~1 min) into an emptied cache directory
  (`/home/mika/.cache/ovms/.ov_cache_gemma4_26b`), as for Qwen3.5-9B in
  [../openvino-l14](../openvino-l14#igpu-settings), where the compiled model loaded from the cache gave wrong answers.
  Whether the CPU has the same problem was not tested.
- `ovms-gemma4-26b` is restarted by `docker compose up -d` when the options of `pull-gemma4-26b` have changed
  (`depends_on` with `restart: true`).
- The API is OpenAI-compatible at http://localhost:9936/v3 (also `/v1`). The model id is `google/gemma-4-26b-a4b-it`.
- The sampling defaults (temperature 1.0, top_k 64, top_p 0.95, Google's recommendation) are in the model's
  `generation_config.json`.
- As with Gemma 4 E4B ([../openvino-l14-e4b](../openvino-l14-e4b)), thinking should be off by default and enabled per
  request with `"chat_template_kwargs": {"enable_thinking": true}`, with thinking and tool calls in `reasoning_content`
  and `tool_calls` (the `gemma4` parsers). This was not tested with this model.
- **It uses 21.5 GB of RAM** (21.4 GB of it anonymous memory: the CPU plugin unpacks the weights, unlike llama.cpp,
  which maps the GGUF file). Right after the start it uses less (~5.5 GB), as the weights are unpacked by the first
  requests. After a 28.6k-token prompt, 4.8 GB of RAM was left with a desktop session, and other programs had been
  pushed to swap. Do not run this at the same time as the other LLM servers ([../llama-cpp-l14](../llama-cpp-l14),
  [../openvino-l14](../openvino-l14), [../openvino-l14-e4b](../openvino-l14-e4b)).

## Measurements
Measured on 2026-11-29 with [`agx_ai/benchmark/chat_stream.py`](../agx_ai/benchmark/chat_stream.py) `--no-thinking`
(short prompts, a 780-token prompt and an image), the chat test of
[`agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py) (`--tests chat --repeat 1`, results in
`../benchmark/results/agx-l14-kubuntu.jsonl`), an ad-hoc long-prompt test (a password hidden in the middle of a repeated
text) and 80 arithmetic questions with greedy decoding as a check of the output (not in the repository).
The laptop was warm from earlier benchmarks, which made Qwen3.5-9B on the iGPU ~10 % slower at the same time.

| Configuration | Generation, short / 780 tokens | Time to first token, short / 780 tokens / 3.7k tokens | Notes |
|---|---|---|---|
| **CPU, default threads (this)** | 8.3–8.6 / 7.9–8.2 t/s (chat test 8.0) | 1.8 s / 21 s / 108 s (35 t/s) | 80/80 arithmetic |
| CPU, `INFERENCE_NUM_THREADS` 8 | 7.8–7.9 / 7.7–8.0 t/s | 2.0 s / 23 s / 117 s (32 t/s) | |
| CPU, `INFERENCE_NUM_THREADS` 10 | 7.5–8.4 / 8.0–8.3 t/s | 1.8 s / 21 s / 108 s (35 t/s) | |
| `--cache_size 1` | | | an empty answer at a 7.7k-token prompt (the KV cache was full) |

- `--cache_size 4` (this): a 15.3k-token prompt took 660 s to the first token (23 t/s) and a 28.6k-token prompt 1478 s
  (19 t/s); the password hidden in the middle was found in both. The 4 GB cache should hold ~30k tokens; with 1 GB, a
  7.7k-token prompt got an empty answer (`finish_reason` `stop`, no error), as the cache was full (`cache usage: 100.0%`
  in the log).

For comparison, llama.cpp on the CPU of this laptop generates this model at 12.6 t/s (`llama bench`, 8 threads)
and processes prompts at 34 t/s, and on the iGPU at 8.5–9.2 t/s and 125–129 t/s
([../llama-cpp-l14](../llama-cpp-l14/README.md)).

## KV cache precision (2026-12-02)
The CPU keeps the KV cache in u8 by default (`KV_CACHE_PRECISION: u8` of "LLM with Paged Attention" with
`--log_level DEBUG`), as the model does not set a precision in its `runtime_options` (unlike the Gemma 4 E4B export,
which sets f16). Measured with the production options and `--plugin_config '{"KV_CACHE_PRECISION":"..."}'` written
into `graph.pbtxt`, compiled fresh for each run, with the tests above, 2 x 80 arithmetic questions (seeds 1234 and
77) and the retrieval test of [`quality_http.py`](../agx_ai/benchmark/quality_http.py) (`--tests retrieval
--depth 4000 --lookups 12 --pairs 4 --logprobs 0`, results in `../benchmark/results/agx-l14-kubuntu-quality.jsonl`).
The laptop had been under load for hours and the CPU was throttling at 96–98 °C, so all speeds are lower than above
(and only comparable with each other); the default was measured again at the end:

| KV cache | Generation, short / after 780 tokens | Chat test | 780 / 3.7k / 7.7k tokens | Arithmetic | Retrieval at 4.5k tokens |
|---|---|---|---|---|---|
| **u8 (default, this)** | 8.2–8.4 / 7.4–8.1 t/s | 6.5 t/s (median 7.0) | 27–32 s / 20 / 23 t/s | 159/160 | 15/16 |
| u8 again at the end | 7.5–8.3 / 3.6–3.8 t/s | 7.8 t/s (median 7.8) | 38–39 s / 21 / 24 t/s | | |
| f16 | 6.4–8.0 / 3.8–4.1 t/s | 4.4 t/s (median 3.2) | 39–40 s / 20 / 23 t/s | 159/160 | 16/16 |
| u4 | 6.7–7.9 / 2.9–3.1 t/s | 3.9 t/s (median 3.4) | 41–43 s / 19 / 22 t/s | 156/160 | 16/16 |

- The default stays: neither f16 nor u4 was faster (the prompts were processed equally fast, and the generation
  after a long prompt slowed down as much with the default at the end, so that was the throttling), the chat test
  was slower with both, and the answers did not differ beyond one two-step retrieval question.
- The 4 GB cache would hold half as many tokens in f16 and twice as many in u4.

## Why not QAT or the iGPU
Tested on 2026-11-25 and 2026-11-29 (details in [../openvino-l14](../openvino-l14/README.md#using-the-cpu-the-igpu-and-the-npu-together)):
- There is no OpenVINO version of the QAT model on Hugging Face.
  Converting [google/gemma-4-26B-A4B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized)
  would need over 52 GB of RAM for the BF16 weights.
- OVMS can serve GGUF files directly, but its default GGUF reader failed to load Google's QAT Q4_0 GGUF
  ([google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)), and with
  the GGUF frontend (`--plugin_config '{"GGUF_READER":"FRONTEND"}'`) the CPU ran out of its 22 GB container limit while
  loading. On 2026-11-25, the frontend also ran out of memory on the iGPU, and failed to compile the MoE layers of
  Unsloth's UD-Q4_K_XL on the iGPU.
- The official INT4 model used over 20 GB of RAM while loading on the iGPU and was stopped at 4.3 GB of free RAM
  (with the OVMS build of 2026-11-19, it crashed the GPU runtime, and with `GPU_ENABLE_LARGE_ALLOCATIONS` used over
  30 GB).
