# OpenVINO Model Server with Qwen3.6-35B-A3B on the ThinkPad L14 Gen 5

OpenVINO Model Server (OVMS) for the ThinkPad L14 Gen 5 (Intel Core Ultra 5 125U), serving Qwen3.6-35B-A3B on the CPU.
**This configuration is a record of what works, not one for daily use:** the model needs ~23 GB of the laptop's
32 GB of RAM, which leaves only ~5 GB next to a desktop session, and the iGPU cannot load it with OpenVINO
(see [below](#why-not-the-igpu)).

| Model | Device | Context | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B, INT4 asymmetric, group size 64 ([OpenVINO/Qwen3.6-35B-A3B-int4-ov](https://huggingface.co/OpenVINO/Qwen3.6-35B-A3B-int4-ov)) | CPU | 7.7k tokens tested (2 GB KV cache) | 22.75 GB (container) after a 3.7k-token prompt; 4.8 GB of RAM left | 9.4–9.8 t/s for short prompts, 9.4–9.6 t/s after 780 tokens | 1.8–1.9 s for short prompts, 29 s for 780 tokens, 28 t/s at 3.7k tokens | images too (16–17 s to the first token); 80/80 arithmetic |
| For comparison: Gemma 4 26B A4B, INT4, OVMS on the CPU ([../openvino-l14-26b-a4b](../openvino-l14-26b-a4b)) | CPU | 28.6k tokens tested (4 GB) | 21.5 GB | 8.3–8.6 t/s, chat test 8.0 | 35 t/s at 3.7k tokens | |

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
- Close other memory-heavy programs first, and do not run it at the same time as the other LLM servers
  ([../llama-cpp-l14](../llama-cpp-l14), [../openvino-l14](../openvino-l14), [../openvino-l14-e4b](../openvino-l14-e4b),
  [../openvino-l14-26b-a4b](../openvino-l14-26b-a4b)).
- The `pull-qwen36-35b` service downloads the model from Hugging Face to `/home/mika/.cache/ovms` on the first start
  (19 GB) and writes its `graph.pbtxt` with the serving options, then exits; `ovms-qwen36-35b` waits for it, and is
  restarted by `docker compose up -d` when the options of `pull-qwen36-35b` have changed.
- Every start compiles the model for the CPU (~1 min) into an emptied cache directory
  (`/home/mika/.cache/ovms/.ov_cache_qwen36_35b`), as for Qwen3.5-9B in
  [../openvino-l14](../openvino-l14#igpu-settings), where the compiled model loaded from the cache gave wrong answers.
  Whether the CPU has the same problem was not tested.
- The API is OpenAI-compatible at http://localhost:9937/v3 (also `/v1`). The model id is `qwen/qwen3.6-35b-a3b`.
- The sampling defaults are in the model's own `generation_config.json` (temperature 1.0, top_k 20, top_p 0.95).
- Thinking can be disabled per request with `"chat_template_kwargs": {"enable_thinking": false}`; thinking is returned
  in `reasoning_content` (the `qwen3` parser), and tool calls in `tool_calls` (the `qwen3coder` parser, as for
  Qwen3.5-9B in [../openvino-l14](../openvino-l14); tool calls were not tested with this model).
- Tested on 2026-11-30 from scratch with `docker compose up -d`: the download and the first start took 18 min
  (ready after 1097 s), then 80/80 arithmetic answers, 9.1 t/s in the chat test of
  [`bench_http.py`](../agx_ai/benchmark/bench_http.py) (`--tests chat --repeat 1`, with thinking), 9.3–10.0 t/s with
  `chat_stream.py`, thinking in `reasoning_content` (17 * 23: 769 characters of thinking, then "391"), and 21.5 GB
  (container) with 5.9 GB of RAM left. The model and its compiled cache (19 GB each) were then deleted to free the disk.

## Measurements
Measured on 2026-11-29 with a test server with the same options (`--target_device CPU`, `--cache_size 2`,
the `qwen3` and `qwen3coder` parsers, a fresh cache directory) in a container limited to 24 GB, using
[`agx_ai/benchmark/chat_stream.py`](../agx_ai/benchmark/chat_stream.py) `--no-thinking` (short prompts, a 780-token
prompt and a 327-token prompt with an image), an ad-hoc long-prompt test (a password hidden in the middle of a
repeated text, found) and 80 arithmetic questions with greedy decoding (not in the repository).
The laptop was warm from earlier benchmarks, which made Qwen3.5-9B on the iGPU ~10 % slower at the same time.

| Test | Result |
|---|---|
| Start (download excluded) | 65 s, then 19.0 GB (container) |
| Short prompts (31 tokens) | first token after 1.8–1.9 s, 9.4–9.8 t/s |
| 780-token prompt | first token after 28.7–28.9 s, 9.4–9.6 t/s |
| Image (327 prompt tokens with the image) | first token after 15.9–16.8 s, 9.2–9.3 t/s |
| 3.7k-token prompt | first token after 135 s (28 t/s); 22.75 GB (container), 4.8 GB of RAM left |
| 80 arithmetic questions, greedy | 80/80 |

- Only 10 of the 40 layers use full attention (2 KV heads of 256 dimensions), so the 2 GB KV cache should hold far
  more than the tested 3.7k tokens, but the RAM is the limit: the container grew from 19.0 GB after the start to 22.75 GB after
  the tests above, and longer prompts were not tested.
- Not tested: the model's MTP head (`openvino_mtp_model.xml`, `--draft_model_path` to the model directory). With
  Qwen3.5-9B on the iGPU, MTP gave +33 %, but its memory grew with the prompt length
  ([../openvino-l14](../openvino-l14/README.md#qwen35-9b)), for which there is no room here.

## KV cache precision (2026-12-02)
The CPU keeps the KV cache in u8 by default (`KV_CACHE_PRECISION: u8` of "LLM with Paged Attention" with
`--log_level DEBUG`), as the model does not set a precision in its `runtime_options`. Measured with the production
options and `--plugin_config '{"KV_CACHE_PRECISION":"..."}'` written into `graph.pbtxt`, compiled fresh for each run
in a container limited to 25 GB, with the tests above, the chat test of
[`bench_http.py`](../agx_ai/benchmark/bench_http.py), 2 x 80 arithmetic questions (seeds 1234 and 77) and the
retrieval test of [`quality_http.py`](../agx_ai/benchmark/quality_http.py) (`--tests retrieval --depth 2000
--lookups 8 --pairs 2 --logprobs 0`, ~26 min per run, as every question processed the whole prompt again; results in
`../benchmark/results/agx-l14-kubuntu-quality.jsonl`). The laptop had been under load for hours and the CPU was
throttling at 96–98 °C, so all speeds are lower than above, and each setting was measured twice:

| KV cache | Generation, short / after 780 tokens | Chat test | 780 / 3.7k / 7.7k tokens | Arithmetic | Retrieval at 2.3k tokens | Container |
|---|---|---|---|---|---|---|
| **u8 (default, this)** | 7.2–8.8 / 3.8–4.4 t/s | 6.0 t/s (median 6.0); crashed in the second run | 53–55 s / 16 / 16 t/s | 159/160 | 10/10 | 23.0 GB |
| f16 | 6.9–9.5 / 3.2–3.9 t/s | 7.3 and 8.9 t/s (medians 8.3 and 9.0) | 54–56 s / 16 / 16 t/s | 159/160 | 10/10 | 23.7–24.2 GB |
| u4 | 6.7–9.6 / 3.7–4.5 t/s | 8.6 and 8.6 t/s (medians 8.4 and 8.4) | 52–55 s / 16 / 16 t/s | 160/160 | 10/10 | 22.5–23.2 GB |
| Alternating u8 and u4 (12 requests each) | | 4.0 vs 4.7 t/s (medians 3.8 vs 3.7) | | | | |

- The default stays: the prompts were processed equally fast with every setting and the answers were the same. The
  chat test looked faster with f16 and u4, but the speed of single requests jumped between ~3.5 and ~9 t/s with the
  state of the throttled laptop, and when u8 and u4 were run one after the other in the same state, they were
  equally fast. f16 also used the most RAM, of which there is little left.
- In the second run with the default, OVMS crashed (SIGSEGV in `libopenvino_intel_cpu_plugin.so`) during the chat
  test after the 7.7k-token prompt; it was the only crash in 9 starts of this model on that day, so it is not clear whether it
  depends on the setting.
- Prompts of 7.7k tokens worked with every setting (the container at 22.5–24.2 GB, 5.2–6 GB of RAM left).

## Why not the iGPU
Tested on 2026-11-29 with the same OVMS build, under a watchdog that stops the server below ~5 GB of free RAM
(the iGPU's memory is not limited by the container's memory limit):
- Default settings: the compilation crashed ("stack smashing detected") with 22.8 GB of RAM still free.
- `--plugin_config '{"GPU_ENABLE_LARGE_ALLOCATIONS":"YES"}'`, or no cache directory: it got further, but used over
  20 GB of RAM while loading and was stopped (at 3.3 and 5.0 GB of free RAM).

Gemma 4 26B A4B failed on the iGPU in the same way ([../openvino-l14-26b-a4b](../openvino-l14-26b-a4b/README.md#why-not-qat-or-the-igpu)),
while the dense models in the same INT4 format (Qwen3.5-9B, Gemma 4 E4B) work, so the problem seems to be how the GPU
plugin of OpenVINO 2026.5 loads large MoE models.
