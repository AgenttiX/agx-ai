# Gemma 4 E4B on the ThinkPad L14 Gen 5 (iGPU or NPU)

Runs Gemma 4 E4B on the ThinkPad L14 Gen 5 (Intel Core Ultra 5 125U) with the stock OpenVINO Model Server (OVMS),
on the iGPU (default) or on the NPU (Meteor Lake NPU 3720).
Both run the QAT version (quantization-aware trained by Google for 4-bit weights), which
[convert_gemma4_qat.py](../agx_ai/openvino/convert_gemma4_qat.py) converts to symmetric INT4 on the first start, as
there is no OpenVINO version of it ([see below](#qat-version-on-the-igpu-2026-11-30)): with a group size of 64 for the
iGPU and 128 for the NPU ([see below](#qat-version-on-the-npu-2026-12-01)), which cannot run the official model.
The converter runs in a container ([../openvino-npu-convert](../openvino-npu-convert)),
and two NPU settings work around compiler bugs (see below).

| Model | Device | Context | GPU/NPU memory | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|---|
| Gemma 4 E4B QAT ([google/gemma-4-E4B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized)), INT4_SYM group 64 ([convert_gemma4_qat.py](../agx_ai/openvino/convert_gemma4_qat.py)) | **iGPU (default)** | 30k tokens tested (2 GB KV cache, ~37k tokens computed) | shared RAM | 12 GB | 13.5–14.4 t/s (chat test 12.9) | 0.5 s for short prompts, 3.6 s for 778 tokens, 149 t/s at 4.1k, 117 t/s at 8.3k, 68 t/s at 16k and 50 t/s at 30k tokens (10 min) | image: 3.0 s to the first token; 79/80 arithmetic (official INT4: 76/80) |
| Gemma 4 E4B QAT, INT4_SYM group 128 ([convert_gemma4_qat.py](../agx_ai/openvino/convert_gemma4_qat.py)) | NPU (`ovms-gemma4-npu`) | prompt 1024 + answer | shared RAM | 6 GB RSS | 9.2–9.8 t/s (chat test 9.1) | 3.3 s for any prompt up to 1024 tokens (235 t/s at 778 tokens) | image: 6.0–6.3 s to the first token; 228/240 arithmetic (the previous non-QAT model: 215/240); leaves the iGPU and the CPU free |

- The iGPU generates 1.5x as fast as the NPU, gets the first token 7x sooner for short prompts and 2.5x sooner for
  images, and has no 1024-token prompt limit. The NPU leaves the iGPU and the CPU free, e.g. for
  [../llama-cpp-l14](../llama-cpp-l14), and uses less RAM.
- The best way to use the NPU at the same time is to run the embeddings there
  ([../openvino-l14-embeddinggemma2](../openvino-l14-embeddinggemma2)): the generation on the iGPU then slows
  down by 10–20 %, but by half with the embeddings on the iGPU. Splitting the model itself between the devices or
  speculative decoding with the NPU did not help, see
  [../openvino-l14/README.md](../openvino-l14/README.md#using-the-cpu-the-igpu-and-the-npu-together).
- The previous symmetric INT4 model for the NPU (not QAT) gave wrong answers on the iGPU (28/80 arithmetic questions correct,
  77/80 on the CPU), probably due to a bug of the GPU plugin with its group size of 128.
  On 2026-11-29, compiled at the start without the cache, the symmetric model gave 42/80 on the iGPU, so this is not
  the compiled-model cache bug that made Qwen3.5-9B give wrong answers ([../openvino-l14](../openvino-l14#igpu-settings)).
  The converted QAT model is also symmetric INT4, but with a group size of 64, and gave 79/80.
- The model is compiled for the iGPU at every start (~20-40 s) into an emptied cache directory, as for Qwen3.5-9B:
  loaded from the cache, the converted QAT models sometimes gave much worse answers (37–79/80), and on 2026-11-30 the
  official model too (40/80; it had given 76/80 in 4 starts with and without the cache on 2026-11-29).
- With the OVMS build of 2026-11-25 (2026-11-29), the official model on the iGPU generated 15.0–15.4 t/s for short
  prompts and 14.6 t/s in the chat test (14.5 with the build of 2026-11-19 in the same session), 129 t/s at 3.7k and
  96 t/s at 7.7k tokens.
- Compared to the previous configuration on the NPU (the third-party server
  [ryugyosoft/gemma-4-E4B-it-npu](https://huggingface.co/ryugyosoft/gemma-4-E4B-it-npu), see the Git history),
  the NPU variant generates 10 % faster, processes long prompts faster and uses a third of the RAM,
  and supports tool calls and thinking, with the same answer quality,
  but short prompts take 3.3 s instead of 0.34 s to the first token, as the NPU always processes a full
  1024-token prompt, and the third-party server also reused the KV cache of the previous turn.
- OpenVINO on the CPU ran the channel-wise INT4 version at 13.4–14.6 t/s (OpenVINO GenAI), and llama.cpp runs E4B on
  the iGPU at 7.8 t/s ([../llama-cpp-l14](../llama-cpp-l14)).
- The QAT GGUF of Google could also be served by OVMS directly, but not on the iGPU (GPU hangs, no images, endless
  thinking), see [below](#qat-version-on-the-igpu-2026-11-30).

## Hardware and software
- Computer: Lenovo ThinkPad L14 Gen 5 (Intel)
- OS: Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.0.0
- CPU: Intel Core Ultra 5 125U (Meteor Lake, 2 P-cores with HT + 8 E-cores + 2 LP E-cores)
- RAM: 32 GB (2 x 16 GB DDR5-5600 SO-DIMM), shared by the CPU, the iGPU and the NPU
- NPU: Intel AI Boost (Meteor Lake NPU 3720), kernel driver intel_vpu, user-mode driver 1.38.0 in the OVMS image
- GPU: Intel Graphics (Meteor Lake iGPU, Xe-LPG architecture, 4 Xe cores), no dedicated VRAM (uses the shared RAM),
  kernel driver i915
- OVMS 2026.5.0 (weekly build of 2026-11-25, OpenVINO 2026.5.0; updated from the build of 2026-11-19 on 2026-11-29 without a change in speed), NNCF 3.5.0 and OpenVINO 2026.5.0 in the converters (since 2026-12-22; the results below are of models converted with NNCF 3.4.0 and OpenVINO 2026.4.1)

## Usage
```sh
docker compose up -d
```
- On the first start, the `convert-qat` container downloads 32 GB to the Hugging Face cache of the host
  (`~/.cache/huggingface/hub`): the FP16 IR of the original model
  ([OpenVINO/gemma-4-E4B-it-fp16-ov](https://huggingface.co/OpenVINO/gemma-4-E4B-it-fp16-ov), 16.6 GB) and the QAT
  weights ([google/gemma-4-E4B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized),
  15.9 GB). It checks the replaced weights against the original weights
  ([google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)), of which it reads only the small tensors
  and 8 rows of each large one with HTTP range requests (240 MB, ~30 s; `--verify` downloads all 16 GB and checks
  every value, which gave the same result). It then converts the model to the Docker volume
  `openvino-l14-e4b_models` (6.5 GB) in ~2 min and exits, and OVMS compiles the model for the iGPU (~40 s).
  With the files already downloaded, the first start took 3.3 min. The downloads can be deleted after the conversion,
  but are needed again when the converter or its revisions change.
- Later starts skip the conversion (`export.json`) and compile the model for the iGPU in ~20 s.
  `docker compose up -d` restarts OVMS when the converter has run again (`depends_on` with `restart: true`).
  Update the converter image with `docker compose pull`.
- The NPU variant is started instead with `docker compose pull` and `docker compose up -d ovms-gemma4-npu`
  (stop the other one first: they use different ports, but both together were not tested). It starts the `convert` container first, which converts the
  QAT version as `convert-qat` does (the same downloads), but with a group size of 128, to the same Docker volume
  (6.0 GB; ~4 min and up to 19 GB of RAM) and exits.
  OVMS starts after it and compiles the model for the NPU in ~3.5 min (cached in the same volume, 4.4 GB),
  and later starts take 6-8 s; the answers from the cached model were the same (unlike on the iGPU).
  Later starts skip the conversion, as long as the revisions, the settings and the library versions are the same
  (`export.json`).
- The API is OpenAI-compatible at http://localhost:9931/v3 on the iGPU and http://localhost:9932/v3 on the NPU
  (also `/v1`, e.g. `/v1/chat/completions`).
  The model id is `google/gemma-4-e4b-it` (`google/gemma-4-e4b-it-npu` on the NPU).
- Thinking is off by default and can be enabled per request with `"chat_template_kwargs": {"enable_thinking": true}`.
  Thinking and tool calls are returned in the separate `reasoning_content` and `tool_calls` fields (tested on both).
  With a tool call, `content` is `"<eos>"`.
- Images are given as base64 data URLs (image URLs would need `--allowed_media_domains`).
  Two images in one request worked too (on the NPU).
- On the iGPU, prompts of up to 30k tokens work ([see below](#long-contexts-on-the-igpu-2026-12-02)). Earlier, a
  16k-token prompt with the previous (symmetric INT4, not QAT) model made the i915 driver reset the GPU ("GPU hang",
  see [../openvino-l14/README.md](../openvino-l14/README.md#igpu-settings)), after which OVMS failed every request
  until it was restarted, although it still reported itself as healthy.
  On the NPU, prompts are limited to 1024 tokens, and the answer can continue for at least 128 tokens after that.
- On the iGPU, the server uses 12 GB of RAM (`free` before and after; 13 GB with the official model). On the NPU, it uses 6 GB (RSS, 10 GB at the
  peak of the first start).
  It can run at the same time as [../openvino-l14-embeddinggemma2](../openvino-l14-embeddinggemma2):
  with embeddings computed continuously on the NPU, the generation on the iGPU slows from 13.8 to 11.5–12.9 t/s,
  but on the NPU from 8.3 to 3.9 t/s, as they share the NPU.
  Do not run this at the same time as [../llama-cpp-l14](../llama-cpp-l14)
  or [../openvino-l14](../openvino-l14), as the RAM would run out.

The converter image, which is shared with [../openvino-l14-embeddinggemma2](../openvino-l14-embeddinggemma2),
is described in [../openvino-npu-convert](../openvino-npu-convert/README.md).
The converted revisions are set in the `command` of the `convert` and `convert-qat` services in
[docker-compose.yml](docker-compose.yml).

## Performance
Measured on 2026-11-25 with [`agx_ai/benchmark/chat_stream.py`](../agx_ai/benchmark/chat_stream.py) `--no-thinking`
(the speeds, and the times to the first token for prompts of 26-29 and 775-778 tokens and for a 291-293-token
prompt with a 1280x960 image), and two ad-hoc answer checks that are not in the repository
(40 short questions of arithmetic and knowledge, and 80 seeded 2-3-digit arithmetic questions, greedy;
on the iGPU only the latter, with other seeds than on the NPU):

| Configuration | Generation | TTFT short / 778 tok. | Image | RAM (docker stats) | 40 questions | Arithmetic |
|---|---|---|---|---|---|---|
| iGPU: official INT4, 256-token chunks (the default until 2026-11-30) | 14.1–14.4 t/s | 0.5 s / 3.9 s | 2.5–2.6 s | 13 GB (`free`) | | 74-76/80 |
| iGPU: INT4_SYM group 128 (the NPU model), 512-token chunks | 13.7–14.2 t/s | 0.5 s / 3.3 s | 2.3–2.7 s | | | 28/80 (CPU: 77/80) |
| NPU: INT4_SYM group 128, OVMS 2026.5 (until 2026-12-01, then the QAT version) | 9.0–9.6 t/s | 3.3 s / 3.3 s | 6.0–6.4 s | 6 GB | 39-40/40 | 74-76/80 |
| INT4_SYM group 128, OVMS 2026.4.1 | 9.0–9.7 t/s | 5.7 s / 5.7 s | 8.3–8.6 s | 8 GB | | |
| INT4_SYM channel-wise, OVMS 2026.5 | 11.2–11.5 t/s | 2.1 s / 2.1 s | 4.8–5.1 s | 5 GB | 34/40 | |
| INT4_SYM channel-wise with AWQ and scale estimation | 11.1–11.9 t/s | 2.1 s / 2.1 s | 4.8–5.1 s | 10 GB | 38/40 | 67/80 |
| INT4_SYM group 128, prompt limit 512 (`MIN_RESPONSE_LEN` 512) | 8.8–9.0 t/s | 1.9 s / - | | | | |
| Previous: third-party server, 1024-token context | 8.2–8.5 t/s | 0.34 s / 4.3 s | 3.6–3.8 s | 15–18.5 GB | 39/40 | 75/80 |

- With the official model on the iGPU, the chat test of [`agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py)
  (`--tests chat --repeat 1`, results in `../benchmark/results/agx-l14-kubuntu.jsonl`) ran at 13.6 t/s,
  and the prompt processing slowed down from 177 t/s at 1.4k tokens to 122 t/s at 4.1k and 79 t/s at 8.5k tokens.
  The symmetric INT4 model gave the right answers to the 8 short questions of `chat_stream.py` in the first run on the
  iGPU, but only 4-5 of them in later runs, and 28/80 arithmetic questions, so the iGPU uses the official model.
- The group size of 128 was chosen for the quality on the NPU: the channel-wise quantization is 20 % faster on the NPU
  but made clearly more arithmetic mistakes, also with data-aware AWQ and scale estimation
  (64 samples of 256 tokens, 26 min and 22 GB of RAM for the compression).
  The misses in the 40 questions of the previous server and of the final run of this one were the formatting of
  H₂O as LaTeX. Each question starts with a random nonce, so repeated runs vary by a few answers
  (two runs of this configuration: 76/80 and 74/80).
- An INT4 LM head (`all_layers=True`, 10 % smaller model) was not faster than the default INT8 one.
- The prompt is always processed as a full static 1024-token graph (3.3 s), as the chunked prefill
  that would process short prompts faster (0.6 s with 256-token chunks) gives wrong output on this NPU (see below).

## QAT version on the iGPU (2026-11-30)
Google's QAT checkpoint of E4B is trained for 4-bit weights (Q4_0: symmetric, groups of 32), which llama.cpp uses
([../llama-cpp-l14](../llama-cpp-l14)), but there is no OpenVINO version of it.

**Serving the QAT GGUF directly** (OVMS can load GGUF files with the GGUF frontend of OpenVINO GenAI):
[google/gemma-4-E4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) (5.2 GB) with
`--source_model google/gemma-4-E4B-it-qat-q4_0-gguf --gguf_filename gemma-4-E4B_q4_0-it.gguf
--plugin_config '{"GGUF_READER":"FRONTEND"}'` answered 79/80 arithmetic questions on the CPU, but did not work well:
- On the iGPU, `--max_num_batched_tokens` 128 and 256 hung the GPU (i915 "context reset due to GPU hang") already with
  a 24-token prompt, 64 failed the requests, and 16 ignored the prompt (12/80, "Please provide the text..."). Only 32
  worked (79/80): 13.0–13.3 t/s, 10.6 s for 777 tokens and 83–89 t/s at 1–3.8k tokens.
- With thinking on, the answers did not stop (600 of 600 tokens, repeated answers), also with the
  `generation_config.json` of the official model (end-of-turn token 106) in the model directory.
- No images (OVMS does not load a GGUF vision encoder), and 14.7 GB of RAM (container) vs 9.2 GB.
- On the CPU: 7.2–7.5 t/s and 15 s for 777 tokens.

**Converting the QAT weights** ([convert_gemma4_qat.py](../agx_ai/openvino/convert_gemma4_qat.py), used): exporting
the BF16 checkpoint with optimum-intel would need more RAM than the laptop has, but the QAT changes only the weights,
so the converter puts them into the FP16 IR of the original model and compresses it with NNCF:
- The QAT changed all the weights of the language model (also the norms, 41 of the 42 layer scalars and both embedding
  tables), except the q and k norms, and of the vision encoder only its projection to the language model. The
  "unquantized" weights are not on a Q4_0 grid.
- The linear layers and the embeddings of the IR are named after the PyTorch weights, and the norms and layer
  scalars are unnamed constants that are found by the names of the operations that use them
  ([weight_names.py](../agx_ai/openvino/weight_names.py)). Every replaced constant is checked against the original
  checkpoint (by default only its small tensors and 8 rows of each large one, see Usage), and all 599 tensors changed
  by the QAT were replaced (875 in total). The checks are needed because the matching relies on how optimum-intel
  names the constants and operations: with another export, a QAT weight could otherwise end up in the wrong place
  and give a model that runs but answers worse.
- The embedding tables (2.8 billion values in the per-layer one) are compressed to INT8 per row by the converter in
  chunks, as NNCF would need over 20 GB of RAM for them. Each model of the IR is converted in its own process.
  The conversion takes ~2 min and ~15 GB of RAM.

Measured with fresh compiles (the cache gave wrong answers, see above), with
[`chat_stream.py`](../agx_ai/benchmark/chat_stream.py), the chat test of
[`bench_http.py`](../agx_ai/benchmark/bench_http.py) (in `../benchmark/results/agx-l14-kubuntu.jsonl`), an ad-hoc
long-prompt test (a password hidden in the middle of a repeated text, always found) and 80 arithmetic questions
(greedy). The laptop was warm from earlier tests (CPU at 75–89 °C), so the official model was measured in the same
rounds; the chat test numbers are from alternating rounds:

| Model on the iGPU | Arithmetic (per start) | Chat test | Short prompts | 3.8–3.9k-token prompt | Notes |
|---|---|---|---|---|---|
| **QAT, INT4_SYM group 64 (this)** | 79/80 in 6 of 6 starts | 12.8–13.1 t/s | 13.5–14.4 t/s, 0.5 s | 148–151 t/s | 117 t/s at 8.3k tokens |
| QAT, INT4_SYM group 32 (as Q4_0) | 74–79/80 in 9 starts | 11.9–12.3 t/s | 14.1–14.3 t/s, 0.5 s | 151–159 t/s | |
| QAT, INT4_ASYM group 32 | 77/80 in 3 of 3 starts | | 11.2–12.1 t/s, 0.5–0.7 s | | |
| Official INT4 (asymmetric, group 64, AWQ) | 76/80 (40/80 from the cache) | 13.0–13.3 t/s | 14.6–14.8 t/s, 0.5 s | 122–129 t/s | 97 t/s at 7.6k tokens |

- The QAT model with a group size of 64 answers better than the official model, generates as fast and processes
  long prompts ~20 % faster. Images (3.0 s to the first token), thinking (`reasoning_content`, stops after the
  answer) and tool calls work.
- The group size of Q4_0 (32) did not answer better and generated 8 % slower; asymmetric INT4 generated 20 % slower.
- Loaded from the compiled-model cache, the QAT models gave 62–79/80 (symmetric) and 37–77/80 (asymmetric).

## Long contexts on the iGPU (2026-12-02)
The production settings (`--cache_size 2`, 256-token chunks), compiled fresh, with an ad-hoc long-prompt test (a
password hidden in the middle of repeated text) and the retrieval test of
[`quality_http.py`](../agx_ai/benchmark/quality_http.py) (`--tests retrieval --depth 16000 24000 --lookups 12
--pairs 4 --logprobs 0`):

| Prompt | Time to the first token | Answer | Memory of the container after it |
|---|---|---|---|
| 16.0k tokens | 235 s (68 t/s) | correct | 1.9 GB anonymous, 12.1 GB GPU buffers |
| 24.0k tokens | 419 s (57 t/s) | correct | 2.3 GB, 12.4 GB |
| 30.0k tokens | 596 s (50 t/s) | correct | 2.6 GB, 12.5 GB |
| Retrieval at 16.5k and 24.5k tokens | 285 s and 556 s for 16 questions each | single lookups 24/24, two-step 3/8 | 5.7 GB, 12.5 GB |

- No GPU resets, and 79/80 arithmetic questions afterwards. The two-step questions (two facts far apart) were
  answered worse than at 5-9k tokens (21/24), while the single lookups stayed perfect.
- The 2 GB KV cache should hold ~37k tokens (computed, not tested): 56 KiB per token in f16, as 24 of the 42 layers have a cache (the other 18
  share it), 20 sliding-window layers with 2 KV heads of 256 dimensions and 4 full-attention layers with 2 of 512,
  and the sliding-window layers also keep every token.
- The anonymous memory of the server grew with the long prompts (from 1 to 5.7 GB), so with the GPU buffers it
  used up to 18 GB, besides the page cache of the model files. Do not run other large servers at the same time.

## 8-bit KV cache on the iGPU (2026-12-02)
The KV cache of the language model is kept in f16 (`KV_CACHE_PRECISION: f16` of "LLM with Paged Attention" with
`--log_level DEBUG`), as the official OpenVINO export, whose language model the converter starts from, sets it in the
model's `runtime_options` (`openvino_language_model.xml`). Without it, the iGPU would use a 4-bit cache, as for
Qwen3.5-9B ([../openvino-l14](../openvino-l14/README.md#kv-cache-precision-2026-12-02)). With
`--plugin_config '{"KV_CACHE_PRECISION":"u8"}'` (or `"i8"`, which gives the same) it is compiled with an 8-bit cache
(reported as i8). Measured with the production settings, compiled fresh for each run, with the same tests as above,
an ad-hoc long-prompt test (a password hidden in the middle of repeated text, found with both) and the retrieval test
of [`quality_http.py`](../agx_ai/benchmark/quality_http.py)
(`--tests retrieval agreement --depth 4000 8000 --agreement-depth 4000 --agreement-n-predict 256 --logprobs 0`,
results in `../benchmark/results/agx-l14-kubuntu-quality.jsonl`; OVMS returns no top log-probabilities):

| KV cache | Generation | Chat test | 3.7k / 7.7k-token prompt | Arithmetic | Retrieval at 5.4k and 9.4k tokens |
|---|---|---|---|---|---|
| **f16 (default)** | 14.0–14.8 t/s | 14.0 t/s | 23.4 s / 60.4 s (160 / 128 t/s) | 219/240 and 228/240 (two starts) | 85/88 (twice) |
| 8-bit | 14.0–14.7 t/s | 13.9 t/s | 27.7 s / 77.8 s (135 / 99 t/s) | 228/240 | **10/88**, answers identical 9/88 |

- The 8-bit cache breaks long contexts: it answered the arithmetic questions (short prompts) as well, but the
  numbers hidden in 5-9k tokens of code came back wrong or cut ("762034" for 762025, "72" for 729895), and the greedy
  outputs of the agreement test differed from the first tokens. It also processed long prompts 15-22 % slower and
  generated no faster. So the cache stays in f16.
- It saved no memory either, as `--cache_size 2` allocates 2 GB in both cases (8-bit would fit twice as many tokens):
  the GPU buffers (`shmem` in the container's `memory.stat`) grew from 7.5 GB after the start to 12.0 GB after the
  long prompts in both runs.

## QAT version on the NPU (2026-12-01)
The QAT weights converted by [convert_gemma4_qat.py](../agx_ai/openvino/convert_gemma4_qat.py) with different group
sizes, compared to the previous NPU model (the FP16 IR of the original model compressed to symmetric INT4 with a group
size of 128), each compiled fresh with the production settings, with
[`chat_stream.py`](../agx_ai/benchmark/chat_stream.py) `--no-thinking`, the chat test of
[`bench_http.py`](../agx_ai/benchmark/bench_http.py) (in `../benchmark/results/agx-l14-kubuntu.jsonl`) and 3 x 80
arithmetic questions with greedy decoding (seeds 1234, 77 and 99; not in the repository):

| Model on the NPU | Arithmetic | Chat test | Short prompts | Image | Compile |
|---|---|---|---|---|---|
| **QAT, INT4_SYM group 128 (this)** | 228/240 (78, 74, 76), the same in production and from the cache | 9.1 t/s | 9.2–9.3 t/s, 3.3 s | 6.0–6.3 s | 3.6 min |
| QAT, INT4_SYM channel-wise | 216/240 (77, 69, 70) | 10.5 t/s | 10.5–10.7 t/s, 2.1 s | 4.9–5.1 s | 1.5 min |
| QAT, INT4_SYM group 64 (the iGPU model) | 228/240 (79, 74, 75) | 7.1 t/s | 7.2 t/s, 16.7 s | 19.5 s | 6 min |
| Previous: original weights, INT4_SYM group 128 | 215/240 (76, 69, 70) | 9.3 t/s | 9.5 t/s, 3.3 s | 6.1–6.4 s | 3.7 min |

- With the group size of 128, the QAT model answers clearly better than the previous model at the same speed.
  Thinking (stops after the answer) and tool calls work.
- Channel-wise INT4 is still 13 % faster and gets the first token 1.2 s sooner, and with the QAT weights it answers as
  well as the previous model, but worse than the QAT model with groups (as without QAT, see
  [Performance](#performance)). To use it, set `--group-size=-1` in the `convert` service.
- Retested on 2026-12-02 with 5 more seeds (1-5), as the difference of the first 3 seeds was small: the NPU is
  deterministic (the channel-wise model gave exactly the same 77, 69 and 70 and 10.4 t/s in the chat test again), and
  the group size of 128 answered better with every seed: 376/400 (70, 74, 77, 78, 77) vs 360/400 (69, 69, 72, 77, 73).
  Over all 8 seeds, 604/640 (94 %) vs 576/640 (90 %), so the group size of 128 stays.
- The group size of 64 compiles but runs slowly on this NPU, especially the prefill.

## Notes on the NPU settings
These were found by testing on 2026-11-25. The official model and the default OVMS settings fail in several ways
on NPU 3720 (Meteor Lake). The NPU plugin of OpenVINO (NPUW) has Gemma 4 support, which seems to target newer NPUs.
- [OpenVINO/gemma-4-E4B-it-int4-ov](https://huggingface.co/OpenVINO/gemma-4-E4B-it-int4-ov) has asymmetric INT4
  weights (group size 64, AWQ), and the NPU compiler rejects them ("Unsupported DequantizeOp configuration ... u4").
  OVMS 2026.4.1 (NPU driver 1.35) compiled it for over 30 min without finishing, and the 2026.5 weekly failed in 1 min.
  Hence the language model is compressed to symmetric INT4 (OpenVINO does not publish an NPU-specific `-cw-ov`
  version of E4B, only of E2B): until 2026-12-01 from the FP16 IR of the original model, now from the QAT weights
  ([see below](#qat-version-on-the-npu-2026-12-01)).
- With the default `NPUW_LLM_GENERATE_HINT` (`FAST_COMPILE`), NPUW compiles the generation model as folded,
  repeated layer subgraphs (`NPUW_UNFOLD_IREQS`), which output garbage on this NPU.
  The same happens with Intel's NPU model of E2B
  ([OpenVINO/gemma-4-E2B-it-int4-cw-ov](https://huggingface.co/OpenVINO/gemma-4-E2B-it-int4-cw-ov)),
  so it is not caused by the conversion. `BEST_PERF` compiles the model as one graph (`NPUW_ONLINE_PIPELINE` `NONE`),
  which gives the same output as the CPU. The prefill model has to be compiled as one graph too, which is set with
  `++NPUW_LLM_PREFILL_CONFIG` (`++` adds to the default configuration instead of replacing it).
  The nested configuration is given as an OpenVINO map string (`{KEY:VALUE}`), as OVMS does not accept a nested JSON
  object in `--plugin_config`. Other prefill and attention hints (`NPUW_LLM_PREFILL_HINT` `STATIC`,
  `NPUW_LLM_*_ATTENTION_HINT` `PYRAMID`, `DYNAMIC` or `HFA`) did not fix the output.
- `--max_prompt_len` above 1024 enables chunked prefill (1024-token chunks by default), which failed in all
  variants: with chunks of 1024, the NPU compiler crashed ("Destination is not inside single cluster" for a
  1536 = 1024 + 512 sliding-window buffer), and with chunks of 256 or 512, or 2048 with the default chunks,
  it compiled but the first token was garbage. The same chunked prefill on the CPU through NPUW
  (`NPUW_DEVICES` `CPU`) was correct, so the NPU computes it wrongly.
  `NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK` `NO` did not help. The OpenVINO 2027.0 nightly (2026-11-24) behaved the same.
- The third-party server works around a bug of NPU 3720 with the 512-wide attention heads of Gemma 4's
  full-attention layers by splitting them into 256-wide halves (`split_sdpa_v` in its `npu_fixes.py`).
  Applied to the IR, this was not needed with the settings above (the output matched the CPU),
  and it made the generation 10 % slower. It also needs `NPUW_LLM_OPTIMIZE_V_TENSORS` `NO`,
  as NPUW then copies the KV cache of those layers with the wrong axis ("KV slice ... out of range for extent 512").
  With the default (partitioned) prefill and 256-token chunks, the split made the chunked prefill coherent,
  but the answers still differed from the CPU, and in OVMS most short answers were empty.
- Speed and memory: `NPU_COMPILER_DYNAMIC_QUANTIZATION` for the prefill did not change anything.
  The OVMS 2026.4.1 release works with the same settings and generates as fast,
  but its prefill takes 5.7 s instead of 3.3 s, so the 2026.5 weekly build is used, pinned by its digest.
