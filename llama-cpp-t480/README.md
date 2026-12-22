# llama.cpp on the ThinkPad T480

Runs Qwen4-35B-A3B (the default of this preset) and Gemma 4 26B-A4B QAT with llama.cpp on the ThinkPad T480 (Kubuntu 26.04.1 LTS):
Intel Core i7-8550U (4 cores, 8 threads, Kaby Lake R), Intel UHD Graphics 620, 32 GB DDR4-2400 (dual channel),
NVIDIA GeForce MX150 (2 GB GDDR5, Pascal GP108, PCIe 3.0 x4, driver 580 / CUDA 13.0).
The model runs on the CPU, and the MX150 is used for the attention and for prompt processing.

| Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| `qwen/qwen4-35b-a3b`: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-IQ4_XS, q8_0 KV cache, no MTP | 41984 (ub 1024; 24576 with ub 2048: prompts 9-19 % faster) | 1868 MiB peak | ~6 GB + ~20 GB page cache (the memory-mapped GGUFs, 32 GB with the n-gram table) | chat 5.9 t/s, 5.5 / 4.8 t/s at 6.4k / 16k tokens | 60 t/s (6.4k), 54 t/s (16k), 63 t/s (23k), 51 t/s (40k) | Vision encoder on the CPU: ~99 s for a 1280x960 image. [Below](#qwen4-35b-a3b-2026-12-05). **vLLM ([`../vllm-t480`](../vllm-t480/README.md), the default) generates about twice as fast (chat 13.0 t/s) and processes prompts 1.7 times as fast (104-108 t/s) with 131072 tokens of context** (the KV cache in RAM), but takes no images. vLLM was measured with the CPU's [temperature limit and undervolt](../vllm-t480/changelog.md#the-cpus-temperature-limit-and-undervolt-2026-12-10) of 2026-12-10 (chat 10.9 t/s before), llama.cpp without them |
| `google/gemma-4-26b-a4b-qat`: [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) UD-Q4_K_XL, no MTP, loaded on request (measured with b12843) | 26624 | 1879 MiB peak | ~15.6 GB (14 GB of it page cache) | chat 5.4 t/s, 4.8 t/s at 16k tokens of context | 83 t/s (4k-token prompt), 52 t/s (25k) | Vision encoder on the CPU: ~100 s for a 1280x960 image, ~22 s for a small one. For short prompts, `no-host` generates faster, see [below](#when-this-configuration-is-faster) |
| `qwen/qwen3.6-35b-a3b`: [bartowski/Qwen_Qwen3.6-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF) IQ4_XS, no MTP (b12843) | 24576 | 1864 MiB peak | ~20 GB (the memory-mapped GGUF) | chat 7.2 t/s, 6.8 / 6.6 t/s at 6.4k / 14k tokens | 94 t/s (2.3k), 98 t/s (6.4k), 87 t/s (14k), 86 t/s (23k) | Commented out in the preset on 2026-12-05 (superseded by Qwen4). **vLLM generates 1.8 times as fast** ([`../vllm-t480`](../vllm-t480/changelog.md#qwen36-35b-a3b-2026-12-01-to-2026-12-03): chat 13.0-13.1 t/s) and processes prompts 1.0-1.25 times as fast, with as many tokens of context (24576 since 2026-12-03); [below](#qwen36-35b-a3b-2026-12-01) |

From 2026-12-01 to 2026-12-05, the laptop ran [`../vllm-t480`](../vllm-t480/README.md) instead (Qwen3.6-35B-A3B by
default). On 2026-12-05, it ran this configuration with Qwen4-35B-A3B (build b12977, `server-cuda12-v1.1.1`), and
since 2026-12-06 vLLM again: with the KV cache in RAM, vLLM holds 131072 tokens of Qwen4-35B-A3B instead of 41984,
generates it about twice as fast (chat 13.0 vs. 5.7-5.9 t/s; 10.9 before the CPU's temperature limit of 2026-12-10, with
which llama.cpp was not measured) and processes its prompts 1.7 times as fast (104-108 vs. 60 t/s;
[`../vllm-t480`](../vllm-t480/changelog.md#larger-prefill-chunks-and-the-n-gram-rows-2026-12-11)). vLLM, built for Pascal in [`../vllm-t480`](../vllm-t480/README.md),
generates 26B-A4B 1.5-1.9 times as fast (11.1 t/s, chat 10.1 t/s, with the experts on the CPU for decode) but holds
only 16384 tokens of context, and processes 4k-token prompts ~6 % slower (78.3 t/s, 2026-12-01).

- [docker-compose.yml](docker-compose.yml): the container
- [`../llama-cpp/config.ini`](../llama-cpp/config.ini): server-wide settings
- [preset.ini](preset.ini): the models and their settings (Qwen4-35B-A3B is loaded on startup, Gemma 4 26B-A4B
  when a request names it; only one fits at a time)

## Setup
```sh
docker compose up -d
```
- The model is downloaded from Hugging Face on the first start (Qwen4: ~33 GB with the vision encoder; Gemma: ~15 GB
  on its first request).
- Stop [`../vllm-t480`](../vllm-t480/README.md) first, as it uses the same port.
- The image is `server-cuda12-*` (CUDA 12.8), not the plain `server-cuda-*` or `server-cuda13` tags: CUDA 13 dropped Pascal, and the NVIDIA 580 driver,
  the last one that supports the MX150, provides only CUDA 13.0.
- The image has no native kernels for the MX150 (sm_61), so the CUDA driver JIT-compiles them from PTX on first use.
  They are cached in the `cuda-cache` volume (~50 MB), so only the first start after an image update is slow.
- Loading takes ~1.5 min. With Gemma, the llama-server process uses ~15.6 GB of RAM (14 GB of it the memory-mapped weights);
  with Qwen4, ~6 GB plus ~20 GB of page cache
  and ~1.7-1.8 GB of VRAM, so only one model fits at a time (`models-max = 1` in [`../llama-cpp/config.ini`](../llama-cpp/config.ini)).
- The MX150 must not be used by other programs (e.g. games through PRIME offload) while the model is loaded.

## When this configuration is faster
The configuration trades generation speed for prompt processing speed:
compared to running the model with the repacked (AVX2-optimized) weights on the CPU,
prompts are processed ~3.7x faster, but answers are generated ~25-30 % slower.
**This setup is faster overall when the new prompt tokens of a request are at least about 1.1x the answer length**
(measured with a 5.8k-token document; ~1.3x for short chats, see the derivation below).
This is the case for most real use: system prompts, tool definitions, documents and web search results
are usually much longer than the answer. With multi-turn chats, only the new tokens of each turn count,
as the server reuses the cached prompt.

For mostly short chats without long prompts, the alternative is to add these to the model in [preset.ini](preset.ini):
```ini
no-host = true
threads = 8
```
(the last row of the [comparison table](#chat-requests-through-the-server)).

Derivation from the table below (seconds per token = 1 / speed):
- After the 5.8k-token document: generating takes 1/5.1 - 1/6.6 = 0.045 s more per answer token,
  and the prompt takes 1/18.0 - 1/66.2 = 0.040 s less per prompt token, so the break-even is at 0.045/0.040 = ~1.1.
- Short chat: 1/5.4 - 1/7.6 = 0.054 s more per answer token vs. the same 0.040 s less per prompt token: ~1.3.
- Compared to running on the CPU only: ~1.4x for short chats (1/5.4 - 1/8.3 = 0.065 vs. 1/16.1 - 1/66.2 = 0.047),
  and faster in any case after a long prompt, as the CPU attention slows down with the context (see below).

## How the hardware is used
Gemma 4 26B-A4B has only ~4B active parameters per token, so on this CPU it generates faster than the much weaker E4B
and ~2.7x faster than the 12B (llama bench, CPU image, UD-Q4_K_XL, -fa 1):

| Model | pp512 (4 / 8 threads) | tg64 (4 / 8 threads) |
|---|---|---|
| E4B | 18.7 / 20.1 | 7.8 / 7.6 |
| 12B | 6.9 / 7.2 | 3.2 / 3.2 |
| 26B-A4B | 12 (noisy) / 19.9 | 7.4 / 8.7 |

The dense 31B (17.3 GB) would generate only ~1.5 t/s (estimated from the 12B).
The 26B-A4B weights (13.3 GiB) do not fit in the 2 GB of the MX150, so they are split as follows:

- **Q/K/V attention projections (381 MiB) and the KV cache in VRAM.** The CPU attention is slow with Gemma 4's large
  heads, so generation on the CPU slowed down by ~40 % already at a few thousand tokens of context
  (all weights in RAM: tg 6.7 t/s at depth 0, 4.1 at 2048, 3.3 at 6144; a q8_0 KV cache or flash attention off
  did not help).
- **All other weights in RAM**, in the CUDA host buffer type (the default for tensors overridden to the CPU),
  which keeps them memory-mapped from the GGUF file in their original layout (~14 GB of page cache).
  For batches of >= 32 tokens (prompt processing), llama.cpp copies them over PCIe to the MX150 and runs the
  matrix multiplications there ("op offload"), which is 3-4x faster than the CPU. The copy takes most of the time,
  so a larger `ubatch-size` is faster (pp2048 with all weights in RAM: 60 t/s with ub 512, 79 t/s with 1024,
  and 2048 did not fit in VRAM).
- **The cost:** the CPU cannot use the repacked (AVX2-optimized) Q4_0 layout for these weights, so generation is
  ~30 % slower than on the plain CPU. `no-host = true` bypasses the host buffer and repacks the weights into a copy
  in RAM, but the MX150 cannot use the repacked layout, so the prompt then runs on the CPU as well.
  The non-repacked kernels are fastest with 4 threads (tg128 6.6 t/s vs. 5.9 with 6 or 8), whereas the prompt
  processing and the repacked CPU kernels prefer 8.
- **No MTP:** speculative decoding with the MTP drafter (`spec-type = draft-mtp`, `spec-draft-n-max = 2`) does not pay
  off on this CPU, as verifying the draft tokens costs about as much as it saves (MTP vs. none, draft acceptance
  58-71 %): CPU only 7.3 vs. 8.3 t/s, all weights in RAM (host buffer) 4.9 vs. 4.7 t/s with a short prompt,
  but 3.0 vs. 3.4 t/s after a long one.

## Qwen4-35B-A3B (2026-12-05)

Qwen4-35B-A3B (`qwen4exp`: 30 Gated DeltaNet and 10 sparse-attention layers with an indexer, 4-branch
hyper-connections, an n-gram embedding table and an MTP layer) is the default since 2026-12-05. It needs b12977
(`server-cuda12-v1.1.1`); the CUDA 12 images are now tagged `server-cuda12-*`, as the plain `server-cuda-*` tags of
the new releases are CUDA 13.

**GGUF.** The non-expert weights decide what fits, as in [Qwen3.6](#qwen36-35b-a3b-2026-12-01), but this time the
other way round: Unsloth's UD-IQ4_XS keeps them 4-bit (1070 MiB), while UD-Q4_K_XL, UD-Q4_K_S and bartowski's IQ4_XS
keep the attention and Gated DeltaNet projections in Q8_0 (~1380 MiB). UD-IQ4_XS is 32 GB in two files: 20.5 GB of
weights (17 GB experts) and the 11.5 GB n-gram embedding table, which stays in RAM (`token_embd` rule) and is read
from the page cache only for the n-grams in use.

**Flash attention works** for Qwen4 on Pascal ("Flash Attention over K/V rows enabled"), unlike for Qwen3.6, so the
KV cache can be q8_0. The cache takes 25 KiB per token in f16 (KV 20 + indexer keys 5) and 13.3 KiB in q8_0, the
Gated DeltaNet state 63 MiB, and the compute buffers ~300 MiB with ub 1024 and ~600 MiB with ub 2048.

Placement and settings, `bench_http.py` through a test server (ctx 8192, ub 1024, f16 KV unless noted;
the code context is 6.4k tokens; the first base run was a fast outlier, so it was repeated):

| Variant | GPU weights | Chat tg | Code 6.4k: pp / tg | Peak VRAM | Decision |
|---|---|---|---|---|---|
| Base: `ffn_\|token_embd\|output=CPU` | 1167 MiB | 6.3, 5.5 (repeat) | 56.1 / 5.8, 49.3 / 5.4 | 1848 MiB | |
| + `hc_` (hyper-connection mixers) in RAM | 1014 MiB | 5.5 | 50.2 / 5.1 | 1696 MiB | Adopted |
| + `ssm_out` (Gated DeltaNet output projections) in RAM | 912 MiB | 5.2 | 50.0 / 5.1 | | Adopted with `hc_` |
| All Gated DeltaNet weights in RAM | | 4.7 | 52.1 / 4.8 | 1098 MiB | Rejected (-15 % chat) |
| q8_0 KV | 1167 MiB | 5.5 | 51.0 / 5.1 | | Adopted |
| **`hc_` + `ssm_out` in RAM, q8_0 KV, ub 2048, ctx 16384** | 759 MiB | 5.3 | **65.0** / 5.0 | 1766 MiB | Adopted (14.8k-token prompt: 73.9 t/s) |
| The same with MTP 2 (ub 512, as 2048 did not fit) | 780 MiB | 3.9 (acceptance 52 %) | / 4.2 (55 %) | | Rejected |

`llama bench` generation (`-ub 128 -p 0 -n 64 -r 4`, as `llama bench` reserves the logits of a whole ubatch with the
248k vocabulary and ran out of VRAM with ub 1024), in t/s at depth 0 / 4096:

| Variant | tg |
|---|---|
| Base (three runs) | 6.06 / 5.72, 6.32 / 5.87, 6.69 / 5.71 |
| `hc_` in RAM | 5.97 / 5.74 |
| `ssm_out` in RAM | 5.73 / 5.53 |
| `hc_` + `ssm_out` in RAM | 5.97 / 5.55 |
| q8_0 KV | 6.13 / 5.55 |
| All Gated DeltaNet weights in RAM | 5.40 / 5.09 |
| Base with 8 threads | 5.54 / 5.14 |

- Moving `hc_` and `ssm_out` to RAM frees 408 MiB for 0-5 % of generation speed, which pays for ubatch 2048
  (+30 % prompt speed) and the context.
- **Quality** (`quality_http.py --tests retrieval --depth 12000 --logprobs 20`, 13.4k-token context, 44 questions):

| Run | Retrieval | Mean KLD | 99 % KLD | First token KLD | Top-token flips |
|---|---|---|---|---|---|
| f16 KV, ub 1024 (reference) | 42/44 | | | | |
| f16 KV, ub 512 (noise floor) | 43/44 | 0.0206 | 0.370 | 0.0125 | 1 of 247 |
| q8_0 KV, ub 2048 | 43/44 | 0.0083 | 0.202 | 0.0078 | 1 of 247 |

  The q8_0 cache is within the noise floor (the ubatch size of the preset, 1024, does not change the results beyond
  that floor either). Qwen3.6 had 41/44 with the same questions.
- **Context with ub 2048** (the first preset of 2026-12-05, now commented out): ctx 24576 loads with 1794 MiB and
  peaks at 1872 MiB with a 23k-token prompt (68.2 t/s), ~86 MiB below the ~1958 MiB usable, like Gemma's 26624.
- **ub 1024 for more context** (the preset since 2026-12-05): the compute buffer is ~300 MiB smaller, but it grows
  with the context (353 MiB at 39936 tokens, 392 MiB at 45056; ~21 MiB per 1024 tokens with the KV cache). Loads /
  peaks with a prompt of ctx - 1500 tokens: 39936 tokens 1744 / 1820 MiB (54.8 t/s), 41984 tokens 1792 / 1868 MiB
  (51.0 t/s, three runs 48.4-51.0); 45056 tokens loaded with 1850 MiB, too much for the ~80 MiB a long prompt adds.
  The same benchmark (`--tests generation prompt chat depth edit image --repeat 2 --depth 6400 16000 --prompt-tokens
  23076`; ub 2048 in the production container, ub 1024 in a test server), in t/s:

| ubatch | Context | Generation | Chat | 23k prompt | Code 6.4k: pp / tg | Code 16k: pp / tg | Edit: pp / tg | Image | Peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | 24576 | 6.3 | 5.7 | 68.4 | 71.0 / 5.3 | 63.7 / 4.6 | 67.5 / 5.5 | 99 s | 1872 MiB |
| **1024 (the preset)** | **41984** | 6.1 | 5.9 | 62.7 | 59.8 / 5.5 | 54.2 / 4.8 | 57.2 / 5.5 | 100 s | 1868 MiB |

  ub 1024 holds 71 % more tokens for 8-16 % slower prompts; generation is the same within the noise. The image
  (1280x960, 1231 tokens) takes ~100 s with the vision encoder on the CPU. No errors in the logs.
- Compared with Qwen3.6-35B-A3B on llama.cpp (bartowski IQ4_XS, ub 2048, [below](#qwen36-35b-a3b-2026-12-01)):
  chat 5.7-5.9 vs. 7.2 t/s and prompts 60-71 vs. 86-98 t/s (probably the additional hyper-connection and indexer
  work per token and per ubatch), with up to 41984 instead of 24576 tokens of context. Qwen3.6 is commented out in
  the preset.

Commands (test server on port 9935 with a copy of the preset; `llama bench` in a fresh container):
```sh
DOCKER_ARGS="--gpus all -v llama-cpp-t480_cuda-cache:/root/.nv -e CUDA_CACHE_MAXSIZE=4294967296" \
  uv run -m agx_ai.benchmark.llama_cpp.test_server ghcr.io/ggml-org/llama.cpp:server-cuda12-v1.1.1 \
  preset-copy.ini llama-cpp/config.ini llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests generation prompt chat depth edit image --repeat 2 --depth 6400 16000 --prompt-tokens 23076 --label "..."
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file llama-cpp/llama-cpp.env \
  --tests retrieval --depth 12000 --logprobs 20 --label "..." --reference "<label of the f16 run>"
uv run -m agx_ai.benchmark.llama_cpp.bench_container --url http://localhost:9 \
  --image ghcr.io/ggml-org/llama.cpp:server-cuda12-v1.1.1 --docker-arg=--gpus=all \
  --model /root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/<rev>/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -- -ngl 99 -fa 1 -ot "ffn_|token_embd|output|hc_|ssm_out=CPU" -ub 128 -t 4 -p 0 -n 64 -r 4 -d 0,4096
```

## Update to b12843 (2026-11-30)
The image was pinned to `server-cuda-b12843`, the newest CUDA 12 image (the `server-cuda-b12844` to `b12847` images
had not been published yet). It still uses CUDA 12.8, so it works with the 580 driver.
`bench_http.py` through a test server with the same preset (ctx 24576), in t/s:

| Build | Generation (synthetic) | pp 4096 | Chat tg | 6.4k code context: pp / tg | 23k-token prompt | Peak VRAM |
|---|---|---|---|---|---|---|
| b11176 | 6.4 | 80.4 | 4.7 | 60.9 / 4.6 | 47.5 (2026-09-27) | 1797 MiB |
| b12843 | 5.5 | 82.8 | 5.3 | 68.6 / 5.0 | 52.7 | 1835 MiB |

The realistic tests (chat, code context) are 9-13 % faster; the synthetic generation test (repeated text) varies the
most between runs on this laptop (7.4 t/s in the final run below). The compute buffers grew by 38 MiB.

Other settings measured with b12843:

| Change | Result | Decision |
|---|---|---|
| `load-mode = none` (llama.cpp suggests it for tensor overrides with mmap) | chat 5.4 t/s, pp4096 82.0, 6.4k context 69.7 / 5.0: no faster, but pins 14 GB of RAM instead of the page cache (available RAM 28 -> 13 GB) | Rejected |
| ub 1536 | Out of VRAM at ctx 24576; at ctx 16384 pp4096 80.1 t/s (ub 1024: 82.8), pp 58.9 t/s for 14.9k tokens | Rejected |
| ctx 26624 (+2048) | Peak 1879 MiB with a 25.1k-token prompt (pp 51.1 t/s), as extrapolated from ~22 MiB per 1024 tokens; ~79 MiB below the ~1958 MiB usable | Adopted |
| Vision encoder F16 or F32 instead of BF16 (the CPU has no BF16 instructions) | 1280x960 image (565 tokens): BF16 100 / 102 / 99 s, F16 84 / 95 s, F32 93 s; 8/8 text answers correct after the images with each | Not adopted: ~5-10 % for a file outside the automatic download |

Final configuration (production container, `--tests generation prompt chat depth image --repeat 2 --depth 6400 16000
--prompt-tokens 25124`): generation 7.4 t/s, pp 51.6 t/s (25124 tokens), chat 5.4 t/s,
6.4k code context pp 68.4 / tg 4.8 t/s, 16k code context pp 56.6 / tg 4.8 t/s,
a 1280x960 image 100 s, peak VRAM 1879 MiB, no errors in the log.
The unload/reload cycles through the router were not repeated with this build.

The new images set `LLAMA_ARG_PORT=8080`, which overrides the port of `config.ini`, so the compose file sets it to 9931.

## Performance (2026-09-27)
Measured on 2026-09-27, build b11176 (tg = token generation, pp = prompt processing, in t/s).

### Chat requests through the server
Thinking off. "Short" = 41-token question and a ~260-token answer,
"doc" = 5777-token document with a question and a 300-token answer (the time includes both).

| Configuration | Short tg | Doc pp | Doc tg | Doc time | VRAM |
|---|---|---|---|---|---|
| CPU only (`device = none`), 8 threads | 8.3 | 16.1 | 5.0 | 412 s | - |
| All weights in host buffer (`n-gpu-layers = 0`), ub 1024 | 5.8 | 64.6 | 3.5 | 174 s | < 1.5 GiB |
| Attention on the MX150, rest in host buffer, ub 512 | 5.6 | 50.6 | 5.2 | 172 s | 1765 MiB (ctx 32768) |
| **Attention on the MX150, rest in host buffer, ub 1024 (this configuration)** | 5.4 | 66.2 | 5.1 | 145 s | 1797 MiB (ctx 24576) |
| Attention on the MX150, rest repacked (`no-host`), 8 threads | 7.6 | 18.0 | 6.6 | 367 s | 1549 MiB (ctx 32768) |

[agx_ai/benchmark/bench_http.py](../agx_ai/benchmark/README.md) with this configuration
(results in `benchmark/results/agx-t480-kubuntu.jsonl`): tg 6.7 t/s (256 tokens, short prompt),
pp 79.8 t/s (4096 tokens), peak VRAM 1797 MiB.

Image input works (the vision encoder runs on the CPU): a 103-token prompt with a 256x256 image took 13 s.
Two unload/reload cycles through the router API freed and reallocated the VRAM cleanly.

### Context size
VRAM with ub 1024 and an f16 KV cache (the MX150 has 1958 MiB free for CUDA):

| ctx-size | VRAM | Notes |
|---|---|---|
| 16384 | 1621 MiB | |
| 24576 | 1797 MiB peak | A 22.7k-token prompt: pp 47.5 t/s (8 min), tg 5.0 t/s, found a password hidden in the middle |
| 32768 | - | Needs ub 512 (1765 MiB), which makes prompts ~25 % slower |

A q8_0 KV cache would allow more context, but made generation ~10 % slower (ctx 32768, ub 512: short tg 5.1 t/s).

### Other findings
- The UHD Graphics 620 iGPU (Vulkan, `server-vulkan` image, all layers, -fa 0) is slower than this configuration
  in both respects: pp512 25.6 t/s, tg64 4.6 t/s. It shares the memory bandwidth with the CPU, so it cannot add
  generation speed, and mixing the CPU and Vulkan in one model was very slow on the ThinkPad L14
  ([../llama-cpp-l14](../llama-cpp-l14)).
- The whole non-expert part (attention, shared FFN, router, output matrix: 1323 MiB) does not fit in VRAM with
  useful compute buffers: with the MoE experts on the CPU (`n-cpu-moe`), ub 512 ran out of memory, and ub 256 gave
  pp 45 t/s and tg 6.9 t/s (8 threads, experts in the host buffer) or pp 25 t/s and tg 8.4 t/s (`no-host`),
  but left no VRAM for the context.
- Speeds vary by ~10 % between runs, and the i7-8550U runs at ~1.4-2.4 GHz and 70 °C under sustained load
  (power profile "balanced").

## Qwen3.6-35B-A3B (2026-12-01)

Measured for the comparison with [`../vllm-t480`](../vllm-t480/changelog.md#qwen36-35b-a3b-2026-12-01-to-2026-12-03), with the same layout as
Gemma 4 26B-A4B: the FFNs (routed and shared experts, routers), the embedding and the output matrices in RAM (host
buffer, copied to the MX150 for prompt processing), the attention, the Gated DeltaNet projections and the caches on the
GPU; 4 threads for generation, 8 for prompts. `bench_http.py` through a test server (b12843; prompt processing of the
6.4k-token code context, generation in chats and after it):

| GGUF | Placement | ubatch | Context | Generation | Chat | Code 6.4k: pp / tg | Long prompt | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| Unsloth UD-Q4_K_XL (non-expert weights Q8_0, ~1.2 GB on the GPU) | output in RAM | 512 (1024 did not fit) | 16384 | 7.3 t/s | 6.5 t/s | 51.4 / 6.2 t/s | 54.4 t/s (14.8k) | 1972 MiB |
| bartowski IQ4_XS (imatrix, non-expert weights 4-bit, ~0.8 GB) | output in RAM | 1024 | 16384 | 9.2 t/s | | 77.2 / 7.1 t/s | 79.4 t/s (14.8k) | 1476 MiB |
| IQ4_XS | lm_head (Q6_K, 398 MiB) on the GPU | 512 | 16384 | 8.0 t/s | | 56.5 / 7.3 t/s | 58.8 t/s (14.8k) | 1834 MiB |
| IQ4_XS | output in RAM | 2048 | 16384 | 8.6 t/s | | 97.2 / 7.0 t/s | 95.9 t/s (14.8k) | 1656 MiB |
| IQ4_XS | output in RAM | 4096 | 16384 | out of VRAM (1 GiB of compute buffers) | | | | |
| IQ4_XS | output in RAM | 2048 | 32768 | out of VRAM | | | | |
| **IQ4_XS (the preset)** | output in RAM | **2048** | **24576** | 10.0 t/s | **7.2 t/s** | 97.6 / 6.8 t/s | 86.6 t/s (23k) | **1864 MiB** |

- **The GGUF matters more than the settings**: Unsloth's UD quants (also UD-Q4_K_S and UD-IQ4_XS) and ggml-org's
  Q4_K_M keep the attention and Gated DeltaNet projections in Q8_0, which fill the 2 GB with ~1.2 GB of weights;
  bartowski's quants of the same size quantize them like the experts. The headroom made ubatch 2048 possible, which
  is what makes prompts fast here, as each ubatch copies all experts over PCIe.
- **Flash attention is disabled** for this model on Pascal ("Flash Attention over K/V rows not supported"), so the
  KV cache is F16 and the compute buffers grow with the context: 32768 tokens did not fit with ubatch 2048.
- The lm_head on the GPU did not make generation faster, but cost the ubatch.
- Final run (the preset, `--tests generation prompt chat depth edit --depth 6400 14000 --prompt-tokens 23000`):
  generation 10.0 t/s, chat 7.2 t/s (7.0-7.4), 6.4k code context pp 97.6 / tg 6.8 t/s, 14k code context pp 87.3 /
  tg 6.6 t/s, 23k-token prompt 85.6 t/s, edit pp 94.2 / tg 6.9 t/s, peak VRAM 1864 MiB.
- Quality (`quality_http.py --tests retrieval --depth 12000`): 41/44 (31/32 single, 10/12 two-step lookups); vLLM's
  round-to-nearest int4 checkpoint had 39/44 on the same questions.
- The vision encoder runs on the CPU (`no-mmproj-offload`); image input was not measured.
