# vLLM on the Steam Frame

vLLM for Gemma 4 E4B QAT on agx-frame, a Valve Steam Frame VR headset (Snapdragon 8 Gen 3, 16 GB of unified
LPDDR5X). vLLM has no backend for the Adreno 750 GPU (see
[Alternative inference engines](../llama-cpp-frame/README.md#alternative-inference-engines)), so this runs on the
CPU. It runs in rootless Podman as a Quadlet systemd user unit ([vllm.container](vllm.container)) from the image of
[Dockerfile](Dockerfile): vLLM's official arm64 CPU image (v0.34.0) with [vllm-cpu.patch](vllm-cpu.patch).
The settings are in [config.yaml](config.yaml). Measured on 2026-11-27.

| Model | Context | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|
| Gemma 4 E4B QAT (int4 bit-exact from Google's Q4_0 GGUF, int4 embeddings, W4A8) | 49152 (1 GiB KV cache, 60061 tokens) | 8.7 GiB | 10.4 t/s, chat 8.5 t/s; 7.9 t/s at 6.4k, 7.3 t/s at 16k and 6.3 t/s at 47.5k tokens of context | 68.8 t/s (2048 tokens); 51.5 t/s for a 47.5k-token prompt | **llama.cpp is better on this hardware:** on the GPU 14.6 t/s, chat 14.1 t/s, 64k context in 6.4 GiB ([../llama-cpp-frame](../llama-cpp-frame)) |

Measured with [bench_http.py](../agx_ai/benchmark/bench_http.py) (results in `../benchmark/results/agx-frame-vllm.jsonl`).
The memory is the drop of `MemAvailable` (~10.5-12.5 GiB without vLLM, with SteamVR running) when the server is up.

**Summary:**

- vLLM runs E4B on the Frame's CPU at 10.4 t/s (chat 8.5 t/s), but llama.cpp on the GPU generates 40-65 % faster
  (14.6 t/s, chat 14.1 t/s), processes short prompts 3x faster (216 t/s), answers more retrieval questions correctly
  (85 vs 80 of 88), and needs 2.3 GiB less memory for a larger context. Use
  [../llama-cpp-frame](../llama-cpp-frame); this configuration is a measured alternative. Run only one of the two.
- It needed a checkpoint and two patches: vLLM's arm64 CPU build runs int4 weights only with KleidiAI's W4A8 kernel
  (int8 activations per token), quantized embeddings have no CPU lookup, and the repacked weights kept the memory of
  the unpacked ones. See [Getting it to run](#getting-it-to-run-2026-11-27).
- vLLM's prompt processing on the CPU (KleidiAI's int8 GEMMs) is 2.6x faster than llama.cpp's CPU backend (68.6 vs
  26 t/s), and for very long prompts on par with llama.cpp on the GPU, whose ubatch is limited to 128 to avoid GPU
  hangs (47.5k tokens at 51.5 t/s vs 64k at 41.6 t/s).
- Memory is the limit: three processes with ~1 GiB of runtime each, plus the weights (~4.6 GiB) and the KV cache,
  leave ~1.8 GiB (with a ~10.5 GiB baseline; 3.4 GiB of a 12 GiB one) of `MemAvailable` with SteamVR running, less than the 3 GiB that the llama.cpp presets keep free.
  Do not run it with a VR game.
- Not possible: the GPU and the NPU, speculative decoding (MTP needs Triton, which the CPU image lacks), int8
  embeddings (not enough memory) and an int8 lm_head (no Arm kernel).

## Installation

The checkpoint is built from Google's QAT repositories with [../vllm/repack_gemma4_qat.py](../vllm/repack_gemma4_qat.py)
(~13 min, downloads 4.8 GB of GGUF and ~3.5 GB of embeddings) and converted to W4A8 with
[convert_w4a8.py](convert_w4a8.py) (~1 min), both in the image (which has `convert_w4a8.py` in `/usr/local/bin`):

```sh
mkdir -p ~/.cache/vllm-models
podman run --rm -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/.cache/vllm-models:/models \
    -v ~/Git/agx-ai/vllm:/src:ro --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    /src/repack_gemma4_qat.py --model e4b --embed-bits 4 --lm-head-bits 4 \
    --out /models/gemma-4-E4B-it-qat-q4_0-ct-embed4-head4
podman run --rm -v ~/.cache/vllm-models:/models --entrypoint convert_w4a8.py ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    --src /models/gemma-4-E4B-it-qat-q4_0-ct-embed4-head4 --out /models/gemma-4-E4B-it-qat-q4_0-ct-w4a8-embed4
mkdir -p ~/.config/containers/systemd
ln -s ~/Git/agx-ai/vllm-frame/vllm.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user stop llama-cpp; systemctl --user start vllm
journalctl --user -u vllm -f
```

The W4A8 checkpoint stores the int4 values unpacked (one per int8, 4.0 GiB for the linear layers), with symlinks to
the embeddings of the source checkpoint, so keep both directories. The server listens on port 9933 (llama.cpp:
9931) with the API key of `../llama-cpp/llama-cpp.env`; on the Frame itself, use `127.0.0.1` instead of `localhost`.
It starts in ~3.5 min (`torch.compile`; the compile cache is in the `vllm-frame-cache` volume).

Benchmarks, as in the other vLLM configurations (the test server with the patch mounted is described in
[Methods](#methods)):

```sh
uv run -m agx_ai.benchmark.bench_http --url http://127.0.0.1:9933 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat --prompt-tokens 2048 --server-config vllm-frame/config.yaml \
    --output benchmark/results/agx-frame-vllm.jsonl
```

## Hardware and OS

See [`../llama-cpp-frame/README.md`](../llama-cpp-frame/README.md#hardware-and-os): SteamOS 0.4.5, Snapdragon 8 Gen 3
(1x Cortex-X4, 5x Cortex-A720, 2x Cortex-A520; NEON, dotprod, i8mm, bf16, SVE2), 16 GB of LPDDR5X (15.3 GiB visible),
Adreno 750 (not usable by vLLM), Hexagon NPU (not usable). vLLM runs on the CPU only.

## Getting it to run (2026-11-27)

**Checkpoint.** Gemma 4 E4B has per-layer embeddings (262144 x 10752, 2.8B parameters) besides its embedding (0.67B)
and 3.9B parameters in its layers. Google's ready-made checkpoints do not fit: `google/gemma-4-E4B-it-qat-w4a16-ct`
keeps both embeddings in BF16 (11.5 GB), and `google/gemma-4-E4B-it-qat-mobile-ct` quantizes the embeddings to
2 bits and all activations to int8 (a phone format). [`../vllm/repack_gemma4_qat.py`](../vllm/repack_gemma4_qat.py)
got `--model e4b`: all linear layers (including the per-layer input gates and projections) bit-exact from Google's Q4_0
GGUF, both embeddings and the untied lm_head with round-to-nearest (the GGUF has them in Q6_K), streamed and quantized
in row chunks so that the build fits in 16 GB.

**Kernels.** vLLM's arm64 CPU build has no kernel for int4 weights with 16-bit activations (`cpu_gemm_wna16` is only
compiled for x86, RISC-V and POWER): a W4A16 checkpoint loads and then fails with `no attribute 'cpu_gemm_wna16'`.
The only int4 kernel on Arm is `Dynamic4bitLinearKernel`, which calls PyTorch's `_dyn_quant_matmul_4bit` (KleidiAI's
i8mm kernels, activations quantized to int8 per token on the fly). vLLM selects it for compressed-tensors' W4A8 int
scheme, which stores the int4 values unpacked (one per int8, as `weight`). [`convert_w4a8.py`](convert_w4a8.py)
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
5-6 of 12; few questions, so the difference is uncertain). The cause was not isolated: the likeliest one is the int4
embeddings and per-layer embeddings (llama.cpp has the GGUF's Q6_K), which int8 ones would show but do not fit in the
memory; both engines quantize the activations to 8 bits for the int4 weights. The KL divergence between the engines
is not comparable with the noise floor: the median is tiny, and a few positions disagree completely (formatting
tokens rather than the answers: the first answer tokens differ by only 0.027 on average). BF16 instead of FP16 was not
checked for quality (Gemma 4 is trained in BF16).

## Final benchmark (2026-11-27)

The final configuration ([config.yaml](config.yaml), [vllm.container](vllm.container)'s environment) in the built
image, with `bench_http.py` (depth: a code context and a question, up to 512 tokens generated):

| Test | vLLM on the CPU | llama.cpp on the GPU ([../llama-cpp-frame](../llama-cpp-frame)) |
|---|---|---|
| Generation (256 tokens) | 10.4 t/s | **14.6 t/s** (MTP 1) |
| Prompt processing (2048 tokens) | 68.8 t/s | **216 t/s** |
| Chat (18 requests, up to 512 tokens) | 8.5 t/s (8.4-8.6) | **14.1 t/s** |
| 6.4k tokens of context | prompt 66.2 t/s, generation 7.9 t/s | - |
| 16k tokens of context | prompt 62.0 t/s, generation 7.3 t/s | prompt **132 t/s**, generation **11.4 t/s** (ubatch 512) |
| Long prompt | 47.5k tokens: 51.5 t/s, then 6.3 t/s | 64k tokens: 41.6 t/s, then 7.9 t/s |
| Context, memory | 49152 tokens, 8.7 GiB | **65536 tokens, 6.4 GiB** |
| Retrieval (88 questions) | 80/88 | **85/88** |

The chat and depth generation is slower than the plain generation test: vLLM's CPU attention and the sampling of the
262144-token vocabulary add more per token as the context grows.

## Using the little cores too (2026-11-27)

Could the work be split by the speed of each core, so that the two A520 little cores help instead of holding back
every step? An analysis of the code and of the measurements above (no new benchmarks):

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

## Not tried

- int8 embeddings with a smaller KV cache (`VLLM_CPU_KVCACHE_SPACE` < 1): they did not fit even while loading.
- Prompt speed at depth with a 512 vs 1024 chunk.
- Triton for the CPU (`triton-cpu`), which would enable speculative decoding and Triton's attention.
- Building vLLM's `cpu_gemm_wna16` for Arm (W4A16 without activation quantization).
- The vision and audio towers (0.9 GiB in FP16), which would not fit next to the model.
- Dynamic scheduling of the threads (PyTorch and vLLM rebuilt) or several threads per big core, to use the little
  cores too; see [Using the little cores too](#using-the-little-cores-too-2026-11-27).

## Methods

Test servers with [`../agx_ai/benchmark/vllm/test_server.py`](../agx_ai/benchmark/vllm/test_server.py), which uses
Podman when Docker is not installed, with the stock image and the patched files mounted (the same as the Dockerfile):

```sh
D=/opt/venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/compressed_tensors
GPUS=none CACHE_VOLUME=vllm-frame-cache DOCKER_ARGS="-v $PWD/compressed_tensors_embedding.py:$D/compressed_tensors_embedding.py:ro \
    -v $PWD/compressed_tensors_w4a8_int.py:$D/schemes/compressed_tensors_w4a8_int.py:ro -e VLLM_CPU_KVCACHE_SPACE=1 \
    -e VLLM_CPU_OMP_THREADS_BIND=3-7 -e TCMALLOC_AGGRESSIVE_DECOMMIT=true" \
    uv run -m agx_ai.benchmark.vllm.test_server docker.io/vllm/vllm-openai-cpu:v0.34.0 config.yaml llama-cpp/llama-cpp.env 9933
```

or with the built image (`podman build -t vllm-frame vllm-frame`) and without the mounts. A watchdog script removed
the test container when `MemAvailable` fell below 1.5 GiB.
