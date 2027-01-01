# vLLM on the Steam Frame

vLLM configurations for agx-frame, a Valve Steam Frame VR headset (Snapdragon 8 Gen 3, 16 GB of unified LPDDR5X). They
run in rootless Podman as Quadlet systemd user units:

- [`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml) with [`vllm-qwen4.container`](vllm-qwen4.container):
  Qwen4-35B-A3B with 131072 tokens of context, its experts read from the SSD, text only
- [`config.yaml`](config.yaml) with [`vllm.container`](vllm.container): Gemma 4 E4B QAT with images, audio and video
- [`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml), mounted in `vllm.container` instead of `config.yaml`:
  Gemma 4 E2B QAT with 131072 tokens of context, images, audio and video

vLLM has no backend for the Adreno 750 GPU, so the models run on the CPU, and the matrix products of prompts partly on
the GPU, through Vulkan shaders of this repository ([vulkan_gemm](vulkan_gemm/README.md)). The image
`ghcr.io/agenttix/agx-ai/vllm-frame` is built from the [Dockerfile](Dockerfile): vLLM's official arm64 CPU image
(v0.36.0) with [vllm-cpu.patch](vllm-cpu.patch) and the extensions of this directory.

Only one server fits in the memory at a time, also counting [`../llama-cpp-frame`](../llama-cpp-frame/README.md). Do
not run them next to a VR game. **vLLM or llama.cpp?**

- **Gemma 4 E4B:** vLLM is faster (chat 19 vs 14.1 t/s, 16k-token prompts 487-498 vs 133 t/s), but llama.cpp needs
  ~2 GiB less memory and holds 64k tokens. It is the choice when memory is short.
- **Qwen4-35B-A3B:** vLLM generates ~6 times as fast as llama.cpp on the CPU with the GGUF memory-mapped (chat
  1.0-1.4 t/s, prompts 24 t/s, measured on 2026-12-06).

The measurements behind the settings, with the earlier configurations, are in the [changelog](changelog.md), and the
next tasks in the [TODO](TODO.md).

## Summary (2026-12-23)

"Chat" and "edits" are tests of [`bench_http`](../agx_ai/benchmark/README.md), whose results are in
`../benchmark/results/agx-frame-vllm.jsonl`. RAM is the drop of `MemAvailable` when the server is up. The Gemma 4
numbers are from 2026-12-06 to 2026-12-10 with vLLM v0.34.0, chat and edits from 2026-12-23 with v0.35.0. v0.35.0 and
v0.36.0 were each as fast as the version before in shorter comparisons ([v0.35.0](changelog.md#vllm-v0350-2026-12-11),
[v0.36.0](changelog.md#vllm-v0360-2027-01-01)). On 2027-01-01, Qwen4's chats reached only 6.8-7.5 t/s with both versions,
for an unknown reason ([TODO](TODO.md)).

| Model | Context | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|
| Qwen4-35B-A3B, int4, experts on the SSD, NVFP4 KV cache, n-gram drafts | **131072** (137029 tokens in 1088 MiB) | ~9.2-9.6 GiB, at least 1.4 GiB left at 120k-130k tokens | chat **9.0-9.2 t/s**, edits **18.8-19.6 t/s**, 8.3 / 8.5 / 7.6 t/s at 6.4k / 16k / 129.5k tokens | **187 t/s** (4k), 134 / 127 t/s at 6.4k / 16k, 139 t/s over 129.5k tokens (16 min) | Text only. Reads the SSD all the time while generating |
| Gemma 4 E4B QAT q4_0 (bit-exact from Google's GGUF), int4 embeddings, MTP | 49152 (55610 tokens in 0.5 GiB) | 8.4-8.7 GiB, ~1.05-1.1 GiB left during a 47k-token prompt | chat **18.9-19.8 t/s**, edits **58-61 t/s** (44 t/s after 32k tokens of code), 15.3-15.4 / 14.0 / 12.3 t/s at 16k / 32k / 47k tokens | **556-560 t/s** (2k), 487-498 t/s at 16k, 413-419 t/s at 40k | Image (1280x960) 6.4 s, 30 s of audio ~1.2 s in the tower, 16-frame video ~19 s |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP | 131072 (137696 tokens in 0.43 GiB) | 8.6 GiB, ~1.3 GiB left during a 129k-token prompt | chat **28.2-29.3 t/s**, edits **97-99 t/s** (65 t/s after 32k tokens of code), 23.5-23.9 / 22.7-23.0 / 19.7 t/s at 8k / 16k / 32k tokens | **1574-1617 t/s** (2k), 1285-1349 t/s at 16k | Faster than E4B, but answers fewer retrieval questions. Image 5.2 s |

**Quality** (retrieval questions, and the KL divergence of the answers' log-probabilities):

- **Qwen4-35B-A3B:** 79 of 88 questions at 8k and 28k tokens (BF16 KV cache: 80-81), 12 of 12 at 60k and 20 of 20 at
  120k. In these questions, the NVFP4 KV cache moves the answers no more than a second identical server does. In long
  answers, it moves them slightly away from the BF16 cache's (mean KLD 0.067-0.072 instead of 0.058-0.061 against a
  BF16 reference; [in the changelog](changelog.md#qwen4-35b-a3b-the-attention-and-the-indexer-at-long-contexts-2026-12-22)). While decoding,
  uncached experts with a router weight below 0.05 are skipped, which is at the noise floor too
  ([in the changelog](changelog.md#qwen4-35b-a3b-the-read-ahead-after-the-awaited-reads-openmps-spin-2026-12-12)).
- **Gemma 4 E4B:** 80-86 of 88 (llama.cpp: 85). **Gemma 4 E2B:** 74-75 of 88.

**Known issue:** in one early run of Qwen4-35B-A3B at 120k tokens, one of six follow-up requests found no prefix cache
and computed the whole context again (more than 9 minutes). It has not come back in 24 more requests
([in the changelog](changelog.md#qwen4-35b-a3b-an-nvfp4-kv-cache-for-131072-tokens-2026-12-21)).

## Hardware and OS

- **OS:** SteamOS 0.4.5
- **CPU:** Snapdragon 8 Gen 3: 1x Cortex-X4, 5x Cortex-A720, 2x Cortex-A520 (NEON, dotprod, i8mm, bf16, SVE2). The
  cluster reads at most 42-44 GB/s from the RAM.
- **RAM:** 16 GB of LPDDR5X, shared by the CPU and the GPU (15.3 GiB visible, ~77 GB/s peak)
- **GPU:** Adreno 750, used through Vulkan (Turnip) for prompts only. Decoding on it would not be faster.
- **NPU:** Hexagon, not usable
- **SSD:** UFS, 2.5-3 GB/s with parallel direct reads

More in [`../llama-cpp-frame/README.md`](../llama-cpp-frame/README.md#hardware-and-os).

The CPU reaches 80-95 °C in long prompts and then lowers its clocks. What only root could change is in
[ROOT_LEVERS.md](ROOT_LEVERS.md). Prompts are 5-17 % slower when `MemAvailable` falls to ~1.1 GiB
([in the changelog](changelog.md#qwen4-35b-a3b-the-rest-of-a-prompt-chunk-2026-12-16)).

## Setup

Build the [checkpoint](#checkpoints) first. Then install the unit of the model, here Qwen4-35B-A3B (Gemma 4:
`vllm.container` and `vllm`):

```sh
mkdir -p ~/.config/containers/systemd
ln -s ~/Git/agx-ai/vllm-frame/vllm-qwen4.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user stop llama-cpp vllm; systemctl --user start vllm-qwen4
journalctl --user -u vllm-qwen4 -f
```

The server listens on port 9932 (llama.cpp: 9931) with the API key of `../llama-cpp/llama-cpp.env`. On the Frame itself,
use `127.0.0.1` instead of `localhost`, as Podman's port forwarding resets connections to `::1`. The first start
compiles the model; the compile cache is kept in a volume (Gemma 4 then starts in ~3.5 min).

For E2B, mount its configuration in `vllm.container` instead of `config.yaml`, and set `FRAME_MTP_LONG_MAX_LEN=8192`.

## Optimizations in use

The variables are in the units, the rest in the configurations, each with comments on the reasons.

**All models:**

- **5 threads on the big cores** (`VLLM_CPU_OMP_THREADS_BIND=3-7`): the little cores would hold back every step
  ([in the changelog](changelog.md#using-the-little-cores-too-2026-11-27)).
- **Int4 weights with int8 activations** (W4A8, KleidiAI's kernels), the only int4 format with a kernel on Arm.
- **The GPU for prompts** (`VLLM_FRAME_VK=1`): the int4 matrix products run on the GPU and the CPU at the same time,
  from the same copy of the weights ([in the changelog](changelog.md#prompt-processing-on-the-gpu-2026-12-01)).
- **Less memory:** the model in the engine core's process (`VLLM_CPU_WORKER_IN_ENGINE_CORE=1`), one renderer thread and
  `TCMALLOC_AGGRESSIVE_DECOMMIT` ([in the changelog](changelog.md#memory-of-the-python-processes-2026-12-02)).

**Qwen4-35B-A3B** (the code is described in [qwen4](qwen4/README.md)):

- **The experts from the SSD** (18.4 GB) through a 5 GB cache of whole experts, with the next layer's likely experts
  read ahead. The n-gram table (41 GB) and the token embedding are memory-mapped.
- **NVFP4 KV cache**, Qwen4's own QAT format: 288 instead of 1024 bytes per head and token. Its blocks hold 3840 tokens,
  so `prefix-match-unit: 384` keeps the prefix-cache hits fine-grained.
- **Decoding in C++:** one op per layer instead of ~20 small ones
  ([in the changelog](changelog.md#qwen4-35b-a3b-decoding-steps-without-the-compiled-graph-2026-12-11)), and n-gram
  drafts of up to 15 tokens when they pay off by the measured cost of verifying them
  ([in the changelog](changelog.md#qwen4-35b-a3b-up-to-15-n-gram-drafts-2026-12-23)). The configuration needs an image
  built after 2026-12-23: older ones do not roll back the recurrent states of such long steps.
- **Prompts in 2304-token chunks**, with about half of the experts' products and the hyper-connections on the GPU
  ([in the changelog](changelog.md#qwen4-35b-a3b-a-cache-policy-for-prompts-2304-token-chunks-and-a-gpu-share-of-the-experts-2026-12-14)),
  and the Gated DeltaNet and the sparse attention with BF16 matrix instructions.

**Gemma 4:**

- **Speculative decoding** with Google's MTP drafter, up to 7 tokens, fewer when it is unsure
  ([in the changelog](changelog.md#up-to-7-drafted-tokens-and-openmp-in-the-vulkan-extension-2026-12-05)). While a
  request copies from its context, as in edits, up to 31 tokens of the text copied from instead
  ([in the changelog](changelog.md#gemma-4-n-gram-drafts-while-a-request-copies-2026-12-23)).
- **int8 KV cache** with its own attention kernel ([cpu_attn_quant](cpu_attn_quant/README.md)).
- **Fast prefill:** the KV-shared layers skip the prompt tokens that are not sampled.
- **Vision and audio towers** on the CPU, 0.9 GiB. Without the audio tower (`limit-mm-per-prompt: {"audio": 0}`),
  0.45 GiB more stays free.

## Checkpoints

All are written to `~/.cache/vllm-models`. Stop the server first, as the conversions need its memory.

**Qwen4-35B-A3B:** the download (64 GB) and the conversion are in the comments of
[`vllm-qwen4.container`](vllm-qwen4.container). [`convert_qwen4.py`](../agx_ai/vllm/frame/convert_qwen4.py) keeps the
int4 values of [processreap's GPTQ checkpoint](https://huggingface.co/processreap/Qwen4-35B-A3B-W4A16) exactly. The
n-gram table and the embedding stay in the Hugging Face cache, so keep that too.

**Gemma 4 E4B:** built from Google's QAT repositories (~13 min, downloads 4.8 GB of GGUF and ~3.5 GB of embeddings) and
converted to W4A8 (~1 min). The second checkpoint links to the embeddings of the first, so keep both:

```sh
mkdir -p ~/.cache/vllm-models
podman run --rm -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/.cache/vllm-models:/models \
    -v ~/Git/agx-ai/agx_ai/vllm:/src:ro --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    /src/repack/gemma4_qat.py --model e4b --embed-bits 4 --lm-head-bits 4 \
    --out /models/gemma-4-E4B-it-qat-q4_0-ct-embed4-head4
podman run --rm -v ~/.cache/vllm-models:/models --entrypoint convert_w4a8.py ghcr.io/agenttix/agx-ai/vllm-frame:latest \
    --src /models/gemma-4-E4B-it-qat-q4_0-ct-embed4-head4 --out /models/gemma-4-E4B-it-qat-q4_0-ct-w4a8-embed4
```

It also needs the MTP drafter (the command is in [`config.yaml`](config.yaml)).

**Gemma 4 E2B** (~10 min), from Google's int4 checkpoint, with its drafter:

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

With `--ple-bits 4`, it uses 1.1-1.4 GiB less memory at a small loss of quality.

## Commands

Build the image, from the root of the repository:

```sh
podman build -t vllm-frame -f vllm-frame/Dockerfile .
```

Benchmark the running server (one model at a time; no other load, and no `podman` calls meanwhile, which slow the
prompts by 20 %):

```sh
uv run -m agx_ai.benchmark.bench_http --url http://127.0.0.1:9932 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --repeat 2 --prompt-tokens 4096 --depth 6400 16000 --timeout 3600 \
    --server-config vllm-frame/config-qwen4-35b-a3b.yaml --output benchmark/results/agx-frame-vllm.jsonl
```

Start a test server on port 9935 with other settings:

```sh
GPUS=none CACHE_VOLUME=vllm-frame-cache DOCKER_ARGS="--device /dev/dri --group-add keep-groups -e VLLM_FRAME_VK=1 \
    -e VLLM_CPU_WORKER_IN_ENGINE_CORE=1 -e VLLM_CPU_OMP_THREADS_BIND=3-7 -e TCMALLOC_AGGRESSIVE_DECOMMIT=true" \
    uv run -m agx_ai.benchmark.vllm.test_server localhost/vllm-frame config.yaml llama-cpp/llama-cpp.env
```

Qwen4-35B-A3B also needs the other variables, devices and volumes of [`vllm-qwen4.container`](vllm-qwen4.container). How
the earlier tests were run is in the [changelog](changelog.md#methods-until-2026-12-22), and the tests of the C++ ops
are in [qwen4/README.md](qwen4/README.md).
