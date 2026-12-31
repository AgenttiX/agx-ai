# vLLM on the ThinkPad L14 Gen 5 (Meteor Lake iGPU)

vLLM configurations for Gemma 4 E4B, E2B and 26B-A4B QAT, Qwen3.6-35B-A3B and Qwen4-35B-A3B on the Intel Meteor Lake iGPU
(Xe-LPG, no XMX) of the ThinkPad L14 Gen 5: [`docker-compose.yml`](docker-compose.yml) with
[`config-gemma-4-e4b-qat.yaml`](config-gemma-4-e4b-qat.yaml),
[`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml),
[`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml) or
[`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml), or, with the image's qwen4 tag,
[`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml) (text),
[`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml) (text, 262144 tokens),
[`config-qwen4-35b-a3b-vision.yaml`](config-qwen4-35b-a3b-vision.yaml) (images and video) or
[`config-qwen4-35b-a3b-512k.yaml`](config-qwen4-35b-a3b-512k.yaml) (**the default**: 524288 tokens, images and
video) or [`config-qwen4-35b-a3b-1m.yaml`](config-qwen4-35b-a3b-1m.yaml) (the model's 1048576 tokens, images and
video), selected with its volume line and the image tag. The image is
[`../vllm-intel`](../vllm-intel/README.md)'s: vLLM's XPU image (no CUDA) with the patches of the generic image and
OpenCL C kernels written for this GPU (int4 linear layers and MoE experts with DP4A, attention over the int8 KV cache,
the Gated DeltaNet recurrence). The benchmark results of this computer are saved with the hostname `agx-l14-kubuntu`.

The same port as [`../llama-cpp-l14`](../llama-cpp-l14/README.md) and OpenVINO Model Server on the iGPU (9931): only one of them
fits in the 32 GB of RAM at a time. **vLLM is the fastest of the three on this laptop for the Gemma 4 models and
Qwen3.6**, with the models' full contexts (Qwen3.6: 65536 tokens) and images, video and audio for Gemma 4. llama.cpp
and OpenVINO were measured with the i915 driver and not again with xe, which made vLLM's generation 1.3-1.6 times as
fast ([in the changelog](changelog.md#the-other-models-with-the-xe-driver)) and may speed them up too:

- **E4B:** chat 4.9 times as fast as llama.cpp (Vulkan) and 3.0 times as fast as OpenVINO on the iGPU, both without
  speculative decoding; prompts as fast
  as llama.cpp and 1.9 times as fast as OpenVINO.
- **26B-A4B:** chat 3.0-3.3 times as fast as llama.cpp and OpenVINO (CPU), both without speculative decoding, prompts 2.4 times as fast as llama.cpp
  and 9 times as fast as OpenVINO.
- **Qwen3.6-35B-A3B:** chat 2.3 times as fast as OpenVINO on the CPU (without speculative decoding), and prompts 13 times as fast (the iGPU version
  of OpenVINO does not fit).

It starts in 1-4 minutes (the first start also compiles the kernels), and the larger models leave little RAM for the
desktop. The measurements behind the settings, with the earlier configurations, are in
[`changelog.md`](changelog.md).

## Summary (2026-12-31)

vLLM v0.35.0 with [`../vllm/v0.35.patch`](../vllm/v0.35.patch) and
[`../vllm-intel/vllm-intel.patch`](../vllm-intel/vllm-intel.patch) (Qwen4: the qwen4 tag, the vLLM nightly of
2026-12-10 with [`vllm-intel-qwen4.patch`](../vllm-intel/vllm-intel-qwen4.patch) and a BF16 KV cache), int8 KV cache,
eager mode (no XPU graphs on this GPU), MTP, the xe driver. In most configs, the number of drafted tokens follows the acceptance
of the latest steps ([in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31)): these need images built on 2026-12-30 or later.
tg = generation, pp = prompt processing; "chat" = the chat test of [`bench_http.py`](../agx_ai/benchmark/README.md).
Without another date in the notes: measured on 2026-12-22 with the v2 Level Zero adapter
([in the changelog](changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22)), except the full-context prompts and
the RAM.
**The engine crashed twice in a night of benchmarks** (the container restarts it), most likely as this
laptop reads wrong bits from its RAM ([in the changelog](changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22)).
The RAM is the least left available on the system in any of the runs, including a prompt of the full context; it depends on the other programs. The xe driver does not count the GPU's memory in the container.

| Model | Context | RAM left available (min) | tg: chat / at 6.4k / at 32k | pp: 8k / at 32k / full context | Notes |
|---|---|---|---|---|---|
| Gemma 4 E4B QAT W4A16, int8 embeddings, int4 lm_head (the default) | 131072 (the model's maximum) | 9.4 GB | **37.7 / 34.5 / 28.3** t/s (edits **75.8**) | **280 / 219 / 111** t/s | MTP with 3-7 drafted tokens (2026-12-30/31, [in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31); in the same night 37.7 / 33.6 / 28.0, edits 60.7 with a fixed 3, and 38.5 / 34.3 / 29.4, edits 62.0 on 2026-12-23) and an [int4 drafter](changelog.md#int4-drafters-for-gemma-4-e2b-and-e4b-2026-12-23) (21.2 / 20.3 / 17.5 t/s without). Images (1280x960: 3.1-3.3 s), video and audio. **Generates faster than llama.cpp** (Vulkan, i915, 50000 tokens: chat 7.9, pp 275-288 t/s at 3.5k) and OpenVINO (iGPU, i915: 13.5-14.4 t/s, chat 12.9, pp 149 t/s at 4.1k, 30k tokens tested) |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head | 131072 (the model's maximum) | 11.4 GB | **58.0 / 50.3 / 37.4** t/s (edits **116.3**) | **510 / 335 / 140** t/s | MTP with 3-7 drafted tokens (2026-12-30/31, [in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31); in the same night 57.8 / 50.1 / 38.6, edits 96.9 with a fixed 3, and 59.3 / 51.3 / 40.0, edits 99.1 on 2026-12-23) and an [int4 drafter](changelog.md#int4-drafters-for-gemma-4-e2b-and-e4b-2026-12-23) (34.2 / 32.7 / 29.4 t/s without). Images (1280x960: 2.4-2.7 s), video and audio; gave the direction of a movement in videos the wrong way round |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head | 131072 (the model's maximum) | 3.5 GB | **26.5 / 22.9 / 19.9** t/s (edits 30.8) | **308 / 217 / 92** t/s | MTP with 3 drafted tokens and an int4 drafter (2026-12-23, [in the changelog](changelog.md#mtp-for-gemma-4-26b-a4b-2026-12-23); 17.2 / 16.2 t/s without, 17.7 / 16.6 / 15.1 on 2026-12-22). Images (1280x960: 5.8-6.1 s) and video; no audio (the model has no audio tower). Needs ~22 GB: close other large programs. **Faster than llama.cpp** (i915, 50000 tokens: chat 8.1-8.9 t/s, pp 125-129 t/s at 3.5k) and OpenVINO (CPU: 8.3-8.6 t/s, pp 35 t/s at 3.7k) |
| Qwen3.6-35B-A3B int4 (group size 32), int4 embedding and lm_head, text only | 65536 | 3.9 GB | **23.5 / 23.2 / 20.8** t/s (edits **35.7**) | **363** (6.4k) **/ 228 / 150** t/s | MTP with 2-4 drafted tokens (2026-12-30/31, [in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31); in the same days 23.5 / 23.4 / 20.7, edits 29.2 with a fixed 2; 15.4 / 14.9 / 13.4 t/s without MTP on 2026-12-22). Needs ~23 GB: close other large programs. **Faster than OpenVINO** (CPU: 9.4-9.8 t/s, pp 28 t/s at 3.7k) |
| Qwen4-35B-A3B W4A16 (GPTQ int4), int4 lm_head and MTP experts, MTP with 2-3 drafted tokens, the 39 GiB PLE table read from the SSD with direct I/O, BF16 KV cache, text only (the qwen4 tag) | 16384 | 3.8 GB | **23.8** / 23.4 t/s / - (edits **35.8**) | 6.4k: 265, 14.8k: 269 t/s | Needs ~24 GB: close other large programs. Chat and edits on 2026-12-31 ([in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31)); the rest with 2 drafted tokens on 2026-12-22, then chat 22.1, edits 30.6 ([in the changelog](changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22); 22.0 / 20.8, edits 27.7 on 2026-12-16). Without MTP (the image of 2026-12-10): chat 11.3, at 6.4k 10.0, edits 10.8 t/s. An FP8 KV cache holds 28.9k tokens without MTP but is slower. Not tested with llama.cpp or OpenVINO on this laptop |
| The same with the experts on the SSD and a 7 GiB cache of them ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml), [in the changelog](changelog.md#experts-on-the-ssd-2026-12-11)) | 16384 | ~12 GB | **16.9 / 17.7** t/s / - (edits 21.8) | 6.4k: 252, 14.8k: 267 t/s | For using the laptop for other things at the same time: ~8 GB more RAM left. The token embedding on the SSD too. Measured with the desktop and the Claude app open (2026-12-22, [in the changelog](changelog.md#the-ssd-config-the-embeddings-memory-for-experts-2026-12-22)); with 6 GiB, a 4 GiB cache leaves ~3 GB more RAM but is 20-25 % slower ([in the changelog](changelog.md#cache-size-2026-12-14)). Prompts are 4-12 % slower than in RAM ([in the changelog](changelog.md#prompt-chunks-of-two-blocks-2026-12-16)) |
| The same with images and video ([`config-qwen4-35b-a3b-vision.yaml`](config-qwen4-35b-a3b-vision.yaml)) | 16384 | 2.5 GB | **23.5** / 20.9 t/s / - (edits **35.0**) | 6.4k: 257, 14.8k: 259 t/s | As fast as text only. Chat and edits with 2-3 drafted tokens on 2026-12-31 ([in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31)); with 2 on 2026-12-16 22.1 and 27.6. A 1280x960 image in 9.0 s, a 4-s video (64 frames) in ~6 s. Measured idle with thinkfan (2026-12-16, [in the changelog](changelog.md#prompt-chunks-of-two-blocks-2026-12-16)); 17.0 / 16.3 and 193 t/s on 2026-12-11 |
| **Qwen4-35B-A3B with 262144 tokens**: the same with an NVFP4 KV cache (`qsa.cl`), the Gated DeltaNet state in FP16 and the experts on the SSD with a 14 GiB cache of them ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml), [in the changelog](changelog.md#nvfp4-kv-cache-2026-12-20)) | 262144 (KV cache 305661 tokens) | 2.2-4.3 GB | **23.9** / 23.5 t/s / - (edits **36.9**) | 6.4k: 261, 14.8k: 278 t/s | For long contexts. Chat and edits with 2-3 drafted tokens on 2026-12-31 ([in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31)). The rest with 2, then chat 22.9 and edits 31.8, measured with the desktop and the Claude app open (2026-12-22, [in the changelog](changelog.md#the-262k-config-with-the-token-embedding-on-the-ssd-2026-12-22)); on 2026-12-20, at 32k 19.7 t/s, prompts at 32k and 100k 237 and 238 t/s and 221 t/s over 260644 tokens, and 2-9 % slower in generation than the 16384-token config. Retrieval at 8-100k 120/132 as with BF16 K/V, mean KLD 0.042 against a noise floor of 0.028; 20/22 at 250k tokens. With the FP8 cache before it (3.62 GB, 13 GiB of experts): chat 20.5-20.6, 6.4k 18.7-19.8, edits 26.3-26.6 t/s |
| **Qwen4-35B-A3B with 524288 tokens, images and video (the default)**: the 262k config with a 4.25 GB NVFP4 KV cache, the vision tower and an 11 GiB cache of the experts ([`config-qwen4-35b-a3b-512k.yaml`](config-qwen4-35b-a3b-512k.yaml), [in the changelog](changelog.md#524288-tokens-with-images-and-video-2026-12-21)) | 524288 (KV cache 571157 tokens) | 3.5-3.8 GB | **22.7 / 23.7 / 21.5** t/s (edits **35.9**) | 14.8k: 271, 6.4k: 256, 100k: 250 t/s | 2-3 drafted tokens (2026-12-30/31, [in the changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31); with 2 in the same nights 22.0 / 22.5 / 21.7, edits 31.6). A 1280x960 image in 10 s, a 4-s video in 36 s (5080 tokens). Retrieval at 515713 tokens 19/22 (16/16 single, 3/6 two-step; the 262k config at 250k: 20/22). 7-10 % slower in generation than the 262k config (3 GiB fewer experts in RAM). Measured with the desktop and the Claude app open (2026-12-22, with the [v2 adapter](changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22)): after a prompt of 100038 tokens (248 t/s), 20.2 t/s. Earlier (2026-12-21), ~192 t/s over 515713 tokens. The token embedding is read from the SSD (`embedding_on_ssd`): 0.95 GiB less memory at the same speed ([changelog](changelog.md#the-token-embedding-on-the-ssd-2026-12-21)) |
| Qwen4-35B-A3B with its **1048576 tokens**, images and video: the same with an 8.0 GB KV cache and 8 GiB of experts ([`config-qwen4-35b-a3b-1m.yaml`](config-qwen4-35b-a3b-1m.yaml), [in the changelog](changelog.md#1048576-tokens-2026-12-21)) | 1048576 (KV cache 1104589 tokens) | 2.7-3.4 GB | **16.8 / 16.0** t/s / - (edits 21.5) | 14.8k: 250, 6.4k: 243 t/s | Needs an image with the fix for buffers over 4 GiB (2026-12-21). Retrieval at 1040719 tokens: 16/16 single lookups (two-step: no answer within 24 tokens); the whole prompt in ~6560 s (~159 t/s). 16-17 % slower in generation than the 512k config (3 GiB fewer experts in RAM). Measured with the desktop and the Claude app open (2026-12-21) |

## Hardware and software

- Lenovo ThinkPad L14 Gen 5 (Intel), Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.3.0 (7.3.0-23 since 2026-12-23), Docker.
- CPU: Intel Core Ultra 5 125U (Meteor Lake-U: 2 P-cores, 8 E-cores, 2 LP E-cores, 14 threads).
- RAM: 32 GB (2 x 16 GB DDR5-5600 SO-DIMM), shared with the iGPU; Level Zero offers 28.56 GiB of it to the GPU.
- GPU: the integrated Intel Graphics (Meteor Lake, Xe-LPG, PCI ID 8086:7d45), 4 Xe cores (64 vector engines), up to
  1850 MHz. Driver: i915 until 2026-12-09, xe since 2026-12-10 ([in the changelog](changelog.md#the-xe-driver-and-mtp-2026-12-10)). No XMX matrix engines: DP4A (int8 dot products) and FP16/FP32 FMAs. 64 KiB of shared local
  memory per work-group, subgroups of 16 (or 8) lanes. No VRAM: it allocates from the system RAM.
- NPU: Intel AI Boost (NPU 3720), not used by vLLM (see [`../openvino-l14`](../openvino-l14/README.md)).

## Checkpoints

The Gemma 4 checkpoints are those of [`../vllm-t550`](../vllm-t550/README.md#gemma-4-e2b-and-e4b): the QAT models repacked
bit-exactly to compressed-tensors int4 (group size 32) with quantized embeddings and lm_head by
[`quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py), and the 26B-A4B from Google's
q4_0 GGUF. They are in `~/.cache/vllm-models` (mounted at `/models`). The MTP drafters are Google's assistants
(`google/gemma-4-{E2B,E4B,26B-A4B}-it-qat-q4_0-unquantized-assistant`, 0.16, 0.16 and 0.84 GB), quantized to int4 and with
the lm_head rows of 28928 frequent tokens (10, 10 and 97 MiB): faster drafting, and the original of the 26B-A4B makes it
slower than without MTP. After their download with `hf download`, from the root of the repository (E2B and E4B the same,
with their names):

```sh
docker run --rm -m 6g -v "$PWD":/work:ro -w /work -e HF_HUB_OFFLINE=1 \
  -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out --entrypoint python3 \
  ghcr.io/agenttix/agx-ai/vllm-intel:latest -m agx_ai.vllm.quantize.gemma4_assistant \
  --repo google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant --draft-vocab vllm/gemma4_draft_vocab.txt:65536 \
  --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-assistant-v
```

Qwen3.6-35B-A3B was quantized from the BF16
checkpoint on the CPU by [`quantize/qwen35_moe_dp4a.py`](../agx_ai/vllm/quantize/qwen35_moe_dp4a.py) (the format of
[`../vllm-t480`](../vllm-t480/README.md#qwen36-35b-a3b), 26 shards, 19.5 GiB), from the root of the repository:

```sh
docker run -d --name q36quant --memory 12g --cpus 6 -v ~/.cache/vllm-models:/models \
  -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v $PWD:/work:ro -w /work -e PYTHONPATH=/work \
  --entrypoint nice ghcr.io/agenttix/agx-ai/vllm-intel:latest -n 10 python -m agx_ai.vllm.quantize.qwen35_moe_dp4a \
  Qwen/Qwen3.6-35B-A3B /models/Qwen3.6-35B-A3B-int4-g32 --device cpu
```

Qwen4-35B-A3B is processreap/Qwen4-35B-A3B-W4A16 (GPTQ int4) with its MTP drafter's experts and the lm_head quantized
to int4 by [`quantize/qwen4_mtp_experts.py`](../agx_ai/vllm/quantize/qwen4_mtp_experts.py): a directory of links to
the shards in the Hugging Face cache (mounted at the same path in the container) with the PLE table's shard linked as
`ple-table.safetensors`, which the model reads from the SSD instead of loading. `--mtp-from` takes Qwen's updated MTP
head of 2026-12-07 (the files to download are in
[`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md#checkpoint)):

```sh
docker run --rm --memory 12g --user 1000:1000 -v ~/.cache:/home/mika/.cache \
  -e HF_HUB_CACHE=/home/mika/.cache/huggingface/hub -v $PWD:/work -w /work --entrypoint python3 \
  ghcr.io/agenttix/agx-ai/vllm-intel:qwen4 -m agx_ai.vllm.quantize.qwen4_mtp_experts --verify --lm-head-int4 \
  --mtp-from Qwen/Qwen4-35B-A3B --ple-file processreap/Qwen4-35B-A3B-W4A16 \
  /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp1207-int4-lmh4
```

## Context and memory

The KV cache is int8 per token and head (half of FP16) and set explicitly (`kv-cache-memory-bytes`), to the model's
full context with a margin of ~5-10 %:

| Model | KV cache | Tokens | Notes |
|---|---|---|---|
| E2B | 0.55 GB | 151909 | 1 GB: 276259 tokens |
| E4B | 1.4 GB | 140632 | 2.1 GB: 210975 tokens |
| 26B-A4B | 2.2 GB | 144830 | 3.2 GB: 210687 tokens; with it, the container reached its 24 GiB limit during a 129.5k-token prompt and only 2.5 GB of RAM was left |
| Qwen3.6-35B-A3B | 0.85 GB | 71153 at 65536 | Only its 10 full-attention layers have a KV cache, but the 18.2 GiB of weights leave ~5 GB of RAM |

`gpu-memory-utilization` only gates the startup with `kv-cache-memory-bytes` set: vLLM checks that this fraction of
the 28.56 GiB is free. It is 0.05 in all the configurations, as the xe driver's pool of freed memory counts as used
([in the changelog](changelog.md#memory-with-the-xe-driver)), so the check no longer protects anything: watch the
available RAM instead.

## Not tried

See [`TODO.md`](TODO.md).

## Commands

```sh
# Start (stop llama.cpp or OpenVINO Model Server first)
docker compose -f ../llama-cpp-l14/docker-compose.yml stop
docker compose up -d
# Benchmark (from the root of the repository)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests generation prompt chat depth image --depth 6400 32000 --prompt-tokens 8192 --repeat 2 \
  --server-config vllm-l14/config-gemma-4-e4b-qat.yaml --label "..."
# Qwen4-35B-A3B: the qwen4 image, mem_limit 27g and its config in docker-compose.yml, then
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests generation prompt chat depth edit --depth 6400 --prompt-tokens 14800 --repeat 2 \
  --server-config vllm-l14/config-qwen4-35b-a3b.yaml --label "..."
# Qwen4-35B-A3B with 262144 tokens (config-qwen4-35b-a3b-262k.yaml): also at depth (3 prompts each, ~30 min), a prompt
# of the full context and retrieval at 250k tokens (each ~20-25 min; without --repeat 1, the prompt runs 3 times)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests depth --depth 32000 100000 --timeout 3000 --server-config vllm-l14/config-qwen4-35b-a3b-262k.yaml --label "..."
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests prompt --prompt-tokens 260644 --repeat 1 --timeout 5000 --server-config vllm-l14/config-qwen4-35b-a3b-262k.yaml \
  --label "..."
uv run -m agx_ai.benchmark.quality_http --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 250000 \
  --lookups 16 --pairs 6 --timeout 3000 --label "..."
# The default, Qwen4-35B-A3B with 524288 tokens (config-qwen4-35b-a3b-512k.yaml): as the 262k config, plus images and
# media (media_check.py --save once, then --load; see ../agx_ai/benchmark/README.md) and retrieval over the whole
# context (~50 min)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests prompt chat depth edit image --depth 6400 --prompt-tokens 14800 --repeat 2 \
  --server-config vllm-l14/config-qwen4-35b-a3b-512k.yaml --label "..."
uv run -m agx_ai.benchmark.quality_http --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 515000 \
  --lookups 16 --pairs 6 --timeout 5400 --label "..."
# The 1M config (config-qwen4-35b-a3b-1m.yaml): retrieval over the whole context (~2 h)
uv run -m agx_ai.benchmark.quality_http --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 1040000 \
  --lookups 16 --pairs 6 --timeout 10000 --label "..."
# The QSA kernels of the NVFP4 cache against upstream's (from the root of the repository; README.md of ../vllm-intel)
V=/opt/venv/lib/python3.14/site-packages/vllm/agx_intel
docker run --rm -m 12g --device /dev/dri --group-add $(getent group render | cut -d: -f3) -v vllm-intel-cache:/root/.cache \
  -e SYCL_CACHE_PERSISTENT=1 -e SYCL_CACHE_DIR=/root/.cache/sycl_cache -e TRITON_CACHE_DIR=/root/.cache/vllm/triton \
  -e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions -w $V --entrypoint python \
  ghcr.io/agenttix/agx-ai/vllm-intel:qwen4 test_qsa_nvfp4.py
```
