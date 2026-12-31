# vLLM on the ThinkPad T480 (GeForce MX150, Pascal)

vLLM configurations for the NVIDIA GeForce MX150 (2 GB, Pascal GP108, sm_61) of the ThinkPad T480:
[`docker-compose.yml`](docker-compose.yml) with one of these, selected with its volume line:

- [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml) (**the default**): Qwen4-35B-A3B with an NVFP4 KV
  cache, 262144 tokens of context, images and video
- [`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml): the same model with an FP8 KV cache, 131072 tokens, text
  only
- [`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml): Gemma 4 26B-A4B QAT, text only
- [`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml): Gemma 4 E2B QAT with images, audio and video
- [`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml): Qwen3.6-35B-A3B, superseded by Qwen4 (its checkpoint is
  deleted, so it has to be [built](#qwen36-35b-a3b) again first)

The official vLLM release cannot run on Pascal: its CUDA 13 cannot compile for it. So the [Dockerfile](Dockerfile)
builds vLLM v0.36.0 from source with CUDA 12.6 for sm_61, with [pascal.patch](pascal.patch),
[triton-pascal.patch](triton-pascal.patch), the patches of the generic image ([`../vllm`](../vllm/README.md)), and
[embedding.patch](embedding.patch) for the embedding models of
[`../vllm-t480-embedding`](../vllm-t480-embedding/README.md), which run in place of the LLM
([details](changelog.md#vllm-on-pascal-2026-11-30)). The [workflow](../.github/workflows/deploy-docker-vllm-pascal.yml)
publishes it as `ghcr.io/agenttix/agx-ai/vllm-pascal`.

The same port as [`../llama-cpp-t480`](../llama-cpp-t480/README.md) (9931): only one of them fits on the GPU at a time.
**vLLM generates all four models faster than llama.cpp**:

- **Qwen4-35B-A3B:** chat more than 2 times as fast (llama.cpp: 5.7-5.9 t/s, measured before the CPU's temperature
  limit), prompts about 2 times as fast (60 t/s), and 6 times the context (41984 tokens).
- **Gemma 4 26B-A4B:** 1.5-1.9 times as fast (7.4 t/s, chat 5.4 t/s). llama.cpp processes 4k-token prompts ~6 % faster,
  holds more context (26624 tokens) and takes images.
- **Gemma 4 E2B:** 15-30 % faster (chat 26.6 t/s), prompts about as fast, and twice the context (32768 tokens).
- **Qwen3.6-35B-A3B:** 1.8 times as fast (chat 7.2 t/s), prompts about as fast.

The measurements behind the settings, with the earlier configurations, are in the [changelog](changelog.md), and the
next tasks in the [TODO](TODO.md).

## Summary (2026-12-30)

"Chat" is the chat test of [`bench_http`](../agx_ai/benchmark/README.md). VRAM is the peak of the whole GPU, which has
1997 MiB. The Gemma 4 and Qwen3.6 numbers are from 2026-11-30 to 2026-12-03 with vLLM v0.34.0 and before the CPU's
temperature limit, and Qwen4's from vLLM v0.35.0. With v0.36.0, all of them (except for Qwen3.6, which was not tested)
were as fast in a shorter comparison ([in the changelog](changelog.md#vllm-v0360-2026-12-30)).

| Model | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B, int4, experts and **NVFP4 KV cache** in RAM (**the default**) | **262144** | 1941-1963 MiB | ~22.6 GiB (limited to 26 GiB with the page cache) | chat **15.5 t/s**, edits 14.5 t/s, **14.7 / 14.5 / 14.1 / 13.3 t/s** at 6.4k / 32k / 100k / 255k tokens | **129-141 t/s** up to 32k tokens, 131.5 t/s at 100k, 113.8 t/s at 255k (37 min) | Up to 2 images (1 megapixel: 18 s to the first token) and 1 video (20 s long: 65-71 s) per request |
| The same with an FP8 KV cache | 131072 | 1979 MiB | 21.6 GiB | chat 15.3 t/s, edits 14.2 t/s, 14.2 / 14.0 / 13.2 t/s at 6.4k / 32k / 100k tokens | 128-129 t/s up to 32k tokens, 118.2 t/s at 100k, 118.7 t/s at 129.5k (18 min) | Text only. Measured on 2026-12-14 |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head, experts in RAM | 16384 | 1941 MiB | 16.1 GiB + 4 GiB of CPU KV cache | chat **10.1 t/s**, 8.6-8.8 t/s at 6.4k tokens | 78 t/s (4k), 72 t/s (6.4k), 65 t/s (14.8k) | Text only. Images (~42 s each, +6.7 GiB of RAM) and async scheduling (+2-4 %, 9216 tokens) as commented-out alternatives |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP 2 | 65536 | 1923 MiB | 9.4 GiB + 2 GiB of CPU KV cache | chat **34.0-35.2 t/s**, 27.3-28.2 / 21.2-21.7 / 16.3-16.6 t/s at 6.4k / 16k / 32k tokens | **658-720 t/s** (4k), 578-619 t/s (6.4k), 399-422 t/s (16k), 271 t/s (32k), 164 t/s (64k) | Images (1280x960: 10.6 s), audio (30 s: 6.4-6.9 s) and video (4 s: 13.4 s) with the towers on the CPU |
| Qwen3.6-35B-A3B, int4, experts in RAM (no checkpoint at the moment) | 35840 | 1943 MiB | 19.8 GiB + 2 GiB of CPU KV cache | chat 12.2-13.1 t/s, 11.0-11.4 / 9.9-10.3 t/s at 6.4k / 14k tokens | 93-94 t/s (6.4k), 83 t/s (14k), 63 t/s (34k) | Text only |

**Quality** (retrieval questions, and the KL divergence of the answers' top-20 log-probabilities):

- The default answers 41 of 44 questions at 9.4k tokens and 37 of 44 at 61k. Its answers differ from the FP8 KV cache's
  a little more than two identical runs do (mean KLD 0.032, noise floor 0.013-0.019), as measured on 2026-12-21
  ([in the changelog](changelog.md#fp8-indexer-keys-and-the-cpus-indexer-scores-2026-12-21)). The 4352-token chunks kept
  the score ([in the changelog](changelog.md#vram-for-4352-token-prefill-chunks-2026-12-22)).
- Qwen4's int4 hyper-connections, calibrated since 2026-12-31, have the next-token loss of the BF16 ones, which do not fit on
  the GPU (-0.005 +- 0.004; +0.022 without calibration)
  ([in the changelog](changelog.md#calibrated-hyper-connections-2026-12-31)).
- E2B's int4 lm_head changes almost nothing against int8 (mean KLD 0.00015) ([in the changelog](changelog.md#lm_head)).

**Known issue:** the server stalled once in a benchmark on 2026-12-20, with the GPU at 100 %, and not since
([in the changelog](changelog.md#2026-12-20-an-nvfp4-kv-cache-for-qwen4-35b-a3b-262144-tokens)). If it happens again,
run the diagnosis in [Commands](#commands) before restarting it.

## Hardware

- **OS:** Kubuntu 26.04.1 LTS
- **CPU:** Intel Core i7-8550U (4 cores, 8 threads, Kaby Lake R; AVX2 and F16C, no AVX-512 or AVX-VNNI), no NPU
- **RAM:** 32 GB DDR4-2400, dual channel
- **iGPU:** Intel UHD Graphics 620 (Gen 9.5), which drives the display and is
  [not used by vLLM](changelog.md#the-intel-igpu-not-used-2026-12-01)
- **dGPU:** NVIDIA GeForce MX150, Pascal GP108 (compute capability 6.1), 384 CUDA cores at up to 1911 MHz, 2 GB GDDR5
  (64-bit, 48 GB/s), PCIe 3.0 x4, driver 580.196.11 (CUDA 13.0, the last driver branch with Pascal support). The
  driver reports no power limit. No display is connected to it, so all of its memory is available: CUDA reports
  1.95 GiB in total and 1.88 GiB free at startup.

**Cooling.** The CPU and the GPU share a heatpipe, and the GPU lowers its clock at 70 °C, a target that cannot be
changed. So a cooler CPU makes the whole server faster:

- **CPU:** a trip point of 72 °C, a long-term power limit of 15 W (20 W short-term) and an undervolt of 90 mV (core and
  cache) with throttled ([`throttled.conf`](https://github.com/AgenttiX/overclocking/blob/main/t480/throttled.conf)).
  With a trip point of 85 °C, the server was less than half as fast. Do not use -100 mV, which crashed the laptop twice
  ([in the changelog](changelog.md#the-cpus-temperature-limit-and-undervolt-2026-12-10)).
- **Fan:** at `full-speed` from 66 °C with thinkfan
  ([`thinkfan.yaml`](https://github.com/AgenttiX/overclocking/blob/main/t480/thinkfan.yaml)), 14-23 % faster than with
  the firmware's control, but it wears the fan ([installation](changelog.md#the-fan-2026-12-10)).
- **GPU:** no undervolt yet ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md)).

Compare benchmarks only on a warm laptop: a server that had been idle was ~15 % faster in its first minutes.

## Setup

The default configuration, with the latest image (from the root of the repository):

```sh
uv run agx-ai start
```

It stops llama.cpp first if it runs. Or in this directory, without pulling the image:

```sh
docker compose -f ../llama-cpp-t480/docker-compose.yml stop
docker compose up -d
```

The [checkpoint](#checkpoints) must be built first. The start takes ~4.5 min for Qwen4, ~3.5 min for 26B-A4B and ~1.5
min for E2B. The first start with an image that has new kernels compiles them for sm_61 (up to 11 min in all); they are
kept in the `vllm-cache` volume.

## Optimizations in use

The variables are in [`docker-compose.yml`](docker-compose.yml), the rest in the configurations, each with comments on
the reasons.

- **Kernels for the CUDA cores**, as Pascal has no tensor cores and runs FP16 at 1/64 of the FP32 rate: the int4 linear
  layers and MoE experts (`VLLM_DP4A_W4A8`), the attention over the int8 KV cache (`VLLM_CUDA_CORE_ATTN`), and Qwen4's
  QSA attention and Gated DeltaNet prefill (`VLLM_GDN_RECURRENT_PREFILL`).
- **The MoE experts in RAM** (Qwen4, 26B-A4B, Qwen3.6): decode computes the selected ones on the CPU with 4 threads and
  software prefetches (`VLLM_DP4A_CPU_MOE`, `VLLM_DP4A_CPU_MOE_PREFETCH`;
  [in the changelog](changelog.md#the-cpu-experts-kernel-2026-12-13)), prefill copies all of them to the GPU over PCIe.
- **Qwen4's KV cache in RAM** (`kv_cache_host`), so that the VRAM does not depend on the context: decode computes the
  QSA attention on the CPU, and prefill copies up to 48 MiB of KV pages per layer to the GPU (`VLLM_QSA_STAGE_MAX_MB`;
  [in the changelog](changelog.md#context-in-ram-2026-12-06)). The default stores the keys and values in NVFP4, Qwen4's
  own QAT format, and the indexer's keys in FP8 ([in the changelog](changelog.md#nvfp4-kv-cache-2026-12-20)).
- **Large prefill chunks for Qwen4**, as each chunk copies all experts: 4352 tokens with the NVFP4 configuration, 3264
  with the FP8 one. The VRAM for them comes from `VLLM_QWEN4_SLICE_ROWS`, `VLLM_ROPE_CACHE_IN_RAM`,
  `CUBLAS_WORKSPACE_CONFIG` and the patches
  ([in the changelog](changelog.md#vram-for-4352-token-prefill-chunks-2026-12-22)).
- **Qwen4's vision tower on the GPU**, with its weights streamed from RAM (`QWEN38_VISION_DEVICE=stream`) and the CPU as
  the fallback if there is no memory for it ([in the changelog](changelog.md#the-streamed-towers-kernels-2026-12-22)).
  E2B's vision and audio towers run on the CPU (`GEMMA4_VISION_DEVICE=cpu`;
  [in the changelog](changelog.md#images-audio-and-video-2026-12-02)).
- **Qwen4's n-gram rows** read from the SSD with direct I/O by a thread, while the GPU computes the first layers
  (`VLLM_PLE_DIRECT_IO`; [in the changelog](changelog.md#larger-prefill-chunks-and-the-n-gram-rows-2026-12-11)).
- **The fast prefill of the KV-shared layers** (`kv-sharing-fast-prefill`; E2B): prompts 2.4-2.6 times as fast
  ([in the changelog](changelog.md#fast-prefill-of-the-kv-shared-layers-2026-12-02)).
- **A CPU KV cache** for conversations that others have evicted from the GPU (`kv-offloading-size`; Gemma 4, Qwen3.6):
  E2B resumes a 12k-token one in 0.7 s instead of 62 s
  ([in the changelog](changelog.md#cpu-kv-cache-offloading-2026-11-30)).
- **MTP** with 2 drafted tokens for E2B; 1 for chat or 3 for editing code are alternatives in its configuration
  ([in the changelog](changelog.md#draft-tokens-2026-12-03)). Not for the MoE models, where each drafted token adds to
  the CPU's work.
- **No `torch.compile`**, as PyTorch's compiler does not support GPUs older than sm_70: CUDA graphs for the decode
  steps.

## Checkpoints

The checkpoints are built locally into `~/.cache/vllm-models`.

### Qwen4-35B-A3B

[processreap/Qwen4-35B-A3B-W4A16](https://huggingface.co/processreap/Qwen4-35B-A3B-W4A16) (compressed-tensors GPTQ,
symmetric int4 with a scale per 128 values and static activation order) converted by
[`../agx_ai/vllm/convert_qwen4_gptq_dp4a.py`](../agx_ai/vllm/convert_qwen4_gptq_dp4a.py):

- **The experts and linear layers regrouped to 32 values per scale** for the dp4a kernels, losslessly (each scale
  repeated for the four groups it covers; the integer values stay); the scales in FP16.
- **The lm_head, the token embedding and the hyper-connection projections quantized to int4** (group 32, the scale of
  least squared error, no calibration), which the GPTQ checkpoint keeps in BF16: the lm_head takes 0.27 instead of 0.95
  GiB on the GPU, the hyper-connections 0.18 instead of 0.65 GiB (which did not fit).
  Since 2026-12-11 also the PLE layer's key and value projections and the QSA indexer's projections, 50 MiB less
  ([why](changelog.md#vram-for-larger-copies-of-the-kv-pages-2026-12-11)).
- **The PLE table converted to FP16 in place** (41 GB; max |x| 2.3, nothing clamped, 4M of its values below FP16's
  normal range): vLLM reads its rows from the file (`engram-config: {"disk_offload": true}`; 41 GB fit neither in the
  VRAM nor in 32 GB of RAM) and serves them as stored, which must be the model's dtype.
- The config renamed to Qwen4Exp (`Qwen4ExpForConditionalGeneration`, `qwen4_exp`/`qwen4_exp_text`); the MTP drafter
  left out, or added afterwards with `--mtp` (463 MiB: its experts and linear layers in int4, its norms, routers and
  hyper-connection mixer in FP16; [command](changelog.md#commands-of-the-earlier-experiments)), which the configuration
  without MTP ignores.

The result takes 57.4 GiB of disk (20.7 GB of int4 shards and the 41 GB PLE shard); the script downloads one input shard
at a time:

```sh
docker run --rm --gpus all -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work -e PYTHONPATH=/work \
    --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.convert_qwen4_gptq_dp4a \
    processreap/Qwen4-35B-A3B-W4A16 /models/Qwen4-35B-A3B-int4-g32
```

**The hyper-connections are then calibrated** by
[`../agx_ai/vllm/quantize/qwen4_hc_gptq.py`](../agx_ai/vllm/quantize/qwen4_hc_gptq.py), whose docstring has all the steps (the BF16
weights, a server that records the inputs, GPTQ, the evaluation). Its result is in
`~/.cache/vllm-models/Qwen4-35B-A3B-hc/gptq.safetensors` (193 MB), and the last step puts it into the converted checkpoint.
`rtn-backup.safetensors` next to it has the converter's tensors, to go back with the same command without `--backup`:

```sh
docker run --rm -m 4g -v ~/.cache/vllm-models:/models -v $PWD:/work:ro -e PYTHONPATH=/work \
    --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.quantize.qwen4_hc_gptq \
    apply /models/Qwen4-35B-A3B-int4-g32 /models/Qwen4-35B-A3B-hc/gptq.safetensors --backup /models/old.safetensors
```

### Gemma 4 26B-A4B

Built by [`../agx_ai/vllm/repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py) (14.69 GiB, ~23 min with the
download of Google's 14.4 GB GGUF, which can be deleted afterwards): all linear weights bit-exact from Google's QAT
Q4_0 GGUF, the embedding and the lm_head in int4:

```sh
docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint repack_gemma4_qat.py ghcr.io/agenttix/agx-ai/vllm-pascal:latest \
    --embed-bits 4 --lm-head-bits 4 --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-embed4-head4
```

On the GPU: attention (0.58 GiB), the dense MLP and the routers (0.29 GiB) and the lm_head (0.39 GiB), 1.3 GiB in
total. The int4 lm_head (262144 x 2816) did not fit on the GPU twice while it was repacked into the dp4a layout, so
vLLM is patched to repack matrices larger than 64 MiB in host memory after freeing their GPU copy.

### Gemma 4 E2B

Google's int4 QAT checkpoint in compressed-tensors format with the BF16 embedding and per-layer embedding (PLE)
quantized to int8 and the lm_head to int4 by
[`../agx_ai/vllm/quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py) (4.68 GiB, ~1.5 min):

```sh
hf download google/gemma-4-E2B-it-qat-w4a16-ct
docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/models \
    -e HF_HUB_OFFLINE=1 --entrypoint quantize_gemma4_ct_embedding.py ghcr.io/agenttix/agx-ai/vllm-pascal:latest \
    --repo google/gemma-4-E2B-it-qat-w4a16-ct --embed-bits 8 --lm-head-bits 4 --ple-bits 8 \
    --out /models/gemma-4-E2B-it-qat-w4a16-ct-embed8-head4-ple8
```

On the GPU (1.19 GiB): the linear layers (0.96 GiB) and the lm_head (0.21 GiB). In pinned RAM (UVA): the embedding
(0.38 GiB), the PLE (2.22 GiB) and the lm_head of the MTP drafter (0.13 GiB). The vision and audio encoders run on
the CPU ([in the changelog](changelog.md#images-audio-and-video-2026-12-02)).

For the MTP drafter, download `google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant` once, as the server does not access
the Hugging Face Hub (`HF_HUB_OFFLINE=1`):

```sh
hf download google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant
```

### Qwen3.6-35B-A3B

The dp4a kernels take symmetric int4 with a scale per 32 values (llama.cpp's q4_0), which no published checkpoint of
this model has (the AWQ ones are asymmetric, the GPTQ ones have groups of 128 and keep the Gated DeltaNet projections
in BF16, too large for 2 GB). [`../agx_ai/vllm/quantize/qwen35_moe_dp4a.py`](../agx_ai/vllm/quantize/qwen35_moe_dp4a.py)
writes that format from the BF16 checkpoint without calibration: every linear weight (also the MTP layer), the
lm_head and the embedding in int4 with group size 32, each group with the scale of least squared error (as
`--rounding mse` of `repack/gemma4_qat.py`); the routers, the shared-expert gates, `in_proj_a`/`in_proj_b`, the norms
and the vision tower unchanged. The official checkpoint stores each layer's experts as fused 3D tensors, which
llm-compressor's `model_free_ptq` does not split, so the script writes them per expert, the layout of vLLM's
compressed-tensors MoE loader. It downloads the 72 GB of BF16 shards one at a time and deletes each one after
quantizing it on the GPU, so the disk needs only the 19.5 GiB of the result (~65 min, bound by a 20 MB/s download):

```sh
docker run --rm --gpus all -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work -e PYTHONPATH=/work \
    --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.quantize.qwen35_moe_dp4a \
    Qwen/Qwen3.6-35B-A3B /models/Qwen3.6-35B-A3B-int4-g32
```

## Context and memory

The KV cache is set explicitly (`kv-cache-memory-bytes`):

| Configuration | KV cache | Tokens | Prefill chunks | Limited by |
|---|---|---|---|---|
| Qwen4-35B-A3B, NVFP4 | 1.85 GB in RAM, NVFP4 with FP8 indexer keys | 278091 | 4352 | The RAM, and the time: a 255k-token prompt takes 37 min |
| Qwen4-35B-A3B, FP8 | 1.7 GB in RAM, FP8 with FP16 indexer keys | 139875 | 3264 | The RAM |
| Gemma 4 26B-A4B | 350 MB, int8 | 16966 | 512 | The VRAM |
| Gemma 4 E2B | 300 MB, int8 | 88275 | 512 | The VRAM: the RoPE tables grow with the context too |
| Qwen3.6-35B-A3B | 545 MB, int8 | 44110 | 1088 | The VRAM; 2176- and 3264-token chunks are faster, for 26624 and 16384 tokens of context |

- **VRAM:** the default leaves only ~34 MiB at the tightest point, a video next to a prefill chunk. The reported peak
  does not show this, as PyTorch takes whatever memory there is before it gives back its cache. So after any change that
  takes VRAM, test long prompts, images **and** videos. Chunks of 5440 tokens ran out of memory.
- **Chunk sizes of the Qwen models** must be multiples of the KV cache's blocks of 1088 tokens, or vLLM cuts them to the
  next smaller multiple. `kv-cache-dtype` and `mamba-ssm-cache-dtype` change the block size.
- **RAM:** the container is limited to 26 GiB, which includes the page cache. With the default, the processes use ~22.6
  GiB (~17.3 GiB for the experts and the embedding, 1.7 GiB for the KV cache and 0.8 GiB for the vision tower), and 2.4
  GiB of their cold pages are in the swap. 5.7-6.9 GiB stay available
  ([in the changelog](changelog.md#the-ram-limit-2026-12-22)).
- **Disk:** Qwen4's n-gram table (41 GB) is read from the checkpoint file while serving, so the checkpoint belongs on
  the SSD.

## Commands

The benchmarks of the running server, from the root of the repository:

```sh
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --depth 6400 32000 100000 --prompt-tokens 6700 --timeout 7200 \
    --server-config vllm-t480/config-qwen4-35b-a3b-nvfp4.yaml --label "..."
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 8000 60000 --logprobs 20 --timeout 7200 --label "..." \
    --reference "vllm-t480 qwen4-35b-a3b, NVFP4 KV cache, FP8 indexer keys, 262144 tokens, CPU vision"
uv run -m agx_ai.benchmark.media_check image repeat video --url http://localhost:9931 \
    --env-file llama-cpp/llama-cpp.env
```

The benchmark takes ~1.5 h, a 255k-token context (`--tests depth --depth 255000 --long-requests 1`) ~40 min more. For
E2B, use `--depth 6400 16000 32000 --prompt-tokens 64000`, and for 26B-A4B, `--depth 6400 --prompt-tokens 14800`. The
commands of the earlier experiments are in the
[changelog](changelog.md#commands-of-the-earlier-experiments).

To test other settings or patched files, put them into an override file (`environment` and `volumes` of the service
`vllm`), and start the server with it:

```sh
docker compose --project-directory vllm-t480 -f vllm-t480/docker-compose.yml -f override.yml up -d --force-recreate
```

The NVFP4 kernels' tests (in the image, ~3 min to compile the first time; `--run-slow -s` adds the prefill kernel's
time per layer against FP8 rows), and a stalled server's diagnosis (the engine's threads with their kernel wait
channels, and its Python and native stacks from a sidecar container that may trace it):

```sh
docker run --rm --gpus all -m 8g -v .:/w:ro -w /w --entrypoint sh ghcr.io/agenttix/agx-ai/vllm-pascal:latest -c \
    "uv pip install -q pytest && python3 -m pytest -p no:cacheprovider -o addopts= tests/vllm/patches/test_vllm_qsa_nvfp4.py"
pid=$(pgrep -f "VLLM::EngineCor" | head -1)
for t in /proc/$pid/task/*; do echo "$(basename $t) $(awk '{print $3}' $t/stat) $(cat $t/wchan) $(cat $t/comm)"; done
docker run --rm --pid=container:vllm-t480 --cap-add SYS_PTRACE --entrypoint /usr/local/bin/py-spy \
    ghcr.io/agenttix/agx-ai/vllm-pascal:latest dump --native --pid "$(docker exec vllm-t480 pgrep -f EngineCore | head -1)"
```

Building the image locally (from the root of the repository, ~25 min):

```sh
docker build -f vllm-t480/Dockerfile -t agx-ai/vllm-pascal:test .
```
