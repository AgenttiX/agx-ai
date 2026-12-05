# Qwen4-35B-A3B with vLLM on the RTX 3090 of agx-z2e

| Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), processreap/Qwen4-35B-A3B-W4A16 (GPTQ int4) with the MTP drafter's experts in int4 and an int8 lm_head ([Checkpoint](#checkpoint)), FP8 KV cache, FP16 Gated DeltaNet state, MTP 2 | 129024 | 21216 MiB peak with a 127524-token prompt (23506 MiB with the desktop) | ~45 GB (the container: mostly pinned, the PLE n-gram table of 41.9 GB and the token embedding) | chat 205 t/s, 201-207 t/s at 6.4-100k, edits 260 t/s | 7300-7980 t/s at 6.4-128k | Twice as fast as [llama.cpp](../llama-cpp-rtx3090/README.md#qwen4-35b-a3b) (chat 103 t/s, prompts 1750-2440 t/s), which gives 262144 tokens of context instead |
| The same with the routed experts of layers 0-3 on the Radeon VII ([`config-qwen4-35b-a3b-262k-rvii.yaml`](config-qwen4-35b-a3b-262k-rvii.yaml), [`rvii_experts/`](rvii_experts/README.md)) | 262144 | 21282 MiB peak with a 260644-token prompt (23580 MiB with the desktop); Radeon VII: 0.39 GiB per layer of the worker | ~45 GB | chat 189 t/s, 189-195 t/s at 6.4-100k, edits 247 t/s | 6490-6930 t/s at 6.4-260k | Not together with Flash-Next's `rvii-experts`; 1.8 times as fast as llama.cpp with the same context |
| **Default:** the same with the routed experts of layers 0-28 on the Radeon VII, prefill chunks of 2304 tokens as two micro-batches that keep both GPUs busy ([`config-qwen4-35b-a3b-1m-rvii.yaml`](config-qwen4-35b-a3b-1m-rvii.yaml)) | 1048576 | 21076 MiB peak with a 1047076-token prompt (23381 MiB with the desktop); Radeon VII: 11.2 GiB of experts | ~45 GB | chat 168 t/s, 162-177 t/s at 6.4-100k, edits 218 t/s | 5630-5690 t/s at 6.4-100k, 4490 t/s over the 1M-token prompt (3.9 min) | The model's maximum context, 4 times llama.cpp's, at 1.6 times its generation speed and 2.9 times its prompt speed |
| The same with int8 mixing projections of the hyper-connections and the experts of 3 layers in pinned RAM ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml)) | 262144 | 21308 MiB peak with a 260644-token prompt (23604 MiB with the desktop) | ~47 GB | chat 150 t/s, 146-155 t/s at 6.4-100k, edits 192 t/s | 5240-5670 t/s at 6.4-260k | For when the Radeon VII is busy; 1.5 times as fast as llama.cpp with the same context |

Files:
- [`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml): the `vllm serve --config` with 129024 tokens and no Radeon VII,
  every setting commented with its measured reason
  (`QWEN4_CONFIG=config-qwen4-35b-a3b.yaml docker compose up -d vllm`),
- [`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml): the variant with 262144 tokens of context
  (`QWEN4_CONFIG=config-qwen4-35b-a3b-262k.yaml docker compose up -d`; its checkpoint needs `--hc-bits 8`, see
  [Checkpoint](#checkpoint)),
- [`config-qwen4-35b-a3b-262k-rvii.yaml`](config-qwen4-35b-a3b-262k-rvii.yaml) and
  [`config-qwen4-35b-a3b-1m-rvii.yaml`](config-qwen4-35b-a3b-1m-rvii.yaml): the variants with 262144 and 1048576
  tokens and the experts of 4 or 29 layers on the Radeon VII (each config's line `# rvii-layers: ...`), with the
  worker of [`rvii_experts/`](rvii_experts/README.md) (the image `ghcr.io/agenttix/agx-ai/qwen4-rvii-experts`, the
  compose service `rvii-experts`, which idles with the other configs); the 1M one is the default of the compose file,
- [`docker-compose.yml`](docker-compose.yml): port 9931 and the model name `Qwen/Qwen4-35B-A3B`, the same as
  [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090) (stop that one and the other servers of the RTX 3090 first),
- [`Dockerfile`](Dockerfile) and [`qwen4.patch`](qwen4.patch): `vllm/vllm-openai:qwen4` (vLLM commit f247de72b,
  CUDA 13.2, pinned by digest) with the fixes below, built by
  [`../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml)
  as `ghcr.io/agenttix/agx-ai/vllm-qwen4`.
  The generic image of [`../vllm`](../vllm) is based on vLLM v0.33.0, which has no Qwen4 support.

This is the default configuration of agx-z2e for `uv run agx-ai start` (from the root of the repository), which pulls
the images, stops the other configurations of the RTX 3090 and the Radeon VII and starts this one. By hand:

```sh
docker compose -f ../llama-cpp-rtx3090/docker-compose.yml stop
docker compose -f ../vllm-rtx3090-flash-next/docker-compose.yml stop
docker compose up -d
```

## Hardware

| | |
|---|---|
| Computer | agx-z2e |
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-44-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-3466 in 4 channels (8 x 16 GB unbuffered ECC DIMMs), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop (~2.2 GiB of VRAM); driver 610.43.02, power limit 350 W, PCIe 4.0 x16 |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |
| Second GPU (the `rvii` variants) | AMD Radeon VII: gfx906 (Vega 20), 60 CUs, 16 GB HBM2 (16368 MiB), PCIe 3.0 x16, ROCm 7.14 of the vLLM gfx906 image |

See [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware) for the details.

## The model in vLLM

Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, `qwen4_exp` in vLLM) has 40 layers (30 Gated DeltaNet, 10 QSA
sparse attention with an indexer), 256 experts with 8 active, 4 hyper-connections, an MTP head, and a PLE n-gram
embedding table of 41 GB in BF16, which the model keeps in pinned RAM by default (`cpu_offload` of its engram
config). Its QSA KV cache is BF16 or FP8 (on sm_86, FP8 is stored as bytes and converted in the kernel).

### qwen4.patch

Problems of the `qwen4` image on a 24 GB GPU, fixed in `vllm/models/qwen4_exp/` and a few files of vLLM:

1. The MTP drafter allocated its own BF16 token embedding and lm_head (2 x 0.95 GiB) instead of sharing the
   target's: vLLM shares them only if the drafter has none of its own, and `in_single_pp_stage()` made it create
   them. Out of memory at load. The patch creates them on the `meta` device, declares `has_own_embed_tokens` and
   `has_own_lm_head` false, and skips them in `load_weights`.
2. `--offload-backend uva --cpu-offload-params embed_tokens` did nothing: the UVA offloader wraps only the modules
   of `make_layers`. The patch wraps the token embedding too (`get_offloader().wrap_modules`), -0.95 GiB of VRAM.
3. The lm_head ignored the checkpoint's quantization config, so an int8 lm_head did not load. The patch passes
   `quant_config` to it.
4. The same for the mixing projections of the hyper-connections (`hyperconnection.py`, 0.64 GB in BF16, built with
   `quant_config=None`): the patch passes the checkpoint's config unless it lists the down projection as ignored
   (vLLM's own check of the merged layer fails for BF16 checkpoints, as its packing has a padding component that no
   ignore list names), pads the merged down and injection projection to a multiple of 64 rows for Marlin when
   quantized, takes the Linear modules' GEMM instead of the fused kernels (sm_90 and sm_100 only, which need the BF16
   weight), skips the BF16 originals that stay in the linked shards of the checkpoint view, and lets
   `MergedColumnParallelLinear` pad a quantized layer (`linear.py`).
5. The PLE table (41.9 GB, `pin_memory=True`) took 64 GiB of RAM: PyTorch's caching host allocator rounds up to the
   next power of two. The patch pins memory of exactly its size (`empty_pinned` of
   [`../vllm/vllm.patch`](../vllm/vllm.patch), also for the UVA-offloaded weights): the container takes ~45 GB
   instead of ~67 GiB.
6. Experts offloaded with UVA (`cpu-offload-params: [experts]`) went back to the GPU after the Marlin repack, which
   rebinds the parameter's data but keeps its UVA marker (`model_loader/utils.py`, from `vllm.patch`).
7. The routed experts of the layers in `QWEN4_RVII_LAYERS` on the Radeon VII (`rvii.py`, the custom op
   `qwen4_rvii_moe` in the MoE block): see [`rvii_experts/README.md`](rvii_experts/README.md#how-it-works).
8. `dbo-schedule: offload-overlap`: micro-batches that keep both GPUs busy in prefill, see
   [Both GPUs at once](#both-gpus-at-once-2026-12-05-late-night).

## Checkpoint

[processreap/Qwen4-35B-A3B-W4A16](https://huggingface.co/processreap/Qwen4-35B-A3B-W4A16) (compressed-tensors GPTQ,
int4 with groups of 128) has the experts, attention, linear-attention and shared-expert projections in int4, and
the embedding, lm_head, the MTP drafter (with packed 3-D experts), the PLE table, the hyper-connections and the
indexer in BF16: 19.45 GiB on the GPU, which leaves no context next to the desktop.
[`../agx_ai/vllm/quantize_qwen4_mtp_experts.py`](../agx_ai/vllm/quantize_qwen4_mtp_experts.py) builds a view of it
in `~/.cache/vllm-models` (links to the original shards and a few new files):

- the MTP drafter's experts split per expert and quantized to int4 (groups of 128, symmetric, the best clip ratio
  per group; relative error 0.12, like GPTQ's), in the checkpoint's own format: -0.5 GiB,
- `--lm-head-int8`: the lm_head in int8 (groups of 128; relative error 0.007): -0.47 GiB. vLLM reads every tensor of
  a shard, so the view has a copy of the lm_head's shard without the BF16 lm_head (51 MB).

- `--hc-bits 8` (for the 262k variant): the mixing projections of the hyper-connections in int8 (groups of 128;
  relative error 0.009) in a new shard `model-hc.safetensors`: -312 MiB. The BF16 originals stay in the linked
  20 GB shard, and qwen4.patch skips them.

```sh
uvx --from huggingface_hub hf download processreap/Qwen4-35B-A3B-W4A16
docker run --rm --user 1000:1000 -v ~/.cache:/home/mika/.cache -e HF_HUB_CACHE=/home/mika/.cache/huggingface/hub \
  -v $PWD/..:/work -w /work --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-qwen4:latest \
  -m agx_ai.vllm.quantize_qwen4_mtp_experts --lm-head-int8 processreap/Qwen4-35B-A3B-W4A16 \
  /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp-int4-lmh8
# For config-qwen4-35b-a3b-262k.yaml:
docker run --rm --user 1000:1000 -v ~/.cache:/home/mika/.cache -e HF_HUB_CACHE=/home/mika/.cache/huggingface/hub \
  -v $PWD/..:/work -w /work --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-qwen4:latest \
  -m agx_ai.vllm.quantize_qwen4_mtp_experts --lm-head-int8 --hc-bits 8 processreap/Qwen4-35B-A3B-W4A16 \
  /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp-int4-lmh8-hc8
```

With the token embedding in pinned RAM, the model takes 18.0 GiB on the GPU.

## Optimization (2026-12-05, morning)

Measured with [`../agx_ai/benchmark`](../agx_ai/benchmark) (`bench_http`, `quality_http`); results in
[`../benchmark/results/agx-z2e-kubuntu.jsonl`](../benchmark/results/agx-z2e-kubuntu.jsonl) and
[`-quality.jsonl`](../benchmark/results/agx-z2e-kubuntu-quality.jsonl), labels starting with "vLLM Qwen4".
Common settings: one request at a time, CUDA graphs for decode with sizes 1-3, prefix caching,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` (the indexer's
512 MiB logits workspace ran out of memory in the startup profiling).

### Quality

Retrieval at 8000-75000 tokens (176 questions, the top 20 log-probabilities), MTP off, 80000 tokens of context:

| Variant | Correct | Same answers as the reference | Mean KLD | KLD 99 % | Changed top tokens |
|---|---|---|---|---|---|
| Reference: BF16 KV, BF16 lm_head, prefill chunks of 2048 | 158 | - | - | - | - |
| Noise floor: prefill chunks of 1024 | 159 | 164 | 0.0182 | 0.462 | 12 |
| FP8 KV | 156 | 159 | 0.0209 | 0.656 | 17 |
| FP8 KV, int8 lm_head | 157 | 162 | 0.0198 | 0.661 | 14 |

FP8 KV and the int8 lm_head are within ~1.1 times the noise floor: kept. (llama.cpp's `UD-Q4_K_XL` with an f16
cache: 161 correct.)

### Speed and memory

Prompt of 104900 tokens (96800 for the first), code context at 6.4k, 32k and 100k tokens:

| Variant | Context | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | Peak VRAM, server / total |
|---|---|---|---|---|---|---|
| BF16 lm_head, chunks of 2048 | 98304 | 168 t/s | 175 / 178 / - t/s | 225 t/s | 7614 t/s | 21720 / 24045 MiB (too full) |
| int8 lm_head, chunks of 2048 | 106496 | 205 t/s | 205 / 209 / 202 t/s | 261 t/s | 7552 t/s | 21398 / 23724 MiB |
| int8 lm_head, chunks of 1024 (final) | 106496 | 205 t/s | 202 / 199 / 218 t/s | 260 t/s | 6808 t/s | 21178 / 23496 MiB |
| the same, MTP 1 | 106496 | 199 t/s | 199 / 191 / 189 t/s | 220 t/s | - | 21156 / 23482 MiB |
| the same, MTP 3 | 102400 | 192 t/s | 197 / 191 / 198 t/s | 258 t/s | - | 21178 / 23513 MiB |

- The int8 lm_head is +22 % in generation: the BF16 lm_head (0.95 GiB) is read in every decode step.
- Prefill chunks of 1024 tokens instead of 2048 free 220 MiB (12k tokens of context) for -7 % in prompt processing.
- MTP 2 is the best; MTP 3 also needs more KV cache per request (106496 tokens did not start).
- Prefix caching worked in blocks of 2176 tokens with the FP32 state (1152 since the afternoon; vLLM aligns the
  attention blocks to the Gated DeltaNet state): shorter prompts are never reused; a returning 20k-token
  conversation starts after 0.11 instead of 2.98 s
  (`agx_ai.benchmark.vllm.prefix_return`).
- The KV cache of 1.95 GB holds 112581 tokens (FP8, ~17.3 KB per token); vLLM needs ~1.05 times the context.

## Optimization (2026-12-05, afternoon)

The same benchmarks; labels starting with "vLLM Qwen4" from "ssm fp16" on. Quality as above (MTP off, 80000 tokens),
against the same reference:

| Variant | Correct | Same answers as the reference | Mean KLD | KLD 99 % | Changed top tokens |
|---|---|---|---|---|---|
| Noise floor (from above) | 159 | 164 | 0.0182 | 0.462 | 12 |
| FP8 KV, int8 lm_head (the configuration of the morning) | 157 | 162 | 0.0198 | 0.661 | 14 |
| + FP16 Gated DeltaNet state | 162 | 166 | 0.0110 | 0.331 | 10 |
| + int8 mixing projections of the hyper-connections | 160 | 161 | 0.0215 | 0.581 | 15 |
| + int4 mixing projections of the hyper-connections | 126 | 82 | 0.710 | 9.89 | 94 |

Speed and memory (the prompt `max-model-len - 1500` tokens):

| Variant | Context | KV tokens | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | Peak VRAM, server / total |
|---|---|---|---|---|---|---|---|
| Morning (FP32 state, chunks of 1024) | 106496 | 112581 | 205 t/s | 202 / 199 / 218 t/s | 260 t/s | 6808 t/s | 21178 / 23496 MiB |
| FP16 state, chunks of 1024 | 124928 | 135498 | 200 t/s | 206 / 210 / 207 t/s | 261 t/s | 5300-5850 t/s | 21198 / 23280 MiB |
| FP16 state, chunks of 1152 | 124928 | 135498 | - | 208 / 198 / 195 t/s | - | 7165-7795 t/s | 21214 / 23728 MiB |
| FP16 state, int8 hyper-connections, chunks of 1024 | 124928 | 135498 | 193 t/s | 200 / 193 / 194 t/s | 250 t/s | 4820-5410 t/s | 20886 / 23315 MiB |
| **Final: FP16 state, chunks of 1152** | **129024** | **136784** | **205 t/s** | **201 / 205 / 207 t/s** | **260 t/s** | **7300-7980 t/s** | **21216 / 23506 MiB** |
| 262k: int8 hyper-connections, experts of 5 layers in RAM, chunks of 1024 | 262144 | 303202 | 131 t/s | 131 / 124 / 124 t/s | 167 t/s | 3380-3840 t/s | 20870 / 22917 MiB |
| 262k: the same, 4 layers | 262144 | 275830 | 139 t/s | 142 / 141 / 135 t/s | 178 t/s | 3740-4150 t/s | 20910 / 23269 MiB |
| 262k: the same, 3 layers | 262144 | 275830 | 150 t/s | 148 / 147 / 148 t/s | 194 t/s | 4140-4520 t/s | 21310 / 23668 MiB |
| **262k final: 3 layers, chunks of 1152** | **262144** | **275830** | **150 t/s** | **146 / 155 / 148 t/s** | **192 t/s** | **5240-5670 t/s** | **21308 / 23604 MiB** |

- **FP16 Gated DeltaNet state** (`mamba-ssm-cache-dtype: float16`; the checkpoint's `mamba_ssm_dtype` is FP32): the
  state of a GDN layer is 32 x 128 x 128 values, 2 MiB in FP32 per sequence. vLLM sizes the attention blocks to hold
  one state, so the blocks shrink from 2176 to 1152 tokens and the same 1.95 GB hold 20 % more tokens. Shorter prompts
  are now reused by the prefix cache (from 1152 tokens). Quality within the noise.
- **Prefill chunks of one block** (`max-num-batched-tokens: 1152`): with prefix caching, the scheduler ends each chunk
  at the next block boundary, where it saves the GDN state (`_mamba_block_aligned_split`). With blocks of 1152 tokens
  and chunks of 1024, every block took two steps (1024 + 128): prompts -20 %. Chunks of exactly one block: +35 % over
  that, and +10-17 % over the morning's configuration (blocks of 2176 = 1024 + 1024 + 128), for +16 MiB.
- **MoE kernel:** vLLM uses Marlin for the int4 experts on sm_86 (`moe-backend` unset). Measured at 124928 tokens with
  a 32000-token prompt: Marlin chat 206, edits 266, prompts 5704 t/s; `humming` 211, 268 and 5349 t/s (the same in
  generation, -6 % in prompts); `triton` 72, 93 and 2644 t/s, with the default config (vLLM has no tuned
  `E=256,N=512,device_name=NVIDIA_GeForce_RTX_3090,dtype=int4_w4a16.json`). Tuning Triton was not tried: decoding
  1-3 tokens is memory-bound, which Marlin is built for, and Triton would need to become three times faster.
- **Other BF16 weights on the GPU** (1.34 GiB besides the experts, the vision tower being off): the mixing projections
  of the hyper-connections (0.64 GB: 40 layers x 2 x a 256 x 8192 down and an 8192 x 256 up projection), the routers
  (40 MiB), the PLE key and value projections (40 MiB), the MTP drafter's attention and projections (~70 MiB), the
  indexers (28 MiB) and the scales of the int4 weights. Only the hyper-connections are worth quantizing:
  - int8: -312 MiB, but generation -4 % (chat 193, edits 250 t/s) and prompts -8 %, as Marlin is slower than
    cuBLAS on these matrices of K = 256 or N = 320; quality like the FP8 KV cache. Not worth it for 129024 tokens; in
    the 262k variant, it replaces most of one more layer of experts in RAM (~-7 % generation each).
  - int4: far beyond the noise (mean KLD 0.71, 126 correct).
  - The routers, the indexers and the MTP drafter's attention are small and sensitive; not tried.
- **262144 tokens** (`config-qwen4-35b-a3b-262k.yaml`): 3.62 GB of KV cache for 275830 tokens (1.05 times the
  context), from the int8 hyper-connections and the experts of the first 3 layers (0.39 GiB each) in pinned RAM with
  UVA. Each layer of experts in RAM costs ~7 % of generation (the GPU reads the selected experts over PCIe 4.0 in
  every step, ~1.4 ms per layer and step) and more of prompt processing (all experts of the layer for each chunk).
  3 layers leave ~1 GiB free next to the desktop like the main configuration.
- **RAM:** the container took ~67 GiB, of which 65 GiB shmem: PyTorch's caching host allocator rounded the 41.9 GB PLE
  table up to 64 GiB. With qwen4.patch, 45 GB.

## The Radeon VII (2026-12-05, evening)

The worker of [`rvii_experts/`](rvii_experts/README.md) keeps the routed experts of all 40 layers (15.47 GiB) in the
Radeon VII's VRAM, and vLLM sends it the routing and x of the layers in `QWEN4_RVII_LAYERS` (the first ones, a prefix
is not required) instead of computing their experts, whose weights it releases on the RTX 3090 (0.39 GiB per layer).
The results of all 40 layers matched vLLM's own experts within 2e-3 to 1e-2 of each output's range (BF16), in prefill
and decode. Labels "vLLM Qwen4 rvii ..." in the benchmark results.

Quality (as above, MTP off, 80000 tokens, against the same reference), with all 40 layers on the Radeon VII:

| Variant | Correct | Same answers as the reference | Mean KLD | KLD 99 % | Changed top tokens |
|---|---|---|---|---|---|
| Noise floor (from above) | 159 | 164 | 0.0182 | 0.462 | 12 |
| FP16 Gated DeltaNet state (the 129024-token configuration) | 162 | 166 | 0.0110 | 0.331 | 10 |
| + all 40 layers' experts on the Radeon VII | 161 | 162 | 0.0137 | 0.460 | 14 |

Speed and memory (the prompt `max-model-len - 1500` tokens, unless noted):

| Layers on the Radeon VII | Context | KV tokens | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | Peak VRAM, server / total |
|---|---|---|---|---|---|---|---|
| none (the 129024-token configuration) | 129024 | 136784 | 205 t/s | 201 / 205 / 207 t/s | 260 t/s | 7300-7980 t/s | 21216 / 23506 MiB |
| 0-39, first version of vLLM's side | 129024 | 136784 | 149 t/s | 146 / 152 / 148 t/s | 193 t/s | 1780-1820 t/s (6k prompt) | 6138 / 8442 MiB |
| 0-39 | 129024 | 136784 | 164 t/s | 160 / 166 / 166 t/s | 212 t/s | 3200-3320 t/s | 6138 / 8430 MiB |
| **0-3** | **262144** | **275830** | **189 t/s** | **189 / 195 / 194 t/s** | **247 t/s** | **6490-6930 t/s** | **21282 / 23580 MiB** |
| 0-31, 14.6 GB of KV cache | 1048576 | 1190336 | - | - | - | 3040 t/s (1047076 tokens) | 21192 / 23498 MiB |
| 0-29 | 1048576 | 1113830 | 170 t/s | 167 / 168 / 175 t/s | 221 t/s | 3710-3910 t/s; 3120 t/s over 1047076 tokens | 21056 / 23358 MiB |
| (for comparison: 3 layers in RAM, int8 hyper-connections) | 262144 | 275830 | 150 t/s | 146 / 155 / 148 t/s | 192 t/s | 5240-5670 t/s | 21308 / 23604 MiB |

- **Generation:** each layer on the Radeon VII costs ~0.7 % (the round trip, ~50-100 µs per layer and step for 1-3
  tokens, minus the RTX 3090's own experts); a layer in RAM ~7 %. The 262k variant no longer needs the int8
  hyper-connections either (they cost 4 %).
- **Prompts:** the worker takes ~6 ms per layer and 1152-token chunk (real prompts use 80-220 of a layer's 256
  experts), while the RTX 3090 waits: ~1.5 % per layer. The first version of vLLM's side polled in every program of
  the copy kernel with volatile loads (6.7 ms per response of 1152 tokens instead of 0.19 ms); the worker first launched
  the down projection per expert (14.5 instead of 6.4 ms).
- **Context:** the model's maximum, 1048576 tokens, needs ~12.3 KB of KV cache per token (FP8 QSA layers, the GDN
  state per block); 29-30 layers free enough (see below). A 1M-token prompt takes 3.9 min (see the micro-batches below).
- The worker loads the layers of `QWEN4_RVII_LAYERS` (0.39 GiB each; the measurements above had all 40 loaded, 16.9
  of 17.2 GB with the prefill buffers of 2304 tokens). The `rvii` variants and Flash-Next's `rvii-experts` exclude
  each other (the latter fills the Radeon VII).

### Optimizing the 1M configuration (2026-12-05, night)

The prompt `max-model-len - 1500` tokens where noted, else 100000; one run each, the baseline repeated (prompts
3710-3910 in the first run).

| Variant | Layers on the Radeon VII | KV tokens | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | Peak VRAM, server / total |
|---|---|---|---|---|---|---|---|
| Baseline (above) | 0-29 | 1113830 | 169 t/s | 171 / 168 / 171 t/s | 220 t/s | 3710-3810 t/s | 21056 / 23365 MiB |
| Prefill chunks of 2304 tokens | 0-29 | 1113830 | 169 t/s | 170 / 168 / 170 t/s | 222 t/s | 3940-4150 t/s | 21338 / 23646 MiB |
| MTP 3 | 0-29 | 1109070 | 157 t/s | 160 / 161 / 156 t/s | 215 t/s | 3720-3910 t/s | 21058 / 23353 MiB |
| KV cache 12.98 GB (1.01 times the context), 1M-token prompt | 0-27 | 1058701 | 167 t/s | 173 / 165 / 169 t/s | 222 t/s | 3840-4040 t/s; 3220 t/s over 1047076 tokens | 21176 / 23472 MiB |
| **Both, 1M-token prompt** | **0-28** | **1058701** | **169 t/s** | **169 / 171 / 170 t/s** | **221 t/s** | **4000-4190 t/s; 3330 t/s over 1047076 tokens** | **21078 / 23374 MiB** |

- **The KV cache** needs to hold only one request of 1048576 tokens (1.01 times, which vLLM checks at startup); the
  first configuration's 6 % more cost 2 layers on the Radeon VII.
- **Chunks of 2304 tokens** (two prefix-cache blocks) cost ~280 MiB of activations, i.e. one layer more on the Radeon
  VII, and gain 5-7 % in prompts, as the worker takes ~10 % less time per token (11.7 instead of 2 x 6.4 ms).
- **MTP 3** stays slower than 2, as without the Radeon VII.
- **Generation** is the same within the noise with 28-30 layers (each costs ~0.7 %).

The worker's prefill (profiled with `rocprofv3` for 1152 tokens with random routing): gate/up 3.6 ms, down 1.65 ms
(10.7 and 11.7 TFLOPS, ~40 % of the FP16 peak of `v_dot2_f32_f16`, ~70 % of the instruction issue), y 0.1 ms, the
copies of x and y and the CPU's sort ~1.1 ms. Tried in the kernels, none faster: 16 tokens per wave instead of 8, 2 or
8 packed rows at a time instead of 4 (gate/up) or 8 (down), the activations with vector instead of scalar loads,
cached instead of non-temporal weight loads, the items in column-block order; and fewer instructions per weight with
the offset of the int4 values and the group's scale applied to each group's sum instead of each weight (FP16
denormals: flushed by `v_dot2_f32_f16`; the magic number 1024: correct, but gate/up 5.2 instead of 3.6 ms and down
2.4 instead of 1.65 ms, with 86 VGPRs or more accumulators per group). In decode, the latency (1 token 47 µs, 3
tokens 99 µs, p99 54 and 112 µs) is bound by the experts' weights, as in Flash-Next's worker.

## Both GPUs at once (2026-12-05, late night)

In prefill, the RTX 3090 waited for the Radeon VII in each of the 29 layers (the worker's ~11.7 ms per 2304-token
chunk and layer, about half of a chunk's time). `qwen4.patch` adds `dbo-schedule: offload-overlap` to vLLM's dual
batch overlap (model runner v2, `enable-dbo`): each chunk of at least `dbo-prefill-token-threshold` tokens runs as
two micro-batches on one CUDA stream, in the runner's two threads, which hand over at the MoE op of each layer on the
Radeon VII. The op commits its micro-batch's request (each into its own prefill slot of the worker, protocol version
2) and yields, so the RTX 3090 computes the other micro-batch's attention and shared expert while the Radeon VII
computes the experts. Unlike vLLM's other schedules, there is no all-to-all and no second workspace, so the memory
is the same. vLLM refused DBO for hybrid models and Qwen4's PLE and QSA; the patch allows it for this schedule:

- The Gated DeltaNet and PLE short-conv states of a request split between the micro-batches use the state slots of
  the whole batch: the first micro-batch writes the state of its part, the second continues from it. Without that,
  the first one's own sequence length selected a block that the prefix-caching align mode had not allocated (the null
  block), and the PLE short conv skipped it: retrieval KLD 0.053 instead of 0.013, found by dumping the hidden states
  of each layer against a run with chunks of 1152 tokens (the same split).
- Per-micro-batch rows in the batch-wide buffers: the PLE n-gram prefetch (pinned and GPU) and the hidden states for
  the MTP drafter (without that, the drafter of the first micro-batch read the second one's states: edits at 71 %
  instead of 89 % acceptance); the n-gram context of a request that started in the first micro-batch.

The 1M configuration (layers 0-28 on the Radeon VII, the prompt 1047076 tokens; quality as above, MTP off, 80000
tokens, against the same reference):

| Variant | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | Peak VRAM, server / total | Mean KLD | Changed top tokens | Correct |
|---|---|---|---|---|---|---|---|---|
| Without micro-batches (above) | 169 t/s | 169 / 171 / 170 t/s | 221 t/s | 4000-4190 t/s; 3330 t/s over 1047076 tokens | 21078 / 23374 MiB | 0.0134 | 14 | 160 |
| **Two micro-batches of 1152 tokens** | **168 t/s** | **177 / 167 / 162 t/s** | **218 t/s** | **5630-5690 t/s; 4490 t/s over 1047076 tokens** | **21076 / 23381 MiB** | **0.0139** | **13** | **162** |

Prompts +35-40 % at the same memory and quality; generation is unchanged (decode runs as one batch, as
`dbo-decode-token-threshold` is never reached).

## Not tried

- Splitting a layer's experts between the RTX 3090 and the Radeon VII, so that both compute in parallel (the
  round trip alone takes about as long as the RTX 3090's own experts of a layer in decode).
- The micro-batches with the 262k configuration (4 layers on the Radeon VII, less to overlap), and chunks of 4608
  tokens as two micro-batches of 2304 (the worker's time per token falls ~10 % again, for ~560 MiB of activations).
- The MTP layer's experts on the Radeon VII (0.39 GiB like a layer, but two round trips per step).
- The PLE table on disk (`engram-config: {"disk_offload": true}`) instead of pinned RAM, to free ~41 GB of RAM.
- More than one request at a time.
- Image and video input (the vision tower would take VRAM from the context).
- Tuning Triton's MoE kernel (see above).
