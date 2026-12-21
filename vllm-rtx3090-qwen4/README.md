# Qwen4-35B-A3B with vLLM on the RTX 3090 of agx-z2e

| Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), processreap/Qwen4-35B-A3B-W4A16 (GPTQ int4) with Qwen's updated MTP drafter of 2026-12-07 (its experts in int4) and an int8 lm_head ([Checkpoint](#checkpoint)), FP8 KV cache, FP16 Gated DeltaNet state, MTP 3 | 129024 | 21284 MiB peak with a 127524-token prompt (22792 MiB with the desktop) | ~45 GB (the container: mostly pinned, the PLE n-gram table of 41.9 GB and the token embedding) | chat 267 t/s, 264-278 t/s at 6.4-100k, edits 401 t/s | 7410-7960 t/s at 6.4-128k | Since 2026-12-09 with decode kernels of `qwen4.patch`, drafting from the 49152 most frequent tokens and humming for the dense layers: +23-33 % ([Decode kernels](#decode-kernels-2026-12-09)). 2.6 times as fast as [llama.cpp](../llama-cpp-rtx3090/README.md#qwen4-35b-a3b) (chat 103 t/s, prompts 1750-2440 t/s), which gives 262144 tokens of context instead |
| The same with the routed experts of layers 0-4 on the Radeon VII and prefill chunks of 2304 tokens as two micro-batches ([`config-qwen4-35b-a3b-262k-rvii.yaml`](config-qwen4-35b-a3b-262k-rvii.yaml), [`rvii_experts/`](rvii_experts/README.md)) | 262144 | 21266 MiB peak with a 260644-token prompt (22813 MiB with the desktop); Radeon VII: 0.39 GiB per layer of the worker, 6.2 GiB with the vision tower | ~45 GB | chat 238 t/s, 232-252 t/s at 6.4-100k, edits 366 t/s; two agents 170 t/s each (with 2 drafted tokens, before the decode kernels) | 7480-7960 t/s at 6.4-100k, 7537 t/s over a 260644-token prompt; an image in 1.4 s, a 10-s video in 6.2 s | Not together with Flash-Next's `rvii-experts`; 2.3 times as fast as llama.cpp with the same context |
| **Default:** the same with the routed experts of layers 0-28 on the Radeon VII, MTP 3, prefill chunks of 2304 tokens as two micro-batches that keep both GPUs busy, CPU KV offloading of 16 GiB, 2 requests at once, images and videos with the vision tower on the Radeon VII ([`config-qwen4-35b-a3b-1m-rvii.yaml`](config-qwen4-35b-a3b-1m-rvii.yaml)) | 1048576 | 21218 MiB peak with a 1047076-token prompt (22796 MiB with the desktop); Radeon VII: 11.2 GiB of experts, 15.3 GiB at most with the vision tower | ~45 GB + 17.2 GB of CPU KV cache | chat 215-220 t/s, 208-232 t/s at 6.4-100k, edits 342-345 t/s; before the decode kernels 172 / 160 / 155 t/s at 250k / 500k / 1M, two agents 144 t/s each (241 t/s in total) | 6460-7760 t/s at 6.4-100k, 5713 t/s over the 1M-token prompt (3.1 min); an image in 1.5 s, a 10-s video in 6.2 s | Since 2026-12-09 evening with the decode requests to the Radeon VII in two launches: edits +10 %, chat +11 %, code context +5-10 % ([The requests to the Radeon VII](#the-requests-to-the-radeon-vii-2026-12-09)); since 2026-12-09 with the decode kernels of `qwen4.patch` and drafting from the 49152 most frequent tokens: chat +11 %, code context +17-19 %, edits +15 % ([Decode kernels](#decode-kernels-2026-12-09)); since 2026-12-08 with Qwen's updated MTP head and 3 drafted tokens. The model's maximum context, 4 times llama.cpp's, at ~2 times its generation speed and over 3 times its prompt speed; a returning 100k-token conversation in 0.33 s |
| The same with int8 mixing projections of the hyper-connections and the experts of 3 layers in pinned RAM ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml)) | 262144 | 21308 MiB peak with a 260644-token prompt (23604 MiB with the desktop), ~120 MiB more with the draft vocabulary | ~47 GB | chat 172 t/s, 169-182 t/s at 6.4-100k, edits 257 t/s | 5240-5670 t/s at 6.4-260k | For when the Radeon VII is busy; Marlin instead of humming for its int8 mixing projections (humming: +460 MiB). 1.7 times as fast as llama.cpp with the same context |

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
  [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090) (stop that one and the other servers of the RTX 3090 first), and
  the service `rvii-vision` for images and videos (the vision tower on the Radeon VII),
- [`Dockerfile`](Dockerfile) and [`qwen4.patch`](qwen4.patch): vLLM's nightly image of 2026-12-11 (commit b94097132,
  CUDA 13.2, pinned by digest; `vllm/vllm-openai:qwen4` until then, see
  [The nightly of 2026-12-11](#the-nightly-of-2026-12-11)) with the fixes below and [`draft_vocab.txt`](draft_vocab.txt) (the token ids that the
  MTP drafter drafts from, [Decode kernels](#decode-kernels-2026-12-09); the build context is the root of the
  repository), built by
  [`../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml)
  as `ghcr.io/agenttix/agx-ai/vllm-qwen4`.
  Not the generic image of [`../vllm`](../vllm): the Qwen4 implementation of v0.35.0 is older than that of both.

[`../vllm-rtx3090-hyperqwen-qwen4`](../vllm-rtx3090-hyperqwen-qwen4/README.md) serves the same model with HyperQwen's
image (the default of agx-z2e since 2026-12-15): one request at a time, 524288 tokens (the K/V in RAM), images and
videos with the vision tower on the Radeon VII, and on 2026-12-15 chat
+33 %, generation at depth +19-23 %, edits +68 % and prompts 0 to -22 % against the default configuration below
(against the 129k configuration: chat +10 %, the same at depth, edits +42 %).

Until 2026-12-15 this was the default configuration of agx-z2e for `uv run agx-ai start` (now
[`../vllm-rtx3090-hyperqwen-qwen4`](../vllm-rtx3090-hyperqwen-qwen4/README.md)); `uv run agx-ai start vllm-rtx3090-qwen4` (from the root of the repository) pulls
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

Problems of vLLM on a 24 GB GPU, fixed in `vllm/models/qwen4_exp/` and a few files of vLLM. The nightly of 2026-12-11
does items 1, 3 and the PLE table of item 5 by itself, so they are no longer in the patch:

1. (Upstream now) The MTP drafter allocated its own BF16 token embedding and lm_head (2 x 0.95 GiB) instead of sharing the
   target's: vLLM shares them only if the drafter has none of its own, and `in_single_pp_stage()` made it create
   them. Out of memory at load. The patch creates them on the `meta` device, declares `has_own_embed_tokens` and
   `has_own_lm_head` false, and skips them in `load_weights`.
2. `--offload-backend uva --cpu-offload-params embed_tokens` did nothing: the UVA offloader wraps only the modules
   of `make_layers`. The patch wraps the token embedding too (`get_offloader().wrap_modules`), -0.95 GiB of VRAM.
3. (Upstream now) The lm_head ignored the checkpoint's quantization config, so an int8 lm_head did not load. The patch passes
   `quant_config` to it.
4. The same for the mixing projections of the hyper-connections (`hyperconnection.py`, 0.64 GB in BF16, built with
   `quant_config=None`): the patch passes the checkpoint's config unless it lists the down projection as ignored
   (vLLM's own check of the merged layer fails for BF16 checkpoints, as its packing has a padding component that no
   ignore list names), pads the merged down and injection projection to a multiple of 64 rows for Marlin when
   quantized, takes the Linear modules' GEMM instead of the fused kernels (sm_90 and sm_100 only, which need the BF16
   weight), skips the BF16 originals that stay in the linked shards of the checkpoint view, and lets
   `MergedColumnParallelLinear` pad a quantized layer (`linear.py`).
5. (Upstream now for the PLE table; the patch does it for the UVA-offloaded weights) The PLE table (41.9 GB, `pin_memory=True`) took 64 GiB of RAM: PyTorch's caching host allocator rounds up to the
   next power of two. The patch pins memory of exactly its size (`empty_pinned` of
   [`../vllm/v0.34.patch`](../vllm/v0.34.patch), also for the UVA-offloaded weights): the container takes ~45 GB
   instead of ~67 GiB.
6. Experts offloaded with UVA (`cpu-offload-params: [experts]`) went back to the GPU after the Marlin repack, which
   rebinds the parameter's data but keeps its UVA marker (`model_loader/utils.py`, from `v0.34.patch`).
7. The routed experts of the layers in `QWEN4_RVII_LAYERS` on the Radeon VII (`rvii.py`, the custom op
   `qwen4_rvii_moe` in the MoE block): see [`rvii_experts/README.md`](rvii_experts/README.md#how-it-works).
8. `dbo-schedule: offload-overlap`: micro-batches that keep both GPUs busy in prefill, see
   [Both GPUs at once](#both-gpus-at-once-2026-12-05-late-night).
9. vLLM refused CPU KV offloading with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`config/vllm.py`); the
   native offloading registers no GPU memory, so the patch allows it (as [`../vllm/v0.34.patch`](../vllm/v0.34.patch)).
10. The vision tower outside the RTX 3090 with `QWEN38_VISION_DEVICE=rvii` (or `cpu`): the model builds the
    `CpuVisionTower` of [`../agx_ai/vllm/hyperqwen/cpu_vision.py`](../agx_ai/vllm/hyperqwen/cpu_vision.py) (copied
    into the image), which sends the pixels to the Radeon VII's vision service, and the encoder runner leaves the
    encoder's inputs on the CPU (`mm_encoder_inputs_on_cpu`, as in [`../vllm/v0.34.patch`](../vllm/v0.34.patch)).
    See [Images and videos](#images-and-videos-2026-12-06).
11. Dual batch overlap with the vision tower (`config/vllm.py`): vLLM refused it for multimodal models, but the
    micro-batches slice the encoder's embeddings and the M-RoPE positions (`slice_model_inputs`); only deepstack
    features (a side buffer of the model, which Qwen4 does not have) would not be.
12. A decode request next to a prefill split into micro-batches (`max-num-seqs: 2`) crashed: the micro-batch's
    input batch kept the draft-token counts of the whole batch (`ubatch_utils.py`).
13. A step with the last chunk of a prompt runs without micro-batches (`model_runner.py`): with micro-batches, the
    prefix cache served a stale Gated DeltaNet state to the next request with the same prefix, and its answer could be
    garbage. See [A stale prefix-cache state](#a-stale-prefix-cache-state-with-micro-batches-2026-12-06).
14. The QSA indexer in prefill (`ops/qsa_indexer.py`, the new `ops/qsa_prefill_topk.py`): Triton tiles tuned for the
    RTX 3090 for its logits, and a top-k that reads the logits about twice instead of four times for rows of at least
    65536 compressed blocks (contexts from 262144 tokens). See
    [The indexer on the RTX 3090](#the-indexer-on-the-rtx-3090-2026-12-07).
15. Drafting from the most frequent tokens (`draft_vocab.py`, `QWEN4_DRAFT_VOCAB`), the mixing projections of the
    hyper-connections for 1-16 tokens in two Triton launches (`ops/hc_small_m.py`, `hyperconnection.py`), and the
    MoE routing of 1-16 tokens in one (`ops/moe_route.py`, `moe_decode.py`, `model.py`). See
    [Decode kernels](#decode-kernels-2026-12-09).
16. The decode requests to the Radeon VII in two launches instead of ~10 (`rvii.py`: `_route_commit`, `_wait_copy`;
    `QWEN4_RVII_FUSED=0` turns it off). See
    [The requests to the Radeon VII](#the-requests-to-the-radeon-vii-2026-12-09).

## Checkpoint

[processreap/Qwen4-35B-A3B-W4A16](https://huggingface.co/processreap/Qwen4-35B-A3B-W4A16) (compressed-tensors GPTQ,
int4 with groups of 128) has the experts, attention, linear-attention and shared-expert projections in int4, and
the embedding, lm_head, the MTP drafter (with packed 3-D experts), the PLE table, the hyper-connections and the
indexer in BF16: 19.45 GiB on the GPU, which leaves no context next to the desktop.
[`../agx_ai/vllm/quantize/qwen4_mtp_experts.py`](../agx_ai/vllm/quantize/qwen4_mtp_experts.py) builds a view of it
in `~/.cache/vllm-models` (links to the original shards and a few new files):

- the MTP drafter's experts split per expert and quantized to int4 (groups of 128, symmetric, the best clip ratio
  per group; relative error 0.12, like GPTQ's), in the checkpoint's own format: -0.5 GiB,
- `--lm-head-int8`: the lm_head in int8 (groups of 128; relative error 0.007): -0.47 GiB. vLLM reads every tensor of
  a shard, so the view has a copy of the lm_head's shard without the BF16 lm_head (51 MB).

- `--mtp-from Qwen/Qwen4-35B-A3B` (since 2026-12-08): the MTP drafter from Qwen's original checkpoint, whose MTP
  weights Qwen updated on 2026-12-07 (commit `e45bb9529f`, "to improve generation speed"; processreap's copy is the
  original one). Only the 3 shards with `mtp.*` tensors are needed (9.7 GB); all 31 MTP tensors changed (relative
  difference 0.007-0.69), and the 960 other tensors of those shards that the W4A16 checkpoint keeps in BF16 are
  bit-identical. See [The updated MTP head](#the-updated-mtp-head-2026-12-08).
- `--hc-bits 8` (for the 262k variant): the mixing projections of the hyper-connections in int8 (groups of 128;
  relative error 0.009) in a new shard `model-hc.safetensors`: -312 MiB. The BF16 originals stay in the linked
  20 GB shard, and qwen4.patch skips them.

```sh
uvx --from huggingface_hub hf download processreap/Qwen4-35B-A3B-W4A16
# The updated MTP head (each file separately: with --include, the CLI ignores explicitly listed files)
for f in model.safetensors.index.json model-00031-of-00033.safetensors model-00032-of-00033.safetensors \
    model-00033-of-00033.safetensors; do
  uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B $f --revision e45bb9529f
done
docker run --rm --user 1000:1000 -v ~/.cache:/home/mika/.cache -e HF_HUB_CACHE=/home/mika/.cache/huggingface/hub \
  -v $PWD/..:/work -w /work --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-qwen4:latest \
  -m agx_ai.vllm.quantize.qwen4_mtp_experts --lm-head-int8 --mtp-from Qwen/Qwen4-35B-A3B \
  processreap/Qwen4-35B-A3B-W4A16 /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp1207-int4-lmh8
# For config-qwen4-35b-a3b-262k.yaml:
docker run --rm --user 1000:1000 -v ~/.cache:/home/mika/.cache -e HF_HUB_CACHE=/home/mika/.cache/huggingface/hub \
  -v $PWD/..:/work -w /work --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-qwen4:latest \
  -m agx_ai.vllm.quantize.qwen4_mtp_experts --lm-head-int8 --hc-bits 8 --mtp-from Qwen/Qwen4-35B-A3B \
  processreap/Qwen4-35B-A3B-W4A16 /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp1207-int4-lmh8-hc8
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

## Integer prefill on the Radeon VII, 262k with micro-batches, CPU KV offloading (2026-12-06)

With both GPUs busy, the worker's prefill was the longer of the two in each layer. Its phases for a 2304-token
micro-batch (`Q4R_PF_STATS=1`, FP16 kernels, 11.6 ms): gate/up ~6 ms, down ~3 ms, the copies of x in and y out ~1.5
ms, the CPU's sort 0.1 ms. Changes (see [`rvii_experts/README.md`](rvii_experts/README.md)):

- **Integer kernels:** the activations (x, and SiLU(gate) * up) quantized per 64 values to 8 bits in two 4-bit
  planes, multiplied with the int4 weights as they are by `v_dot8_u32_u4` (two instructions per packed int32 instead
  of four FP16 dot2 plus the conversion of the weights).
- **Pipelining:** each slot has its own buffers, and the copies of x in and y out run on their own streams, so they
  overlap with the other slot's kernels.

`bench.py --prefill 2304` (random routing, layers 0-28), from the request to the answer, and the error against an
FP64 reference (of the output's range):

| Prefill kernels | Time | RMS error |
|---|---|---|
| FP16 (before) | 11.6 ms | 1.7e-3 (the BF16 output) |
| 16-bit integer activations | 11.1 ms | - |
| 12-bit | 9.6 ms | 1.8e-3 |
| **8-bit (the default)** | **7.6-7.8 ms** | **1.1e-2** |

Quality in vLLM (1M configuration with the micro-batches, layers 0-28; MTP off, 80000 tokens, against the same
reference as above):

| Worker | Mean KLD | KLD 99 % | Changed top tokens | Correct |
|---|---|---|---|---|
| Noise floor (from above) | 0.0182 | 0.462 | 12 | 159 |
| 12-bit | 0.0118 | 0.350 | 12 | 159 |
| 8-bit | 0.0174 | 0.510 | 12 | 163 |

The prompt logprobs of a 5904-token prompt (`prompt_logprobs`), mean / 99 % of \|Δ logprob\|: two runs with the
same worker differ by 0.035-0.038 / 0.53-0.59, any two kernels by 0.066-0.071 / 0.79-0.86 (FP16 vs 12-bit 0.066-0.068,
FP16 vs 8-bit 0.069-0.071, 12-bit vs 8-bit 0.071). So a different rounding moves the logprobs, but the 8-bit
activations hardly more than the 12-bit ones: within the noise of the retrieval test except its 99th percentile.

Speed and memory (prompts: the code contexts of 6.4-100k and the edits; the 1M and 262k runs had a prompt of
`max-model-len - 1500` tokens too, the others one of 100000):

| Configuration | Layers on the Radeon VII | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | Peak VRAM of the server |
|---|---|---|---|---|---|---|
| 1M, FP16 worker (before) | 0-28 | 168 t/s | 177 / 167 / 162 t/s | 218 t/s | 5630-5690 t/s; 4490 t/s over 1047076 tokens | 21076 MiB |
| 1M, 12-bit, pipelined | 0-28 | 172 t/s | 167 / 167 / 168 t/s | 219 t/s | 6830-7170 t/s | 21074 MiB |
| 1M, 8-bit, pipelined | 0-28 | 169 t/s | 178 / 176 / 176 t/s | 219 t/s | 7650-8290 t/s | 21074 MiB |
| 1M, 8-bit, chunks of 4608 (worker built with `Q4R_PF_MAXT=4608`) | 0-30 | 167 t/s | 169 / 174 / 176 t/s | 214 t/s | 7990-8330 t/s; 5630 t/s over 1047076 tokens | 20716 MiB |
| **1M final: 8-bit, CPU KV offloading** | **0-28** | **166-171 t/s** | **164-170 / 162-172 / 162-170 t/s** | **217 t/s** | **7590-8230 t/s; 5450 t/s over 1047076 tokens (3.2 min)** | **21076 MiB** |
| The same without CPU KV offloading (2 runs, alternating with 2 of the above) | 0-28 | 166-170 t/s | 170-178 / 164 / 138-168 t/s | - | 7620-7860 t/s | - |
| 262k before: chunks of 1152 | 0-3 | 189 t/s | 189 / 195 / 194 t/s | 247 t/s | 6490-6930 t/s | 21282 MiB |
| 262k, micro-batches of 576 | 0-3 | 187 t/s | 195 / 196 / 197 t/s | 246 t/s | 4960-5830 t/s | 21300 MiB |
| **262k final: chunks of 2304 as micro-batches of 1152** | **0-4** | **188 t/s** | **188 / 187 / 189 t/s** | **245 t/s** | **7260-8060 t/s** | **21160 MiB** |

- **Prompts with 1M tokens of context:** +35-45 % (7590-8230 instead of 5630-5690 t/s), a 1M-token prompt in 3.2
  instead of 3.9 min. With 129024 tokens and no Radeon VII: 7300-7980 t/s; the Radeon VII now keeps up.
- **Chunks of 4608** need two more layers on the Radeon VII for the activations and a worker with larger buffers;
  prompts +0-5 % (one run), generation -1.4 % for the two layers: not adopted.
- **The 262k configuration** with micro-batches: chunks of 1152 split into 576 are slower than without the split;
  chunks of 2304 need one more layer on the Radeon VII and give +13-16 % in prompts.
- **CPU KV offloading** (`kv-offloading-size: 16`, `kv-offloading-backend: native`): the KV cache of the 1M
  configuration holds 1.06M tokens, so a conversation is evicted only after more than that of other prompts (several
  agents); 16 GiB of pinned RAM (a 17.2 GB `/dev/shm` file) hold 1.36M tokens more (~12.4 KB per token with the GDN
  states). `prefix_return.py --tokens 100000 --evict 2 --evict-tokens 600000`: the conversation back in 0.33 s
  instead of 13.0 s (1.24 GB loaded). Greedy answers are not reproducible with this model (two hits in the GPU's prefix
  cache differ from each other in wording), so the comparison of the answers cannot check the restored KV cache; the
  answers say the same, and in the final run the restored one equalled the cold one. Generation is the same within
  the noise with and without it (above). vLLM refused the connector
  with `expandable_segments:True`; `qwen4.patch` lifts that check for the native offloading (as `v0.34.patch` does). No
  VRAM; RAM: ~49 GB left available with all of it.

Investigated and not implemented (by reasoning and measurements of the parts):

- **Hot experts on the RTX 3090** (the most used experts of each Radeon VII layer kept on the RTX 3090, the rest
  sent to the worker): a decode step (3 tokens with MTP 2, 24 picks per layer) skips the round trip only if all its
  picks are hot, which is rare unless the hot set covers ~97 % of the picks, i.e. most experts. No VRAM for that at
  1M tokens.
- **A layer's experts split between both GPUs:** both would compute in parallel, but each GPU then needs its part of
  every split layer's experts (~5.6 GB for 29 layers half and half), which the KV cache of 1M tokens has taken.
- **Int8 hyper-connections** (-0.32 GB, i.e. ~1 more layer's worth of VRAM for the KV cache): they cost 4 % of
  generation, a layer on the Radeon VII ~0.7 %.
- **The MTP layer's experts on the Radeon VII** (0.39 GiB): two more round trips per decode step (the drafter runs
  twice), ~1.4 %, for VRAM that the configurations do not need.

## The decode kernel on the Radeon VII (2026-12-06)

Of the ~100 µs of a decode request (3 tokens with MTP 2) to the worker, the CPU takes ~1 µs and the launch ~9 µs; the
rest is the kernel, which reads the experts at ~430 GB/s, close to what a plain read of the same 39 MB in the same
pattern reaches. With 3 waves per SIMD instead of 2, the kernel hides more of the memory latency: 3 tokens in 91
instead of 100 µs, 8 tokens in 203-206 instead of 234 µs (details in [`rvii_experts/README.md`](rvii_experts/README.md)).
A persistent kernel would save at most the launch, ~1 % of generation: not done.

## Two requests at once (2026-12-06)

`max-num-seqs: 2` (the KV cache is shared, so one request can still use all of it) and CUDA graphs for 1-6 decode
tokens. A decode next to a prefill split into micro-batches crashed until the micro-batches got their own draft-token
counts (`qwen4.patch`, item 12). 1M configuration (`concurrency` test of `bench_http.py`, and
[`concurrent_agents.py`](../agx_ai/benchmark/vllm/concurrent_agents.py) with 16000-token contexts in the prefix cache):

| Test | 1 request at a time | 2 at once |
|---|---|---|
| Two new 1024-token prompts, 512 tokens each, in total | 221 t/s (queued) | 181 t/s |
| Two agents with their contexts cached, in total | 169 t/s (185 t/s each, one after the other) | 241 t/s (144 t/s each) |
| One request alone | the same | the same |

Two agents get ~43 % more tokens in total (the final run below; 262k: 292 instead of 199 t/s). Two new prompts are
slower in total: each decode step then sends the Radeon VII 6 tokens, about twice the experts of 3, and the prefill
of one delays the other's decode.

One drafted token per request when two decode at once, two for one alone (`"num_speculative_tokens_per_batch_size":
[[1, 1, 2], [2, 2, 1]]` in `speculative-config`), to send the Radeon VII 4 tokens instead of 6: two agents at 238.5
and 244.9 t/s in total instead of 245.1 and 251.9 t/s (alternating runs): not adopted. The second draft is still worth
more than the experts it costs.

## Images and videos (2026-12-06)

Qwen4's vision tower is Qwen3-VL's (27 layers, hidden size 1152, patches of 16, no deepstack; BF16 weights under
`model.visual.`), so it runs where hyperqwen's does: in the `rvii-vision` service on the Radeon VII (FP16,
[`../agx_ai/vllm/hyperqwen/rvii_vision/server.py`](../agx_ai/vllm/hyperqwen/rvii_vision/server.py), next to the expert
worker), with the CPU as fallback when the service is not running (`cpu_vision.py`, FP32, 32 threads). The tower takes
no VRAM of the RTX 3090, so the context stays at 1048576 tokens; the text speed is unchanged (the final run below).
With the worker's 29 layers (11.9 GiB) the Radeon VII has ~4.5 GiB left: the service returns PyTorch's cached memory
after each request (`QWEN_VISION_EMPTY_CACHE=1`) and rests at ~1.4 GiB (peak 15698 of 16368 MiB in the final run, with
a video).

| Input | Tokens | Vision tower | Whole request |
|---|---|---|---|
| Image 1280x960 (1 megapixel at most) | 1003 | 1.09 s (CPU fallback: 5.9 s) | prompt 1.40-1.48 s |
| Video 10 s, 1280x720, 2 frames per second (64 frames and 12.6 megapixels at most) | 5940 | 4.1-4.2 s | 6.2-6.3 s with 113 generated tokens |

The video's description was correct (color bars, moving lines, a running timestamp). transformers 5 in the image takes
the pixel limits as `size` (`longest_edge`, `shortest_edge`) instead of `max_pixels`; vLLM refused dual batch overlap
for multimodal models, which `qwen4.patch` allows without deepstack (item 11).

## Long prompts (2026-12-06)

Prompt processing falls from ~7900 t/s at the start to ~4000 t/s near 1M tokens (5450-5490 t/s over the whole
prompt). The torch profiler (`profiler-config`, `/start_profile`) per 1152-token micro-batch:

| Part | Near the start | At ~900k tokens |
|---|---|---|
| Sparse-attention indexer, logits (`_qsa_mqa_paged_prefill_kernel`) | 3.6 ms | 58 ms |
| Its top-k (`persistent_topk_kernel`) | 2.1 ms | 55 ms |
| Sparse attention | ~22 ms | ~22 ms |
| The whole micro-batch | 143 ms | 252 ms |

The indexer scores every compressed block of the context for each token, so it grows linearly with the depth. A
larger logits buffer (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512` instead of 128, with one more layer on the Radeon VII
for the memory): the 1M prompt at 5645 instead of 5450-5490 t/s (+3 %) for 0.7 % of generation: not adopted. The
other top-k backends of QSA (`cooperative`, `flashinfer_gvr2`) need sm_90 or sm_100.

## A stale prefix-cache state with micro-batches (2026-12-06)

The final benchmark of the changes above found two agents at 73-87 t/s each instead of 141. The cause: after some
earlier prompts, the MTP drafter's tokens were all rejected, because the target's answers themselves were garbage
("duct Register Register ...") for a prompt whose prefix was in the cache, and correct for the same prompt without it.

With prefix caching, the scheduler lets the Gated DeltaNet backend save the state of the prompt's last cacheable block
boundary inside the prompt's last chunk (a "prefill checkpoint"), and publishes that block as cached. The backend
writes it only if the query starts at a block boundary and the checkpoint is at an aligned offset in it. The
micro-batches split that chunk at its midpoint, so neither of them wrote the checkpoint, and the next request with that
prefix restored the block's previous contents: zeros on a fresh server (a zeroed conv state, slightly worse answers),
another prompt's state after a long prompt had used the blocks (garbage). The production server had this since
the micro-batches of 2026-12-05.

Found by logging the restored state of the first GDN layer: the conv state of a cache hit at 14976 tokens summed to 0
on a fresh server and to 1.9e15 after a 120000-token prompt; the state of the same prompt computed without the hit
was fine. `qwen4.patch` (item 13) now runs a step with a prompt's last chunk as one batch; then the restored states
are identical in every run, and the answers and the MTP acceptance after a 120000-token prompt are normal. It costs
the overlap of one chunk per prompt (the final run below). The earlier quality tests (KLD, logprobs) could not catch
it, as they never returned to a prefix after other content had used its blocks.

Unlike the stale state, the remaining differences between a cold and a warm answer are noise: identical cold requests
(other cache salts) already move the top first-token log-probabilities by 0.1-0.5, also with the RTX 3090 alone
(`config-qwen4-35b-a3b.yaml`, no micro-batches) and with the image of before these changes, and flip near-ties ("The"
vs "Based" at -0.5 / -0.9). So `test_vllm_prefix_cache` of `../tests/benchmark/test_backends.py` now checks that the top first
tokens with and without the cached prefix are among each other's top 5, not that the first words are equal.

## The final run (2026-12-06)

Both rvii configurations with everything above (`agx-vllm-qwen4` with `qwen4.patch` items 10-13, the worker with 3
waves, `max-num-seqs: 2`, the vision tower on the Radeon VII), `bench_http.py` with `--repeat 2`, then
`concurrent_agents.py --depth 16000 --agents 1 2`, a 120000-token prompt, a returning 16000-token agent request
(answered correctly) and the 10-s video:

| Test | 1M (layers 0-28) | 262k (layers 0-4) |
|---|---|---|
| Chat | 170.5 t/s | 191.1 t/s |
| Generation at 6.4k / 32k / 100k | 168 / 177 / 165 t/s | 189 / 194 / 193 t/s |
| Edits | 223 t/s | 243 t/s |
| Prompts at 6.4k / 32k / 100k | 6890 / 7590 / 7630 t/s | 7690 / 7630 / 7390 t/s |
| The longest prompt | 1047076 tokens at 5488 t/s (3.2 min) | 260644 tokens at 7398 t/s |
| Image 1280x960 | prompt 1.47 s | prompt 1.39 s |
| Video 10 s (5940 tokens) | 6.2 s with 111 generated tokens | 6.2 s with 122 generated tokens |
| One agent, 16k context cached | 185 t/s | 215 t/s |
| Two agents at once | 144 t/s each, 241 t/s in total | 170 t/s each, 292 t/s in total |
| Peak VRAM, RTX 3090 (server / with the desktop) | 21108 / 23451 MiB | 21252 / 23573 MiB |
| Peak VRAM, Radeon VII | 15698 of 16368 MiB | 6214 MiB |

The single-request speeds are those of before (within the noise), and so is the 1M prompt (5450-5490 t/s before
item 13): running one chunk per prompt without micro-batches costs nothing measurable.

## Two requests in micro-batches: not done (2026-12-07)

Two decoding requests could run as two micro-batches like the prefill chunks, the RTX 3090 computing one request's
attention while the Radeon VII computes the other's experts. The measured step times rule it out. With MTP 2, one
request (3 tokens) decodes at 185 t/s on 1M and 215 t/s on 262k, about 2.1 tokens per step, i.e. 11.4 and 9.8 ms per
step; two at once (6 tokens) at 144 and 170 t/s each, i.e. 14.6 and 12.4 ms per step. The 24 more layers on the
Radeon VII thus cost 1.6 ms (3 tokens) and 2.2 ms (6 tokens) per step: the RTX 3090 waits ~1.9 ms per 3-token step of
1M and computes ~9.5 ms, mostly fixed costs (weights, launches) that hardly grow with the tokens. Two micro-batches of
3 tokens would take it ~19 ms of its own work per step, against 14.6 ms now: ~30 % slower even with a perfect overlap.

## The indexer on the RTX 3090 (2026-12-07)

Deep into a long prompt, the QSA indexer's logits and top-k take most of the growing time of a chunk (see
[Long prompts](#long-prompts-2026-12-06)). The indexer's cache is BF16 (its default; `kv-cache-dtype: fp8` is for
the attention). Measured on the GPU in isolation (`qwen4.patch` item 14):

- **Logits** (`_qsa_mqa_paged_prefill_kernel`, tiles tuned on a GB300): a sweep of the Triton tiles found
  `TILE_R` 32, `BLOCK_N` 32 and 4 warps (instead of 64, 64, 4) 1.3-2.1 times as fast at 2k-262k compressed blocks
  (e.g. 128 rows x 262144 blocks: 0.45 instead of 0.65 ms), with bit-identical logits.
- **Top-k:** vLLM's `persistent_topk` (the only backend below sm_90) selects the 512 blocks of each row at ~200 GB/s,
  about four reads of the FP32 logits, whatever the number of rows; `torch.topk` and FlashInfer's are no faster. The
  new Triton top-k reads them about twice: a histogram of the top 12 bits of each row's keys (several programs per
  row), then a pass that writes the indices of the keys above the k-th key's bin and copies that bin's keys (up to
  4096) as candidates, then the exact threshold among the candidates per row (rows with more candidates, e.g. many
  equal logits, take a slower exact path over the row). The selected set is exact up to the order of ties. 128 rows:
  0.34 instead of 0.57 ms at 225k blocks, 0.21 instead of 0.27 ms at 100k; slower below ~50k blocks, so it is used
  from 65536 blocks (contexts from 262144 tokens).

In the 1M configuration (MTP off for the quality: retrieval at 400k and 700k tokens against the previous image; the
previous image against itself as the noise floor):

| Image | 1M prompt | Prompts at 6.4k / 32k / 100k | Peak VRAM, server | Correct | Mean KLD | Top-token flips |
|---|---|---|---|---|---|---|
| Before | 5447 t/s | 6834 / 7550 / 7588 t/s | 21124 MiB | 71/88, again 70/88 | 0.0167 (itself) | 16 |
| **Item 14** | **5698 t/s (+4.6 %)** | **6842 / 7576 / 7641 t/s** | **21126 MiB** | **71/88** | **0.0178** | **19** |

The 1M prompt now takes 3.1 instead of 3.2 min; the shorter prompts and the generation are unchanged (the Radeon
VII's experts, not the indexer, set the pace there), and so is the quality.

## Generation deep into the context (2026-12-07)

The depth test (3 questions about a code context, up to 512 tokens each) on the production server, 1M configuration:

| Context | Generation | Prompt | Draft acceptance |
|---|---|---|---|
| 100039 tokens | 172.5 t/s (171-176) | 7801 t/s | 58 % |
| 250038 tokens | 171.6 t/s (169-175) | 7301 t/s | 62 % |
| 500039 tokens | 159.8 t/s (154-171) | 6731 t/s | 56 % |
| 1000039 tokens | 154.6 t/s (143-164) | 5927 t/s | 57 % |

Generation slows by only 10 % from 100k to 1M tokens (~12.4 to ~13.8 ms per step of ~2.1 tokens). Nearly all of the
1.4 ms is the indexer, measured in CUDA graphs for one request (3 rows) per layer and step:

| Context | Logits + `persistent_topk` | `persistent_topk` alone | Decode variant of item 14's top-k |
|---|---|---|---|
| 16000 | 19.5 µs | 14.4 µs | 19.7 µs |
| 128000 | 46 µs | 33 µs | 19.8 µs |
| 256000 | 69 µs | 45 µs | 20.9 µs |
| 1000000 | 128 µs | 45 µs | 30.1 µs |

- **Logits:** the decode kernel reads the BF16 indexer cache at ~770 GB/s (64 MB per layer at 1M), near the RTX
  3090's bandwidth; only a smaller cache would help (below).
- **Top-k:** `persistent_topk` is latency-bound with 3-6 rows (one row per thread block). A decode variant of item
  14's top-k (the threshold bin computed once per row in its own kernel, one atomic per block instead of per key,
  the final selection sized to the threshold bin's usual 250-600 candidates; selected sets identical) takes 20-31 µs
  at all depths, as five dependent launches: 10-25 µs less per layer from 128k tokens (1-2 % of a step), but 5 µs
  more below ~32k, where most requests are. In a CUDA graph the choice cannot depend on the depth, so it was not
  adopted.

## The updated MTP head (2026-12-08)

Qwen updated the MTP weights of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on 2026-12-07
(commit `e45bb9529f`, "to improve generation speed; the main model weights remain unchanged"). All configurations
now use views with the new drafter (`--mtp-from Qwen/Qwen4-35B-A3B`, see [Checkpoint](#checkpoint)): the views
`...-mtp1207-int4-lmh8` and `...-mtp1207-int4-lmh8-hc8` instead of `...-mtp-int4-lmh8(-hc8)`.

Measured in the 1M configuration on test servers, alternating the variants, **with light desktop use** (a video call
on the same machine during all runs, so all results are ~5-15 % below those of a free GPU elsewhere in this README; a
realistic estimate of everyday use). Generation in t/s (draft acceptance), the mean of the runs:

| Variant | Runs | Chat | Code context 6.4k / 32k / 100k | Edits |
|---|---|---|---|---|
| Old MTP head, 2 drafted tokens | 2 | 146.5 (54 %) | 148.6 / 141.3 / 149.0 | 189.5 (89 %) |
| New MTP head, 2 drafted tokens | 3 | 156.7 (61 %) | 150.5 / 151.2 / 144.4 | 202.3 (99.8 %) |
| **New MTP head, 3 drafted tokens** | 2 | 151.7 (49 %) | **166.7 / 146.6 / 152.6** | **238.4 (99.4 %)** |

- **The new head with 2 drafted tokens:** chat +7 %, edits +7 %, code context +2 %.
- **3 drafted tokens** were slower than 2 with the old head (chat 157 vs 169, edits 215 vs 221 t/s); with the new
  head, edits +18 % and code context +4 % over 2, chat -3 % (within the noise). The 1M configuration now drafts 3
  tokens (CUDA graphs for 1-8 tokens): 1054177 KV tokens instead of 1058701 (still 1.01 times the context); the
  1M-token prompt passes with a peak of 21130 MiB of the server (21108 with 2) and 23544 MiB in total. Its 5007 t/s
  (5698 t/s on a free GPU above) are from the desktop use; the drafter does not change prefill.
- The other configurations kept 2 drafted tokens with the new head until the next section.

## Draft length with the updated MTP head (2026-12-08)

The number of drafted tokens in each configuration, on test servers with the production images and checkpoints (the
desktop session running, no known heavy use; the 1M configuration's 3 drafted tokens gave the same results as during
the video call above). CUDA graphs for exactly `max-num-seqs` x (1 + drafted tokens). Generation in t/s (draft
acceptance in chat); the 1M configuration is the mean of 2 alternating runs each, the others 1 run each:

| Configuration | Drafted tokens | KV tokens | Chat | Code context 6.4k / 32k / 100k | Edits | Peak VRAM of the server, full-context prompt |
|---|---|---|---|---|---|---|
| 129024 tokens | 2 | 136784 | 206.0 (57 %) | 203.3 / 209.0 / 205.7 | 291.6 | 21216 MiB |
| | **3** | **132791** | **212.0 (47 %)** | **230.1 / 226.2 / 230.6** | **335.3** | **21216 MiB** (7922 t/s) |
| 262144 tokens, experts of 3 layers in RAM | 2 | 275830 | 145.0 (57 %) | 146.4 / 148.3 / 155.5 | 196.2 | 21308 MiB |
| | **3** | **271469** | **147.8 (51 %)** | **144.3 / 143.9 / 146.7** | **226.3** | **21304 MiB** (5362 t/s) |
| 262144 tokens, layers 0-4 on the Radeon VII | 2 | 275830 | 187.1 (59 %) | 175.2 / 192.9 / 188.1 | 248.7 | 21252 MiB |
| | **3** | **271469** | **187.9 (50 %)** | **190.6 / 192.5 / 193.8** | **287.1** | **21290 MiB** (7057 t/s) |
| 1048576 tokens, layers 0-28 on the Radeon VII | **3** | **1054177** | **157.1 (50 %)** | **165.1 / 159.3 / 156.2** | **240.3** | **21110 MiB** |
| | 4 | 1049691 | 151.2 (44 %) | 154.2 / 154.4 / 146.6 | 264.5 | 21132 MiB (5087 t/s) |

- **3 drafted tokens** in the 129024- and 262144-token configurations: edits +15 %, and with the GPU's own experts
  code context +10 % (129024) and +4 % (Radeon VII); with the experts of 3 layers in RAM, whose PCIe reads grow with
  the tokens verified per step, code context -3 % (within the noise of a single run) and chat +2 %. All three now draft
  3 tokens; the KV cache still holds 1.03-1.04 times the context.
- **4 drafted tokens** in the 1M configuration: edits +10 %, but chat -4 % and code context -5 %, as the acceptance of
  the 4th token in prose and code is low (44 % in chat). It keeps 3. The 1M-token prompt passes with 4 too (1.00
  times the context).

## Decode kernels (2026-12-09)

A torch profile of the decode steps of the 129024-token configuration (`profiler-config`, 44 steps of a chat
answer, ~2.7 tokens per step): 13.4 ms of kernels per step, of which

| Part | Per step | Note |
|---|---|---|
| lm_head (int8 Marlin, 248320 x 2048) | 2.4 ms | once for the target and once per drafted token, 0.6 ms each (~850 GB/s) |
| Routed experts (Marlin MoE) | 2.3 ms | ~30 experts per layer for 4 verified tokens, near the memory bandwidth |
| Dense int4 projections (Marlin) | 2.2 ms | GDN in_proj 12.6 MB in 33 µs (~380 GB/s) |
| Mixing projections of the hyper-connections (BF16, cuBLAS) | 2.0 ms | 80 mixes x 5 launches, ~20 µs each, ~45 % of the bandwidth |
| MoE routing (router GEMM, top-k, moe_align_block_size) | 0.9 ms | ~19 µs per layer on the critical path of the MoE |
| Gated DeltaNet recurrence | 0.33 ms | 11 µs per layer, 32 thread blocks |

The target's forward took ~8.0 ms, its lm_head 0.6 ms, and each of the 3 draft steps 0.35 ms plus 0.6 ms for its
lm_head: **15 % of the step went to the drafter's argmax over the whole vocabulary.** `qwen4.patch` now has:

1. **The draft vocabulary** (`draft_vocab.py`, `QWEN4_DRAFT_VOCAB=<file>:N`, set in `docker-compose.yml`): the
   drafter's logits over the most frequent tokens of [`draft_vocab.txt`](draft_vocab.txt) only, their int8 rows (64
   MiB for 32768 tokens) read from the checkpoint at load and computed by a Triton GEMV (83 µs instead of 594 µs for
   32768 tokens), then scattered into full-vocabulary logits of -inf. The drafter picks the argmax (greedy drafting), and the model verifies every drafted token, so
   the output is the same; a token outside the subset is just never drafted. `draft_vocab.txt` is written by
   [`../agx_ai/vllm/draft_vocab.py`](../agx_ai/vllm/draft_vocab.py): the token ids ranked by their frequency in the
   model's own answers to 60 varied prompts (code, explanations, Finnish and other languages, maths, tool calls; 2
   x 60 answers of up to 900 tokens at temperature 0.7) and in a code corpus (this repository and vLLM's, PyTorch's
   and transformers' sources), in equal parts; without the Python standard library, which the code-context and edit
   tests use. The 32768 most frequent tokens covered ~93 % of held-out answers and ~97 % of the standard library's
   tokens (49152: ~96 % and ~99 %, 16384: ~88 %). The configurations draft from the first 49152 (96 MiB, 0.13 ms
   per drafted token): with the committed list, 32768 lacked a few identifiers of the edit test's file (`decess` of
   `npredecessors`, ` predecessors`, `NODE`), whose edits fell to 394 t/s with 95.6 % acceptance, against 401 t/s
   and 99.1 % with 49152, and code context +1-6 %. (A first list from a slightly different corpus had them at
   32768: 98.5 %.)
2. **The mixing projections of the hyper-connections** for 1-16 tokens (`ops/hc_small_m.py`, sm_80/sm_86 with BF16
   mixing weights; `QWEN4_HC_SMALL_M=0` turns it off): two Triton launches instead of cuBLAS's five, ~15.5 instead
   of ~20 µs per mix. The down projection in split-K slices with FP32 partials; the last split of each column block
   (an atomic counter that it resets, so CUDA graphs replay it) adds them up in a fixed order, rounds them as
   F.linear does and writes SiLU(x / 4) as hc_silu does; the second kernel does the up projection, the gate and the
   gated mean of the 4 streams. Within one BF16 ulp of the cuBLAS path for 1-16 tokens.
3. **The MoE routing** for 1-16 tokens (`ops/moe_route.py`, `moe_decode.py`; `QWEN4_MOE_ROUTE=0` turns it off): the
   router GEMV, softmax, top-8, renormalization and moe_align_block_size's sorted ids and block experts in one Triton
   launch (7.5-11 instead of 11.7-13.5 µs in isolation, ~19 µs in the model), the experts with vLLM's
   `_fused_marlin_moe`. The router logits are rounded to BF16 as vLLM's router GEMM returns them (with FP32 logits,
   1-3 of 16 tokens got another expert set). Checked at startup per layer on random hidden states: the same experts
   as vLLM's router for 14-16 of 16 tokens (the others are ties of BF16 logits), and bit-identical experts output.
   Not for the layers on the Radeon VII.
4. **`linear-backend: humming`** for the dense int4 projections and the int8 lm_head instead of Marlin (a setting of
   vLLM; exllama needs FP16 activations, and vLLM's Triton W4A16 kernel has no 8-bit weights on CUDA).

Generation in t/s (draft acceptance) on test servers, 129024 tokens, the same benchmark for all rows (since
2026-12-08 the chat test has 18 prompts instead of 12, so its numbers are not comparable with the earlier
sections); the mean of the runs:

| Variant | Runs | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts at 6.4k / 32k / 100k |
|---|---|---|---|---|---|
| Before (the production image) | 2 | 211.9 (48 %) | 218.2 / 207.3 / 209.1 | 325.7 (99.5 %) | 7576 / 7414 / 7176 |
| HC kernel | 1 | 222.6 (49 %) | 229.1 / 220.8 / 215.3 | 338.1 (99.4 %) | 7578 / 7430 / 7186 |
| HC kernel + draft vocabulary of 16384 | 1 | 254.0 (47 %) | 236.7 / 239.8 / 233.9 | 366.8 (90.2 %) | 7607 / 7392 / 7134 |
| HC kernel + draft vocabulary of 32768 | 2 | 254.4 (48 %) | 250.1 / 239.1 / 251.5 | 386.4 (98.5 %) | 7613 / 7454 / 7231 |
| HC kernel + draft vocabulary of 49152 | 1 | 247.3 (47 %) | 254.3 / 250.1 / 242.2 | 383.8 (99.0 %) | 7589 / 7398 / 7147 |
| + MoE routing | 1 | 258.1 (47 %) | 264.9 / 242.2 / 261.2 | 394.3 (98.4 %) | 7642 / 7519 / 7315 |
| + humming for the dense layers | 1 | 262.0 (47 %) | 272.3 / 247.7 / 265.8 | 402.2 (98.4 %) | 7659 / 7550 / 7286 |
| + the Triton GDN decode kernel (not adopted) | 1 | 268.9 (48 %) | 276.6 / 257.7 / 281.9 | 403.2 (98.4 %) | 7706 / 7605 / 7393 |
| The image built from `qwen4.patch`, `draft_vocab.txt`: 32768 tokens | 1 | 269.4 (50 %) | 271.3 / 257.5 / 261.4 | 393.7 (95.6 %) | 7713 / 7548 / 7294 |
| **The same, 49152 tokens (final)** | 1 | **266.9 (48 %)** | **274.9 / 263.6 / 278.0** | **401.3 (99.1 %)** | 7702 / 7612 / 7410 |

The other configurations through `docker-compose.yml` (the image built from this directory, tagged locally), one run
each, the production image of 2026-12-07 alternating with the new one on the same day:

| Configuration | Image | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts | Peak VRAM of the server, full-context prompt |
|---|---|---|---|---|---|---|
| 1048576 tokens, layers 0-28 on the Radeon VII | before | 186.1 (52 %) | 177.5 / 177.0 / 174.4 | 278.4 (99.4 %) | 6730 / 7582 / 7620 | 21130 MiB (2026-12-08) |
| | new, Marlin | 206.8 (49 %) | 208.5 / 210.7 / 203.4 | 317.9 (98.9 %) | 6751 / 7587 / 7628 | |
| | **new, humming** | **199.7 (47 %)** | **210.9 / 200.7 / 205.6** | **320.0 (99.0 %)** | 6882 / 7614 / 7665; 1M: 5664 | **21204 MiB** |
| 262144 tokens, layers 0-4 on the Radeon VII | before | 199.6 (49 %) | 194.4 / 218.1 / 200.3 | 307.6 (99.3 %) | 7586 / 7557 / 7328 | 21290 MiB (2026-12-08) |
| | **new, humming** | **234.3 (49 %)** | **245.9 / 224.0 / 247.1** | **360.8 (98.9 %)** | 7711 / 7639 / 7395; 260k: 7485 | **21264 MiB** |
| 262144 tokens, experts of 3 layers in RAM, int8 mixing projections | before | 155.1 (50 %) | 156.6 / 147.0 / 162.4 | 233.7 (99.6 %) | 5224 / 5291 / 5225 | 21308 MiB (2026-12-08) |
| | **new, Marlin** | **171.6 (50 %)** | **181.9 / 168.6 / 178.9** | **256.5 (99.0 %)** | 5240 / 5298 / 5229 | ~21420 MiB (code context at 100k) |
| | new, humming | 174.3 (48 %) | 183.6 / 172.4 / 189.6 | 271.0 (98.9 %) | 5157 / 5201 / 5131; 260k: 5539 | 21764 MiB |
| 129024 tokens | **new, humming** | | | 401.2 (99.1 %) | 127.5k: 7955 | **21284 MiB** (22792 MiB with the desktop) |

- **1M:** edits +15 %, code context +17-19 %, chat +11 %; humming changes little here (the Radeon VII's experts set
  the pace), prompts +0.5-2 %. The 1M-token prompt passes at 5664 t/s (as before) with a peak of 21204 MiB.
- **262k with the Radeon VII:** edits and chat +17 %.
- **262k with the experts in RAM:** its int8 mixing projections stay on Marlin, as the HC kernel needs BF16
  weights; the draft vocabulary and the MoE routing give edits +10 %, chat +11 %. Humming would add +6 % in edits but
  takes 460 MiB more VRAM, likely for the int8 mixing projections (the other configurations, with BF16 mixing
  weights, show no such difference), which leaves too little next to the desktop: it stays on Marlin.

- **129024 tokens: +23-33 %** in generation (chat 267 instead of 212 t/s, code context 264-278 instead of 207-218
  t/s, edits 401 instead of 326 t/s), prompts +1-3 %, for +68 MiB of peak VRAM (21284 MiB with a 127524-token
  prompt; the draft rows are 96 MiB).
- The edit test repeats within ±0.5 % (chat and code context ±5-10 %, as their draft acceptance varies), so it
  shows the smaller steps best: HC kernel +4 %, draft vocabulary +14 %, MoE routing +2 %, humming +2 %.
- The Triton port of the GDN decode kernel (`fused_gdn_decode_post_conv_mtp_triton`, 128 instead of 32 thread
  blocks, through an overlay of vLLM's dispatch) was as fast in edits (403 vs 402 t/s); the other tests followed the
  draft acceptance. Not adopted.
- What is left per step: the routed experts (~2.4 ms, at the bandwidth), the dense int4 projections (~2.7 ms with
  humming, ~1.35 ms at the bandwidth), the HC mixes (~1.5 ms, 0.75 ms at the bandwidth; int8 mixing weights would
  halve their reads and free 312 MiB, but change the quality a little, see the 262k variant), the lm_head (0.6 ms).

Quality (retrieval at 8000-75000 tokens, 176 questions, MTP off; the draft vocabulary does not change the output):

| Variant | Correct | Same answers as the reference | Mean KLD | KLD 99 % | Changed top tokens |
|---|---|---|---|---|---|
| Before (cuBLAS mixes, vLLM routing, Marlin), against the BF16-KV reference of 2026-12-05 | 157 | 162 | 0.0175 | 0.396 | 14 |
| HC kernel, against "before" | 157 | 163 | 0.0210 | 0.471 | 13 |
| HC kernel, against the BF16-KV reference | 161 | 161 | 0.0118 | 0.381 | 15 |
| HC kernel, MoE routing and humming, against "before" | 157 | 167 | 0.0159 | 0.324 | 9 |
| HC kernel, MoE routing and humming, against the BF16-KV reference | 157 | 162 | 0.0158 | 0.345 | 14 |

Within the noise floor (0.0182 for another prefill chunk size); the two runs of the HC kernel (the second from the
prefix cache) differ from each other as much as from the reference.

## The requests to the Radeon VII (2026-12-09)

A torch profile of the 1M configuration (layers 0-28 on the Radeon VII, 81 decode steps of a code answer, ~4 tokens
per step) showed 14.6 ms per step, of which the wait for the Radeon VII (`_poll`) took 120 µs per layer, 3.5 ms (24 %).
Before the wait, the RTX 3090 spent ~45 µs per layer on the request:

| Before the wait (per layer, on the critical path) | µs |
|---|---|
| Router GEMM (split-K, CUTLASS) and its reduction | 3.8 + 2.8 |
| Softmax top-k (`topkGating`) | 2.9 |
| x, BF16 to FP32 into the shared memory | 8.8 |
| Two `Memcpy DtoH` nodes of the CUDA graph (the ids and weights into the shared memory) | 1.1 each, with ~10 µs of gap each |
| `_commit` (T, layer, fence, seq) | 3.5 |
| After the wait: `_copy` of y | 6.0 |

`rvii.py` now sends a decode request (up to 8 tokens, no micro-batch) in two launches:

- **`_route_commit`**: the router GEMV of `ops/moe_route.py` (split-K over 64 programs with FP32 partials), each
  program also writing 32 columns of x (FP32) into the request; the last one (an atomic counter, reset for the next
  call) adds the partials in a fixed order, rounds the logits to BF16 as vLLM's router GEMM, writes the softmax
  top-8 (renormalized) as the request's ids and weights, then T and the layer and, after `fence.sc.sys`, the seq.
  The other programs need no fence of their own: the last one acquires their writes through the counter, and its
  system-scope fence is cumulative. A first version with a `fence.sc.sys` in every program took 26 instead of 12 µs.
- **`_wait_copy`**: program 0 polls the response's seq in host memory and publishes it in GPU memory, where the
  other 7 wait for it; then each copies its part of y. A first version that polled host memory from all 8 programs
  made the shared expert's kernels next to it up to 10 times slower (PCIe reads from 8 pollers).

Each layer's first eager call checks it against vLLM's router on random hidden states (the same experts for 7-8 of 8
tokens, the rest near-ties; weights within 1e-2, as for `moe_route`; x exact) and falls back to the old path
otherwise; `QWEN4_RVII_FUSED=0` turns it off. Prefill and the micro-batches keep the old path. In the profile of the
final version: `_route_commit` 12.2 µs instead of ~45 µs before the wait, `_wait_copy` 113 µs (the worker's answer)
instead of 120 + 6 µs.

Generation in t/s (draft acceptance), 1M configuration, the same day; the test server with the file mounted, and the
image built from the patch through `docker-compose.yml` (with the 1047076-token prompt):

| Variant | Chat | Code context 6.4k / 32k / 100k | Edits | Prompts at 6.4k / 32k / 100k | Peak VRAM of the server |
|---|---|---|---|---|---|
| Before (the image of the morning, test server) | 198.0 (48 %) | 220.7 / 206.8 / 210.7 | 311.9 (99.2 %) | 6616 / 7719 / 7331 | 21204 MiB |
| Two launches (test server) | 219.5 (48 %) | 231.5 / 225.5 / 231.8 | 344.7 (98.9 %) | 6456 / 7720 / 7761 | |
| **Two launches (the image, compose)** | **214.5 (47 %)** | **222.7 / 207.7 / 215.2** (48-53 %) | **341.6 (99.2 %)** | 6870 / 7631 / 7688; 1M: 5713 | **21218 MiB** |
| 262144 tokens, layers 0-4, before ([Decode kernels](#decode-kernels-2026-12-09)) | 234.3 (49 %) | 245.9 / 224.0 / 247.1 | 360.8 (98.9 %) | 7711 / 7639 / 7395 | 21264 MiB |
| **262144 tokens, layers 0-4, two launches (the image, compose)** | **237.9 (48 %)** | **251.9 / 239.9 / 232.0** | **365.7 (99.1 %)** | 7758 / 7705 / 7479; 260k: 7537 | **21266 MiB** |

Edits +10 % with 29 layers on the Radeon VII (+1.4 % with 5), chat +8-11 %, code context +1-10 % (its draft
acceptance varied between the runs). Quality (retrieval as above, MTP off, 1M configuration):

| Variant | Correct | Same answers as the reference | Mean KLD | KLD 99 % | Changed top tokens |
|---|---|---|---|---|---|
| Old path, against the BF16-KV reference | 159 | 164 | 0.0151 | 0.301 | 12 |
| Two launches, against the old path | 160 | 168 | 0.0135 | 0.405 | 8 |
| Two launches, against the BF16-KV reference | 162 | 165 | 0.0161 | 0.295 | 11 |

Within the noise floor (0.0182).

The worker's decode kernel was not changed. A trace build (`-DQ4R_TRACE`, `s_memrealtime` at 25 MHz) of a 4-token
request with random routing (29 experts, 112 µs from the request to the response): x arrives over PCIe 4.6-7.2 µs
after the kernel's start and its planes are ready at ~10 µs; gate/up stream their 30 MB until 71 µs, down its
16 MB until 100 µs (~510-540 GB/s over the whole kernel); y and the seq are written at 108 µs; the rest is the
launch. Tried, none faster (`bench.py --tokens 1 2 3 4 6 8 --gap-us 300`, layers 0-28):

| Variant | 1 / 2 / 3 / 4 / 6 / 8 tokens (µs, p50) |
|---|---|
| The worker (24-bit activations, 3 waves per SIMD) | 50 / 70 / 91 / 112 / 160 / 204 |
| 12-bit activations (3 planes, the zero point on the quantized sum as in prefill; error 7e-4 instead of 9e-6 of the output's range) | 48 / 67 / 88 / 107 / 152 / 193 |
| 8-bit activations (error 1.2e-2) | 49 / 68 / 90 / 111 / 157 / 200 |
| 12-bit, 4 waves per SIMD (LDS of the sums shared with the staging, 64 VGPRs, 19 spilled) | 53 / 72 / 96 / 116 / 167 / 211 |
| 24-bit, 4 waves per SIMD (70 spilled) | 66 / 89 / 118 / 143 / 203 / 256 |

12-bit activations would give ~5 µs per request, ~1 % of generation: not adopted. During the decode requests, the
Radeon VII's memory, SoC and fabric clocks are at their maximum (1000, 971 and 1225 MHz) and the shader clock at 1546
of 1801 MHz (`power_dpm_force_performance_level` `auto`).

## The CPU's share (2026-12-09)

What the Threadripper does for Qwen4 in the 1M configuration: the scheduler, the inputs and attention metadata of each
step, the CUDA graph launches, the sampler and the drafter's bookkeeping in the engine process, and the tokenizer in
the API server (the PLE table in pinned RAM is read by a GPU kernel through UVA, the KV offloading by DMA). The torch
profiler made this look large: with its Python stacks, the GPU waited for the CPU 26 % of a decode step, of which
1.4 ms per step in the target model's `cudaGraphLaunch`. Measured instead with Nsight Systems on the test server
(`nsys launch --trace=cuda,nvtx,osrt --cuda-graph-trace=graph` as a wrapper `vllm` in `/usr/local/sbin`, and
`nsys start` / `nsys stop` around one request through `docker exec`):

| Request | Wall time | GPU busy | GPU waiting for the CPU |
|---|---|---|---|
| 250 generated tokens (75 decode steps) | 839 ms | 829 ms | **1.2 %** (`cudaGraphLaunch` median 88 µs; async scheduling hides the rest) |
| A 109493-token prompt, the first after startup | 14.64 s | 13.79 s | 0.3 s once before the first chunk (the kernels' modules loaded on first use), 1.3 % between kernels |
| A fresh 30k-token prompt (torch profiler) | 4.23 s | 3.90 s | ~25 ms before the first chunk; the rest of the gaps inflated by the profiler |
| A returning 110k-token conversation with ~500 new tokens (1137 recomputed) | 0.30 s | 248 of 261 ms | ~5 % |
| The same conversation unchanged (~50 tokens recomputed) | 0.17-0.19 s | 46 of 135 ms | 89 ms: an eager forward of ~2160 kernels, launch-bound; the tokenizer 45 ms before it |

Nothing to optimize on the CPU here: at most ~1-5 % of a request, and the only launch-bound case (a short eager
prefill, ~90 ms) is a returning conversation without new tokens. The CPU kernels of Qwen4 are those of
[`../vllm-t480`](../vllm-t480/README.md) and [`../vllm-frame`](../vllm-frame/README.md), not measured here.

## The nightly of 2026-12-11

The image moved from the special tag `vllm/vllm-openai:qwen4` (2026-12-04, commit f247de72b, not updated since) to vLLM's
nightly `0.35.0rc1.dev807+gb94097132`. **Not to v0.35.0:** the release was branched before the rest of the Qwen4 work, so its
`qwen4_exp` is *older* than that of the special image (no fused shared expert output `GatedSharedMoEOutput`, no compressed
top-k blocks, no `topk_positions_buffer`). The nightly has all of it. The next release after v0.35.0 should do.

The patch was ported with a three-way merge of each file. What a clean merge did not show:

- The nightly keeps the accepted-token counts of the Gated DeltaNet state in one buffer for the whole batch. The metadata of
  both micro-batches is built before the first one runs, so the second one would have overwritten the counts of the first:
  with a request that generates next to a prompt in micro-batches, its state would have been rolled back by the wrong number
  of tokens. Micro-batches get their own tensor (`mamba_hybrid.py`).
- The scheduler now sends the rows and offsets of the state checkpoints for the whole batch, so steps with checkpoints run
  without micro-batches (`model_runner.py`).
- A new kernel choice for sm_8x reads the BF16 weight of the mixing projections, which the int8 checkpoint of
  `config-qwen4-35b-a3b-262k.yaml` does not have: it did not start.
- Upstream has Triton and CuTe DSL kernels for the hyper-connections on sm_8x now (`hc_down_silu_triton`,
  `hc_up_gate_mix_small_m`). For 1-16 tokens, `ops/hc_small_m.py` of the patch still comes first; they take 17-64 tokens.
  Whether they are as fast for 1-16 tokens (the patch could then drop its own) is not measured.

Quick comparison (one start per image, back to back; one request each, so ±5-10 % with the drafts accepted):

| Configuration | Image | Chat | Code context of 32k | Edits | Prompt of 32k | Peak VRAM of the server |
|---|---|---|---|---|---|---|
| 1M (default) | `qwen4` | 223.7 | 222.7 | 344.6 | 7561 | 21204 MiB |
| | nightly | 231.2 | 212.8 | 349.0 | 7349 | 21206 MiB |
| 129k | `qwen4` | 272.3 | 316.2 | 418.4 | 7753 | 21294 MiB |
| | nightly | 277.3 | 277.9 | 417.9 | 7941 | 21274 MiB |
| 262k, Radeon VII | `qwen4` | 241.9 | 278.4 | 378.0 | 7743 | 21290 MiB |
| | nightly | 250.4 | 266.1 | 379.0 | 7859 | 21268 MiB |
| 262k, RAM | `qwen4` | 185.6 | 203.2 | 264.0 | 5395 | 21424 MiB |
| | nightly | 170.2 | 172.5 | 263.6 | 5368 | 21424 MiB |

The slower code context was the text: the benchmark's fixed seed gives one sample per image, whose drafts were accepted less
often. With 60 sampled answers per image (10 seeds, up to 256 tokens, mean ± standard error), both are the same:

| Configuration, test | Image | Generation | Tokens per step | Time per step |
|---|---|---|---|---|
| 129k, chat | `qwen4` | 276.2 ± 6.2 t/s | 2.53 ± 0.06 | 9.12 ms |
| | nightly | 276.7 ± 6.3 t/s | 2.53 ± 0.06 | 9.10 ms |
| 129k, code context of ~30k | `qwen4` | 277.3 ± 2.6 t/s | 2.70 ± 0.03 | 9.70 ms |
| | nightly | 273.7 ± 2.8 t/s | 2.68 ± 0.03 | 9.74 ms |
| 1M, chat | `qwen4` | 228.7 ± 5.3 t/s | 2.54 ± 0.06 | 11.07 ms |
| | nightly | 224.9 ± 5.1 t/s | 2.50 ± 0.06 | 11.04 ms |
| 1M, code context of ~30k | `qwen4` | 227.8 ± 2.2 t/s | 2.66 ± 0.03 | 11.62 ms |
| | nightly | 230.4 ± 1.9 t/s | 2.68 ± 0.02 | 11.58 ms |

The KV caches hold the same tokens as before. Retrieval at 8k tokens: 37/44, 38/44, 37/44 and 38/44 correct answers (before:
37, 38, 38 and 39), mean KLD 0.019-0.033 against the old image (the noise floor of this model was 0.018, [Quality](#quality)).
Prompts of every length from 1 to 200 tokens, tool calls and images work. An image of 1280x960 takes 1.5 instead of 1.7 s.

With the 1M configuration: a 1047076-token prompt at 5730 t/s (5713 before), peak 21238 MiB of the server and 23021 MiB with
the desktop. One request counting to 500 while eight new prompts of 5k-30k tokens were processed in micro-batches: 8/8 counts
without an error, and 64/64 facts of the prompts answered correctly, half of them from the prefix cache.

## Not tried

- The MTP layer's experts on the Radeon VII (see above).
- The PLE table on disk (`engram-config: {"disk_offload": true}`) instead of pinned RAM, to free ~41 GB of RAM (~49
  GB are free with everything running, so it is not needed).
- Tuning Triton's MoE kernel (see above).
- An FP8 indexer cache (`attention-config: {"indexer_kv_dtype": "fp8"}`): half the decode logits' reads (~0.4 ms
  per step at 1M tokens, ~3 %) and ~340 MB of VRAM (almost one layer less on the Radeon VII, ~0.7 % of
  generation). Triton has no `fp8e4nv` on sm_86 at all, so the four kernels that read or write the cache would have
  to decode and encode e4m3 by hand, and the selection changes (quality check needed).
- FP16 accumulation in the indexer's logits (twice the tensor-core rate of FP32 accumulation on GeForce Ampere), as
  it changes the selection.
- Decode kernels not done ([Decode kernels](#decode-kernels-2026-12-09)): int8 mixing weights in the HC kernel (half
  of its ~1.5 ms per step and 312 MiB of VRAM, with the quality of the 262k variant's int8 mixing projections); an
  int4 GEMV for the dense projections closer to the bandwidth than humming (~1.35 ms of its ~2.7 ms per step); the
  HC norm in the down projection's kernel (~0.18 ms).
- For the Radeon VII ([The requests to the Radeon VII](#the-requests-to-the-radeon-vii-2026-12-09)): the shader
  clock forced to its maximum (`echo high > /sys/class/drm/card1/device/power_dpm_force_performance_level`, as root;
  1546 instead of 1801 MHz under `auto`); x written by the RTX 3090 straight into the Radeon VII's VRAM (P2P through
  its BAR, ~6 µs per layer less); a persistent decode kernel (the launch, ~5 µs per layer); y in BF16 (half the
  bytes over PCIe; a protocol change).
