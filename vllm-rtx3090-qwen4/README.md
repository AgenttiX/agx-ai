# Qwen4-35B-A3B with vLLM on the RTX 3090 of agx-z2e

| Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), processreap/Qwen4-35B-A3B-W4A16 (GPTQ int4) with Qwen's updated MTP drafter of 2026-12-07 (its experts in int4) and an int8 lm_head ([Checkpoint](#checkpoint)), FP8 KV cache, FP16 Gated DeltaNet state, MTP 3 | 129024 | 21284 MiB peak with a 127524-token prompt (22792 MiB with the desktop) | ~45 GB (the container: mostly pinned, the PLE n-gram table of 41.9 GB and the token embedding) | chat 267 t/s, 264-278 t/s at 6.4-100k, edits 401 t/s | 7410-7960 t/s at 6.4-128k | Since 2026-12-09 with decode kernels of `qwen4.patch`, drafting from the 49152 most frequent tokens and humming for the dense layers: +23-33 % ([Decode kernels](changelog.md#decode-kernels-2026-12-09)). 2.6 times as fast as [llama.cpp](../llama-cpp-rtx3090/README.md#qwen4-35b-a3b) (chat 103 t/s, prompts 1750-2440 t/s), which gives 262144 tokens of context instead |
| The same with the routed experts of layers 0-4 on the Radeon VII and prefill chunks of 2304 tokens as two micro-batches ([`config-qwen4-35b-a3b-262k-rvii.yaml`](config-qwen4-35b-a3b-262k-rvii.yaml), [`rvii_experts/`](rvii_experts/README.md)) | 262144 | 21266 MiB peak with a 260644-token prompt (22813 MiB with the desktop); Radeon VII: 0.39 GiB per layer of the worker, 6.2 GiB with the vision tower | ~45 GB | chat 238 t/s, 232-252 t/s at 6.4-100k, edits 366 t/s; two agents 170 t/s each (with 2 drafted tokens, before the decode kernels) | 7480-7960 t/s at 6.4-100k, 7537 t/s over a 260644-token prompt; an image in 1.4 s, a 10-s video in 6.2 s | Not together with Flash-Next's `rvii-experts`; 2.3 times as fast as llama.cpp with the same context |
| **Default:** the same with the routed experts of layers 0-28 on the Radeon VII, MTP 3, prefill chunks of 2304 tokens as two micro-batches that keep both GPUs busy, CPU KV offloading of 16 GiB, 2 requests at once, images and videos with the vision tower on the Radeon VII ([`config-qwen4-35b-a3b-1m-rvii.yaml`](config-qwen4-35b-a3b-1m-rvii.yaml)) | 1048576 | 21218 MiB peak with a 1047076-token prompt (22796 MiB with the desktop); Radeon VII: 11.2 GiB of experts, 15.3 GiB at most with the vision tower | ~45 GB + 17.2 GB of CPU KV cache | chat 215-220 t/s, 208-232 t/s at 6.4-100k, edits 342-345 t/s; before the decode kernels 172 / 160 / 155 t/s at 250k / 500k / 1M, two agents 144 t/s each (241 t/s in total) | 6460-7760 t/s at 6.4-100k, 5713 t/s over the 1M-token prompt (3.1 min); an image in 1.5 s, a 10-s video in 6.2 s | Since 2026-12-09 evening with the decode requests to the Radeon VII in two launches: edits +10 %, chat +11 %, code context +5-10 % ([The requests to the Radeon VII](changelog.md#the-requests-to-the-radeon-vii-2026-12-09)); since 2026-12-09 with the decode kernels of `qwen4.patch` and drafting from the 49152 most frequent tokens: chat +11 %, code context +17-19 %, edits +15 % ([Decode kernels](changelog.md#decode-kernels-2026-12-09)); since 2026-12-08 with Qwen's updated MTP head and 3 drafted tokens. The model's maximum context, 4 times llama.cpp's, at ~2 times its generation speed and over 3 times its prompt speed; a returning 100k-token conversation in 0.33 s |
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
  [The nightly of 2026-12-11](changelog.md#the-nightly-of-2026-12-11)) with the fixes below and [`draft_vocab.txt`](draft_vocab.txt) (the token ids that the
  MTP drafter drafts from, [Decode kernels](changelog.md#decode-kernels-2026-12-09); the build context is the root of the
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
   [Both GPUs at once](changelog.md#both-gpus-at-once-2026-12-05-late-night).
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
    garbage. See [A stale prefix-cache state](changelog.md#a-stale-prefix-cache-state-with-micro-batches-2026-12-06).
14. The QSA indexer in prefill (`ops/qsa_indexer.py`, the new `ops/qsa_prefill_topk.py`): Triton tiles tuned for the
    RTX 3090 for its logits, and a top-k that reads the logits about twice instead of four times for rows of at least
    65536 compressed blocks (contexts from 262144 tokens). See
    [The indexer on the RTX 3090](changelog.md#the-indexer-on-the-rtx-3090-2026-12-07).
15. Drafting from the most frequent tokens (`draft_vocab.py`, `QWEN4_DRAFT_VOCAB`), the mixing projections of the
    hyper-connections for 1-16 tokens in two Triton launches (`ops/hc_small_m.py`, `hyperconnection.py`), and the
    MoE routing of 1-16 tokens in one (`ops/moe_route.py`, `moe_decode.py`, `model.py`). See
    [Decode kernels](changelog.md#decode-kernels-2026-12-09).
16. The decode requests to the Radeon VII in two launches instead of ~10 (`rvii.py`: `_route_commit`, `_wait_copy`;
    `QWEN4_RVII_FUSED=0` turns it off). See
    [The requests to the Radeon VII](changelog.md#the-requests-to-the-radeon-vii-2026-12-09).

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
  bit-identical. See [The updated MTP head](changelog.md#the-updated-mtp-head-2026-12-08).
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
- Decode kernels not done ([Decode kernels](changelog.md#decode-kernels-2026-12-09)): int8 mixing weights in the HC kernel (half
  of its ~1.5 ms per step and 312 MiB of VRAM, with the quality of the 262k variant's int8 mixing projections); an
  int4 GEMV for the dense projections closer to the bandwidth than humming (~1.35 ms of its ~2.7 ms per step); the
  HC norm in the down projection's kernel (~0.18 ms).
- For the Radeon VII ([The requests to the Radeon VII](changelog.md#the-requests-to-the-radeon-vii-2026-12-09)): the shader
  clock forced to its maximum (`echo high > /sys/class/drm/card1/device/power_dpm_force_performance_level`, as root;
  1546 instead of 1801 MHz under `auto`); x written by the RTX 3090 straight into the Radeon VII's VRAM (P2P through
  its BAR, ~6 µs per layer less); a persistent decode kernel (the launch, ~5 µs per layer); y in BF16 (half the
  bytes over PCIe; a protocol change).
