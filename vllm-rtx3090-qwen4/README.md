# Qwen4-35B-A3B with vLLM on the RTX 3090 of agx-z2e

| Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), processreap/Qwen4-35B-A3B-W4A16 (GPTQ int4) with the MTP drafter's experts in int4 and an int8 lm_head ([Checkpoint](#checkpoint)), FP8 KV cache, MTP 2 | 106496 | 21178 MiB peak with a 104900-token prompt (23496 MiB with the desktop) | ~67 GiB (the container: mostly pinned, the PLE n-gram table of 41 GB and the token embedding) | chat 205 t/s, 199-218 t/s at 6.4-100k, edits 260 t/s | 6500-6800 t/s at 6.4-105k | Twice as fast as [llama.cpp](../llama-cpp-rtx3090/README.md#qwen4-35b-a3b) (chat 103 t/s, prompts 1750-2440 t/s), which gives 262144 tokens of context instead |

Files:
- [`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml): the `vllm serve --config`, every setting commented with its measured reason,
- [`docker-compose.yml`](docker-compose.yml): port 9931 and the model name `Qwen/Qwen4-35B-A3B`, the same as
  [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090) (stop that one and the other servers of the RTX 3090 first),
- [`Dockerfile`](Dockerfile) and [`qwen4.patch`](qwen4.patch): `vllm/vllm-openai:qwen4` (vLLM commit f247de72b,
  CUDA 13.2, pinned by digest) with the fixes below, built by
  [`../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml)
  as `ghcr.io/agenttix/agx-ai/vllm-qwen4`.
  The generic image of [`../vllm`](../vllm) is based on vLLM v0.33.0, which has no Qwen4 support.

```sh
docker compose -f ../llama-cpp-rtx3090/docker-compose.yml stop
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

See [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware) for the details.

## The model in vLLM

Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, `qwen4_exp` in vLLM) has 40 layers (30 Gated DeltaNet, 10 QSA
sparse attention with an indexer), 256 experts with 8 active, 4 hyper-connections, an MTP head, and a PLE n-gram
embedding table of 41 GB in BF16, which the model keeps in pinned RAM by default (`cpu_offload` of its engram
config). Its QSA KV cache is BF16 or FP8 (on sm_86, FP8 is stored as bytes and converted in the kernel).

### qwen4.patch

Three problems of the `qwen4` image on a 24 GB GPU, fixed in
`vllm/models/qwen4_exp/nvidia/{model,mtp}.py`:

1. The MTP drafter allocated its own BF16 token embedding and lm_head (2 x 0.95 GiB) instead of sharing the
   target's: vLLM shares them only if the drafter has none of its own, and `in_single_pp_stage()` made it create
   them. Out of memory at load. The patch creates them on the `meta` device, declares `has_own_embed_tokens` and
   `has_own_lm_head` false, and skips them in `load_weights`.
2. `--offload-backend uva --cpu-offload-params embed_tokens` did nothing: the UVA offloader wraps only the modules
   of `make_layers`. The patch wraps the token embedding too (`get_offloader().wrap_modules`), -0.95 GiB of VRAM.
3. The lm_head ignored the checkpoint's quantization config, so an int8 lm_head did not load. The patch passes
   `quant_config` to it.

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

```sh
uvx --from huggingface_hub hf download processreap/Qwen4-35B-A3B-W4A16
docker run --rm --user 1000:1000 -v ~/.cache:/home/mika/.cache -e HF_HUB_CACHE=/home/mika/.cache/huggingface/hub \
  -v $PWD/..:/work -w /work --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-qwen4:latest \
  -m agx_ai.vllm.quantize_qwen4_mtp_experts --lm-head-int8 processreap/Qwen4-35B-A3B-W4A16 \
  /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp-int4-lmh8
```

With the token embedding in pinned RAM, the model takes 18.0 GiB on the GPU.

## Optimization (2026-12-05)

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
- Prefix caching works in blocks of 2176 tokens (vLLM aligns the attention blocks to the Gated DeltaNet state):
  shorter prompts are never reused; a returning 20k-token conversation starts after 0.11 instead of 2.98 s
  (`agx_ai.benchmark.vllm.prefix_return`).
- The KV cache of 1.95 GB holds 112581 tokens (FP8, ~17.3 KB per token); vLLM needs ~1.05 times the context.

## Not tried

- Some layers' experts in pinned RAM (UVA) for 262144 tokens of context: experts over PCIe would make decode much
  slower, and llama.cpp already gives 262144 tokens with its MoE cache.
- The PLE table on disk (`engram-config: {"disk_offload": true}`) instead of pinned RAM, to free ~41 GB of RAM.
- More than one request at a time.
- Image and video input (the vision tower would take VRAM from the context).
