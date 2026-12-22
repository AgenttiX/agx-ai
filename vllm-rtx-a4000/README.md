# vLLM on 2x RTX A4000

vLLM for [PaperQA2](https://github.com/Future-House/paper-qa) RAG on a workstation with 2x RTX A4000 (16 GB each),
as an alternative to [`../llama-cpp-rtx-a4000`](../llama-cpp-rtx-a4000). The LLM is served on port 9931 and the
embedding model on port 9933, with the API key of the llama.cpp server. Until 2026-12-19 they were on 9932 and 9934;
llama.cpp uses 9931 and 9933 too, so only one of the two runs at a time.
[`../../phd-research/phd_code/literature/paperqa/`](../../phd-research/phd_code/literature/paperqa/) uses them with `PAPERQA_SETUP=vllm-rtx-a4000`, reading the models and the ports with `agx_ai.setups.models`.

**Summary.** For PaperQA2, the time per question is dominated by the generated tokens (the evidence summaries), not
by prompt processing. With the same model, vLLM answers 2-2.5 times as fast as llama.cpp and builds the index 2-7
times as fast, as it batches the concurrent requests, processes prompts faster and, for Qwen3.8-27B, runs
[HyperQwen](#hyperqwen-and-the-int8-kv-cache-2026-10-26) (see [Comparison with llama.cpp](#comparison-with-llama-cpp)).
The largest effect is the model and its thinking, though: Gemma 4 26B-A4B without thinking answers a question in
~10 s, Qwen3.8-27B in ~27 s without thinking and ~45 s with reasoning effort "low", with the most complete answers.
[Recommendation](#recommendation): configuration 3 (Qwen3.8-27B with HyperQwen, with image and video input, and
Qwen3-Embedding-4B with its layers in RAM, on both GPUs), the default.

Qwen4-35B-A3B (HyperQwen on both GPUs with or without the embedding server, or one GPU) is in
[`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md), on the same ports: stop this one first.

## Configurations

The configuration is selected in [`.env`](.env) (`COMPOSE_PROFILES` and the config files), so that a plain
`docker compose up -d` (or `uv run agx-ai start vllm-rtx-a4000`, which `paperqa --start` also runs when the server is
down) starts it. Context = `max-model-len`.
The profile `llm` starts stock vLLM with `LLM_CONFIG`, the profile `hyperqwen` HyperQwen for Qwen3.8-27B (configured in
[`docker-compose.yml`](docker-compose.yml)).

| # | GPUs | LLM (port 9931) | Embedding model (port 9933) | Context | LLM chat | PaperQA2 per question |
|---|---|---|---|---|---|---|
| 1 | 0+1 | Qwen3.8-27B, TP 2, MTP | - (with 8: CPU) | 229376 | 55 t/s | 56-61 s (1 + 8) |
| 2 | 0+1 | Gemma 4 26B-A4B QAT, TP 2, MTP | - (with 8: CPU) | 262144 | 198 t/s | 8-11 s without thinking (2 + 8) |
| 3 | 0+1 | Qwen3.8-27B, HyperQwen, TP 2, DFlash2, images and videos (vision tower on the CPU) | Qwen3-Embedding-4B, TP 2, layers in RAM | 262136 | 104 t/s | 42-50 s, 26-29 s without thinking |
| 3a | 0+1 | Qwen3.8-27B, TP 2, MTP | Qwen3-Embedding-0.6B, TP 2 | 196608 | 53 t/s | 61-70 s, 31-34 s without thinking |
| 4 | 0+1 | Gemma 4 26B-A4B QAT, TP 2, MTP | Qwen3-Embedding-4B, TP 2, layers in RAM (FP8 until 2026-12-14) | 114688 | 195 t/s | 10-11 s without thinking |
| 5 | 1 | Qwen3.8-27B (int4 embedding) | - (with 7: GPU 0) | 40960 | 27 t/s | 130-150 s, 53-55 s without thinking (5 + 7) |
| 6 | 1 | Gemma 4 26B-A4B QAT (int4 embedding) | - (with 7: GPU 0) | 30720 | 125 t/s | 13-15 s without thinking (6 + 7) |
| 7 | 0 | - | Qwen3-Embedding-4B | 8192 | - | 7000 t/s of embeddings |
| 8 | CPU | - | Qwen3-Embedding-0.6B (16 threads) | 8192 | - | 1100 t/s of embeddings |

The speeds and PaperQA2 times are from before 2026-12-14 (vLLM 0.31.0, HyperQwen `ce9615c`, no peer-to-peer copies
between the GPUs); since then, vLLM 0.35.0, HyperQwen `5db33c8` and peer-to-peer copies were as fast or faster per verify step in
the quick tests, e.g. configuration 3 +8 % in chat and +15 % in prompt processing (see
[the comparison](#vllm-v035-hyperqwen-5db33c8-and-peer-to-peer-2026-12-14)). PaperQA2 times: the three test questions below, with the default `PAPERQA_THINKING=low` unless noted. Gemma with
thinking took 68-116 s per question and failed one of the three (see [PaperQA2](#paperqa2)). Configuration 3a is the
stock-vLLM alternative to 3 (block 3a in `.env`, text only), and HyperQwen also runs without the embedding server
(`COMPOSE_PROFILES=hyperqwen`), faster than 1. With `EMBEDDING_CONFIG=config-embedding-tp2-qwen.yaml`, configuration 3
uses Qwen3-Embedding-0.6B on the GPUs instead (40-46 s per question; index of the 75 papers in 126 instead of 348 s).

The YAML files for `vllm serve --config` are `config-*.yaml`; each one explains its settings. The compose file sets
the environment shared by all of them (`PYTORCH_CUDA_ALLOC_CONF`, the caches) and memory limits,
and the settings of HyperQwen.

## Hardware

| | |
|---|---|
| OS | Ubuntu 24.04.5 LTS (kernel 7.0.0-44-generic with `iommu=pt` since 2026-12-14), NVIDIA driver 620.70.10 |
| CPU | AMD Ryzen Threadripper PRO 3975WX (32 cores, 64 threads, Zen 2: AVX2, no AVX-512 or BF16) |
| Computer | Lenovo ThinkStation P620 (30E0003EMT) |
| RAM | 192 GB DDR4-3200 registered ECC in 8 channels, one DIMM per channel: 4 x 32 GB Micron 36ASF4G72PZ-3G2R1 and 4 x 16 GB Micron 18ASF2G72PDZ-3G2E1, all dual-rank, running at 3200 MT/s (`dmidecode`) |
| NPU | none |
| GPU | 2 x NVIDIA RTX A4000, PCIe 4.0 x16 each, no NVLink; GPU 0 also runs the desktop session (Xorg, ~110 MiB) |
| GPU architecture | Ampere (GA104, compute capability 8.6) |
| VRAM | 16 GB GDDR6 with ECC per GPU (16376 MiB, of which CUDA sees 15.6 GiB) |

The machine is shared: other users' simulations run on ~10 cores, so the configurations use at most 16 threads and
the containers have memory limits (40 GiB for the LLM, 24 GiB and 16 GiB for the embedding models).

## Setup

```sh
# Image: vLLM v0.35.0 with ../vllm/v0.35.patch and v0.35-offload.patch (also built by
# ../.github/workflows/deploy-docker-vllm-v0.35.yml)
docker pull ghcr.io/agenttix/agx-ai/vllm:v0.35
# or locally, from the root of the repository (with BuildKit, for COPY --chmod):
# docker build -f vllm/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm:v0.35 --build-arg VERSION=v0.35.0-x86_64 \
#     --build-arg PYTHON=3.14 --build-arg CUDA=13-2 --build-arg PATCH="v0.35.patch v0.35-offload.patch" .
# Checkpoints into the Hugging Face cache
uvx --from 'huggingface_hub[hf_xet]' hf download cyankiwi/Qwen3.8-27B-AWQ-INT4
uvx --from 'huggingface_hub[hf_xet]' hf download JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB --revision mtp-int8
uvx --from 'huggingface_hub[hf_xet]' hf download google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant
uvx --from 'huggingface_hub[hf_xet]' hf download Qwen/Qwen3-Embedding-4B
uvx --from 'huggingface_hub[hf_xet]' hf download Qwen/Qwen3-Embedding-0.6B
# Gemma: the bit-exact QAT checkpoints (~10 min each on the CPU, ~30 GB of RAM), see ../vllm-radeon-vii/README.md
docker run --rm --memory 40g -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint repack_gemma4_qat.py ghcr.io/agenttix/agx-ai/vllm:v0.35 --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct
docker run --rm --memory 40g -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint repack_gemma4_qat.py ghcr.io/agenttix/agx-ai/vllm:v0.35 \
    --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-embed16-head8 --embed-bits 16 --lm-head-bits 8
# HyperQwen: the image with the vision tower on the CPU (also built by
# ../.github/workflows/deploy-docker-vllm-rtx3090-hyperqwen.yml), and its checkpoints into
# ~/.cache/vllm-models/hyperqwen (~22 GB of downloads, ~6 min)
docker pull ghcr.io/agenttix/agx-ai/vllm-hyperqwen:5db33c8
# or locally, from the root of the repository:
# docker build -f vllm-rtx3090-hyperqwen/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-hyperqwen:5db33c8 \
#     --build-arg HYPERQWEN=ghcr.io/syv-ai/hyperqwen@sha256:dce64983a0ad12edf2e4d2e5802328b0c15fffb62e6d5f439e477e44c32e7eb8 .
docker compose run --rm hyperqwen-prepare
# Select the configuration in .env, stop the llama.cpp server if it uses the same GPUs, and start
docker compose -f ../llama-cpp-rtx-a4000/docker-compose.yml down
docker compose up -d
```

The first start compiles kernels for 2-4 min; later starts take 1-2.5 min (the caches are in the `vllm-cache`
volume), with HyperQwen 2.5-7 min (its caches are in the `hyperqwen-cache` volume). To switch configurations, stop all
profiles first: `docker compose --profile llm --profile hyperqwen --profile embedding --profile embedding-cpu down`.
For a one-off configuration, the variables of `.env` can also be given on the command line, e.g.
`COMPOSE_PROFILES=llm LLM_CONFIG=config-gemma-4-26b-a4b-qat-1gpu.yaml LLM_GPUS=1 docker compose up -d`.

## Images

- The GPU configurations use `ghcr.io/agenttix/agx-ai/vllm:v0.35` (since 2026-12-14): `vllm/vllm-openai:v0.35.0`
  (CUDA 13.2) with the fixes of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) and
  [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) and the pth-flash-attn kernel, see
  [`../vllm/README.md`](../vllm/README.md).
- HyperQwen uses the image of [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md)
  (`ghcr.io/agenttix/agx-ai/vllm-hyperqwen:5db33c8`, since 2026-12-14): HyperQwen's image of its commit `5db33c8`
  (2026-12-14, vLLM 0.34.0) with the vision tower on the CPU. Before: the tag `latest`, its commit `ce9615c`
  (2026-10-22, vLLM 0.31.0).
- The CPU embedding server uses `vllm/vllm-openai-cpu:v0.35.0` unchanged (v0.31.0 until 2026-12-14; the same
  embeddings, identical to sentence-transformers').

## Peer-to-peer copies between the GPUs (2026-12-14)

**Before `iommu=pt`**, `nvidia-smi topo -p2p r` reported peer-to-peer reads as OK and PyTorch's
`can_device_access_peer(0, 1)` returned `True`, but a GPU-to-GPU copy of 64 MiB arrived with wrong data. Tensor
parallelism therefore hung: NCCL in its initialization (both workers at 100 % CPU for 10+ min), so `NCCL_P2P_DISABLE=1`
made it communicate through host memory, and vLLM's custom all-reduce, which also uses peer-to-peer writes, after the
warmup (both GPUs at 100 % utilization at idle power), so the TP configurations have `disable-custom-all-reduce: true`.
This is typical of the AMD IOMMU translating the peer-to-peer DMA.

**Since 2026-12-14, the kernel has `iommu=pt`** (the IOMMU passes the DMA of the devices through untranslated), and
peer-to-peer copies work:

- Copies of 1, 64 and 512 MiB of random bytes in both directions arrive intact, at 26.1-26.3 GB/s (PCIe 4.0 x16).
- NCCL connects the GPUs `via P2P/CUMEM`, and an all-reduce of random data gives bit-identical sums. Its time per
  all-reduce (BF16, 2 GPUs, 50 in a CUDA graph, `torchrun` in the vLLM image):

  | Size | Through host memory (`NCCL_P2P_DISABLE=1`) | Peer-to-peer |
  |---|---|---|
  | 10 KiB (one token of Qwen3.8-27B) | 20.5 µs | 18.2 µs |
  | 80 KiB | 37.6 µs | 23.7 µs |
  | 640 KiB | 120 µs | 72 µs |
  | 20 MiB (a 2048-token prefill chunk) | 2858 µs | 1126 µs |
  | 128 MiB | 16256 µs | 6936 µs |

- `NCCL_P2P_DISABLE` is commented out in [`docker-compose.yml`](docker-compose.yml). NCCL's log shows `via
  P2P/CUMEM` for HyperQwen and Gemma 4 (for the stock Qwen and the embedding servers, it logs no transport, but they
  got faster in the same way). The answers are bit-identical to those through host memory (HyperQwen and the stock
  Qwen: mean KLD 0.0 in the retrieval test), prompt processing
  is 10-25 % faster with tensor parallelism and generation 1-11 % (see
  [below](#vllm-v035-hyperqwen-5db33c8-and-peer-to-peer-2026-12-14)). All servers use PyNCCL for the all-reduce
  (FlashInfer's is not supported for 2 GPUs, the symmetric-memory one not on sm_86).
- **The custom all-reduce works too** (no hang, the same answers): HyperQwen +4 % in chat, code context and edits,
  Gemma 4 +5-11 %. It stays off for now ([`TODO.md`](TODO.md)): it costs 250-900 MiB per GPU, and on stock vLLM it
  cannot share buffers of `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` over CUDA IPC
  (`custom_all_reduce.cuh:166 'invalid argument'`), which the compose file sets for all services.

## Checkpoints

| Model | Checkpoint | On the GPU |
|---|---|---|
| Qwen3.8-27B, HyperQwen (3) | HyperQwen's re-quantization of [`dbirks/Qwen3.8-27B-W4A16-AutoRound`](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound) (the "fast" variant: lm_head and MTP module in int4 GPTQ, embedding in int8 in pinned RAM), and the [DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) in W4A16 | 7.3 GiB per GPU with the drafter |
| Qwen3.8-27B, 2 GPUs | [`cyankiwi/Qwen3.8-27B-AWQ-INT4`](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4): AWQ int4, group size 32, asymmetric; Gated DeltaNet layers, embedding, lm_head and MTP head in BF16 | 9.3 GiB per GPU |
| Qwen3.8-27B, 1 GPU | [`JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB`](https://huggingface.co/JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB) (`mtp-int8` revision): GPTQ int4, group size 128, embedding and lm_head int4 | 13.1 GiB |
| Gemma 4 26B-A4B QAT, 2 GPUs | Built from Google's Q4_0 GGUF (bit-exact int4, group size 32) with `--embed-bits 16 --lm-head-bits 8` | 8.8 GiB per GPU with the MTP drafter |
| Gemma 4 26B-A4B QAT, 1 GPU | The same with the embedding and the lm_head in int4 | 14.0 GiB |
| Qwen3-Embedding-4B (3) | [`Qwen/Qwen3-Embedding-4B`](https://huggingface.co/Qwen/Qwen3-Embedding-4B) in BF16, its 36 layers in pinned RAM (3.6 GB per GPU) | 1.7 GiB per GPU with the runtime |
| Gemma 4 MTP drafter | [`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant) (BF16), shares the KV cache of the main model | (included above) |

All run with the Marlin kernels (`MarlinLinearKernel`, and the `MARLIN` WNA16 MoE backend for Gemma's experts,
which handles their intermediate size of 704). Gemma runs in FP16 like the scales of the Q4_0 GGUF, which BF16 would
round; the repacking script [`../agx_ai/vllm/repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py) is shared with
[`../vllm-radeon-vii`](../vllm-radeon-vii/README.md#checkpoints-2026-10-09).
NeoChen1024/gemma-4-26B-A4B-it-qat-W4A16 is the same conversion but with the embedding and the vision tower in BF16
and Marlin padding (19.2 GB), too large here. EmbeddingGemma 2 is not supported by vLLM 0.31.

## Memory

- **2 GPUs, LLM alone** (1, 2): the KV cache is set explicitly since vLLM 0.35 (`kv-cache-memory-bytes`): Qwen
  4.6 GB per GPU (int8, 245928 tokens, for 229376 of context), Gemma 3.9 GB (317928 tokens). With
  `gpu-memory-utilization: 0.95` alone (until vLLM 0.31: Qwen 4.46 GiB, 256682 tokens; Gemma 5.0 GiB, 374k tokens),
  vLLM 0.34 and 0.35 left ~1.5 GiB per GPU unused and too little KV cache for these contexts (see
  [below](#vllm-v035-hyperqwen-5db33c8-and-peer-to-peer-2026-12-14)).
- **2 GPUs, LLM and embedding model** (3, 3a, 4): both are split with tensor parallelism, as the LLM gets the same KV
  cache on both GPUs. Both KV caches are set explicitly (`kv-cache-memory-bytes`, HyperQwen's `KV_MEM`). vLLM still
  checks at startup that `gpu-memory-utilization` of the GPU memory is free, and the two servers start at the same
  time, or the embedding server restarts next to a running LLM, so the embedding server has `0.05` (`0.1`, 1.56 GiB,
  failed next to HyperQwen) and the LLM a value below what the embedding server leaves free. Next to the 4B embedding
  model on the GPUs (3.5 GiB per GPU with its runtime, FP8), the stock Qwen with a BF16 KV cache had only ~1 GiB of KV
  cache per GPU (~26k tokens), so configuration 3a uses the 0.6B model (1.5 GiB per GPU). With HyperQwen's smaller
  weights (7.3 instead of 9.5 GiB per GPU), configuration 3 has 5.2 GB of KV cache per GPU (int8, 278161 tokens) for
  the full 262144 tokens of context, and the 4B embedding model with its layers in RAM (1.7 GiB per GPU, see
  [below](#images-videos-and-qwen3-embedding-4b-2026-10-29)); 3a has 3.9 GB (int8, 209818 tokens) for 196608 tokens. Gemma's KV
  cache is compact, so configuration 4 uses the 4B model and gets 114688 tokens (121k in the KV cache). With 2.1 GB of
  KV cache (131072 tokens), the embedding server ran out of memory under load after both had started at the same time.
  Since 2026-12-14, configuration 4 uses the 4B model with its layers in RAM too, as the FP8 one takes 4846 MiB per
  GPU with vLLM 0.34 and 0.35 (see [below](#vllm-v035-hyperqwen-5db33c8-and-peer-to-peer-2026-12-14)).
- **1 GPU** (5, 6): on GPU 1, which has no desktop session. As on the Radeon VII, the KV cache is set explicitly
  (profiling leaves only 0.16 GiB for Gemma), int8 per token and head, with Triton attention, smaller prefill chunks
  and fewer CUDA graphs. FlashAttention 2, vLLM's default on Ampere, supports no quantized KV cache.
- Every configuration was stress-tested with a prompt of almost the full context and concurrent requests, while
  embedding batches ran on the same GPUs (`bench_http.py --mixed`), configurations 3 and 4 after starting
  both servers at the same time with `docker compose up -d`. The peaks were 15600-15960 MiB of the 16376 MiB
  (configuration 3: 15807 MiB, also with images and videos).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is needed for the single-GPU Gemma to load at all: without it,
  the Marlin repacking of the experts after loading ran out of memory.

## Speed

Measured with [`../agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py) (the results are in
[`../benchmark/results/big-machine.jsonl`](../benchmark/results/big-machine.jsonl)), with the previous llama.cpp
production preset (build b11046, Qwen3.8-27B UD-Q4_K_M with MTP, tensor split, and Qwen3-Embedding-8B) for
comparison; the current llama.cpp presets are compared in [Comparison with llama.cpp](#comparison-with-llama-cpp):

| Test | Qwen TP 2 (1) | Qwen 1 GPU (5) | Gemma TP 2 (2) | Gemma 1 GPU (6) | llama.cpp Qwen 2 GPUs (b11046) |
|---|---|---|---|---|---|
| Generation, 256 tokens | 63.2 | 27.5 | 253.6 | 129.7 | 61.3 |
| Chat, 6 requests | 55.4 | 27.1 | 198.3 | 125.5 | 55.5 |
| Code context of 6.4k tokens | 47.4 (1405) | 25.9 (813) | 140.4 (4764) | 101.2 (3345) | 52.3 (956) |
| Code context of 32k tokens | 32.6 (1282) | 22.1 (490) | 77.5 (3175) | 83.8 (2619) at 16k | 49.2 (929) |
| Prompt of 16k tokens | (1401) | (628 at 20k) | (4184) | (2175 at 29k) | (1003) |
| 4 x (8000-token prompt + 256 generated) | 28.0 s | - | 9.0 s | - | 43.1 s |
| 8 x (8000-token prompt + 256 generated) | 55.7 s | - | 16.8 s | - | 95.3 s |

Generation in t/s, prompt processing in parentheses. vLLM processes prompts 1.4 times as fast as llama.cpp with the
same model and finishes concurrent requests ~1.6 times as fast, but its attention slowed down more with the context
length (Qwen at 32k tokens: 32.6 vs 49.2 t/s). These Qwen measurements are from before the int8 KV cache and
HyperQwen; for the current ones, see [below](#hyperqwen-and-the-int8-kv-cache-2026-10-26).

**MTP.** Qwen's own MTP head with 2 drafted tokens: chat 37.5 -> 55.4 t/s, 6.4k context 36.6 -> 47.4 t/s, at the
cost of 0.6 GiB per GPU (KV cache 142k -> 105k tokens at `gpu-memory-utilization: 0.92`). Gemma's drafter: 198 t/s
in chat. On one GPU, MTP does not fit next to a useful context (as on the Radeon VII).

**Prefill chunk.** `max-num-batched-tokens: 8192` instead of the default 2048: no faster prompt processing
(1401 vs 1444 t/s) and 0.5 GiB less KV cache, so the default is kept for 2 GPUs.

**Embeddings.** Qwen3-Embedding-4B on one GPU: 7000 t/s (16 x 1024 tokens); 0.6B on both GPUs: 34000 t/s; 8B in
FP8 on one GPU: 3400 t/s. On the CPU, the 0.6B model embeds 1100 t/s with 16 threads, 940 t/s with 24 and 1120 t/s
with 32, i.e. more threads do not help next to the other users' jobs. llama.cpp (one slot, as in its preset):
4B Q6_K ~3200 t/s, 8B Q6_K ~2000 t/s.

## HyperQwen and the int8 KV cache (2026-10-26)

Configurations 3 and 1 (Qwen3.8-27B on both GPUs) with the optimizations of the RTX 3090 configurations of agx-z2e:

- From [`../vllm-rtx3090`](../vllm-rtx3090/README.md#qwen38-27b): the int8 KV cache read by the pth-flash-attn
  kernel of [`../vllm`](../vllm/README.md) (`attention-backend: CUSTOM`, also for the MTP drafter), and the recurrent
  state in FP16. Now in the stock-vLLM configurations (1, 3a).
- From [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md): HyperQwen's image, checkpoint and DFlash2
  drafter (configuration 3). HyperQwen supports tensor parallelism; its authors measured it on 2x RTX 3080 without
  peer-to-peer copies, like here. It runs with `--tensor-parallel-size 2 --disable-custom-all-reduce` and
  `NCCL_P2P_DISABLE=1`, and `EMBED_UVA=1` keeps the int8 token embedding in pinned RAM.
- From [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next/README.md): nothing. Its runtime, CPU expert kernel
  and CPU vision tower are for Qwen3.8-Flash-Next with its experts in RAM, not for a dense model on two GPUs.

All next to the 0.6B embedding server (TP 2), with the benchmark of [Commands](#commands) (`--depth 6400 32000 80000`,
plus the `edit` test of [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/changelog.md#hyperqwens-modes): a
2.2k-token file output again with one identifier renamed). The results are in
[`../benchmark/results/big-machine.jsonl`](../benchmark/results/big-machine.jsonl):

| Test | Stock vLLM, BF16 KV (3 before) | Stock vLLM, int8 KV + pth-flash-attn (3a) | HyperQwen `SPEC=mtp` | **HyperQwen `SPEC=dflash2` (3)** |
|---|---|---|---|---|
| Context | 94208 | 196608 | 131072 (tested) | **262144** |
| Generation, 256 tokens | 63.5 | 62.5 | 92.8 | **90.4** |
| Chat, 6 requests | 54.6 | 52.5 | 91.2 | **98.0** |
| Code context of 6.4k tokens | 49.0 (1327) | 56.8 (1305) | 93.6 (1388) | **91.7 (1389)** |
| Code context of 32k tokens | 31.2 (1203) | 54.3 (1178) | 91.8 (1251) | **89.5 (1259)** |
| Code context of 80k tokens | 20.8 (1034) | 53.3 (998) | 85.2 (1053) | **85.8 (1058)** |
| Code context of 200k tokens | - | - | - | **86.3 (754)** |
| Edit (2.2k tokens copied with a change) | 72.0 | 77.0 | 134.6 | **243.5** |
| Prompt of 16k tokens | (1328) | (1295) | (1353) | **(1366)** |
| 4 x (8000-token prompt + 256 generated) | 29.4 s | 29.0 s | 25.9 s | **25.0 s** |
| 8 x (8000-token prompt + 256 generated), with embeddings | 116.2 s | 115.3 s | 99.5 s | **99.8 s** |
| PaperQA2, thinking "low" (q1 / q2 / q3) | (60-64 s) | 61 / 61 / 70 s | 44 / 46 / 48 s | **40 / 41 / 46 s** |
| PaperQA2, no thinking | (29-32 s) | 32 / 31 / 34 s | 26 / 27 / 29 s | **24 / 25 / 26 s** |
| Peak VRAM per GPU (with the embedding server) | 15873 MiB | 15907 MiB | 13275 MiB (4 GB KV cache) | **15723 MiB** |

Generation in t/s, prompt processing in parentheses. The PaperQA2 times are with the 75 papers of 2026-10-26 (index
built in 126 s); the ones in parentheses are from the [PaperQA2](#paperqa2) section (71 papers). The HyperQwen modes
ran with a 4 GB KV cache (KV_MEM) except the final column, whose larger cache made no difference to the speed in
the other tests.

- **HyperQwen with DFlash2 is the fastest** in everything except the 4 concurrent requests, where its MTP mode is as
  fast: PaperQA2 answers 1.5 times as fast as with stock vLLM (and 2.2 times as fast as llama.cpp), chats 1.8 times,
  long contexts 2.9-4.1 times, and code edits 3.4 times, with the full context of the model next to the embedding
  server. HyperQwen's checkpoint is a different int4 quantization (AutoRound, int4 lm_head), but its answers covered
  the same points with the same excerpts as stock vLLM's (compared for question 2 in both modes). The draft
  acceptance is lower than with MTP (~30 % of 7 drafted tokens per step vs ~55 % of 2-3), but more tokens are
  accepted per step.
- **The int8 KV cache with pth-flash-attn** (3a) does not change the speed at short contexts, but keeps the
  generation at ~54 t/s up to 80k tokens of context (BF16 with FlashAttention: 31 t/s at 32k, 21 t/s at 80k), and
  the KV cache holds twice as many tokens.
- **The prompt processing** is about the same in all variants (1300-1400 t/s at 16k), so the concurrency tests,
  which are mostly prompt processing, improve the least. HyperQwen's `INT8_ACT` (W4A8 prefill, +20-30 % prompt
  processing on the RTX 3090) was not tried, as it costs +4 % perplexity.
- **No CPU KV offloading in configuration 3**: the GPUs hold 299648 tokens, so a conversation evicted from them has
  had more than 8 GiB of newer KV blocks (~0.1 MB per token with the recurrent-state snapshots) written to the CPU
  cache after it, and is gone from there too. Its second worker also could not pin the region at TP 2
  (`cudaHostRegister failed for rank=1`), so it would stay pageable. The stock configurations keep their 8 GiB.
- HyperQwen's launcher warns that `KV_MEM` is above its default; that limit is for the whole model on one 24 GB
  GPU, while `KV_MEM` is per GPU here. The stress test passed (15697 MiB with a 255k-token prompt, 4 and 8 concurrent
  30k-token prompts with embeddings at the same time).
- HyperQwen takes 6-7 min to start (stock vLLM: 3-5 min). Its MTP mode leaves more context in the same memory
  (8 instead of 4 sequences, 206289 instead of 195715 tokens with 4 GB), but is not needed for PaperQA2's 4
  concurrent requests.

## Images, videos and Qwen3-Embedding-4B (2026-10-29)

Configuration 3 got image and video input and the larger embedding model, with the same 262144 tokens of context.

**Images and videos.** HyperQwen runs with the image of [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md#images-and-videos):
the vision tower of Qwen3.8-27B in FP32 on the CPU (transformers' Qwen3-VL vision model), its inputs on the CPU, and
only the embeddings copied to the GPUs. It takes no VRAM, so the KV cache is unchanged. The limits are the same as
there: up to 64 images per request, scaled down to 1 megapixel each, and 1 video, sampled at 2 frames per second, at
most 64 frames and 12.6 megapixels over all frames (~6000 tokens). With tensor parallelism, every worker runs the
encoder with the same inputs. [`cpu_vision.py`](../agx_ai/vllm/hyperqwen/cpu_vision.py) therefore splits the frames
of the videos and the images between the two workers, each computes its share, and they exchange the embeddings over
NCCL. The tower attends within each frame, and its position embeddings depend only on the height and width of a frame,
so the result is bit-identical to computing all frames at once (tested with a small random model: videos, several
images, both mixed). Each worker uses 8 threads, 16 in total as for the other CPU work on this shared machine; a worker
that computes alone (a single image) uses 16.

Measured with generated test media (greedy, without thinking; all answers correct, e.g. the text and the shapes of the
image, the movement of a red square and the change of a word in the videos):

| Input | Prompt tokens | Time of the request |
|---|---|---|
| 1280x960 image with text and three shapes | 1000 | 11.0 s (again: 1.0 s, from the caches) |
| 16 1280x960 images, each with its number | 15608 | 151-179 s |
| 20-s 640x360 video, 30 fps | 4596 | 35-44 s |
| 30-s 1920x1080 video, 30 fps | 5986 | 46-58 s (mean of 5 new videos: 51 s) |
| 95k tokens of code and the 1080p video | 95257 | 94 s |

The times vary with the load of the other users' jobs (load average 32-37 of 64 threads). The first worker alone
with 16 threads took 51-58 s (mean 55 s) for the 1080p video; with 32 threads 48 s for the video and 8.3 s for the
image, not used on this shared machine. The VRAM peak with media was the same as without (15681 MiB per GPU with
5.6 GB of KV cache), and the container takes ~3.5 GiB more RAM (the tower's weights in both workers).

**A video stops the other requests.** vLLM runs the encoder within the engine's step, so while the CPU computes an
image or a video, no other request generates tokens: a text generation paused for 10.6 s while an image was encoded,
and for 50.5 s for the 1080p video (median gap between its tokens: 31 ms). The same holds for
[`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md). PaperQA2 uses no images.

**Qwen3-Embedding-4B with its layers in RAM.** On the GPUs, the 4B model would need ~2 GiB more per GPU than the
0.6B model, i.e. ~100k tokens less context. An embedding server processes large batches of chunks, so it can stream
its weights from RAM: vLLM's prefetch offloading (`offload-backend: prefetch`) keeps all 36 layers in pinned RAM and
copies each one to the GPU ahead of its use ([`config-embedding-tp2-qwen-4b.yaml`](config-embedding-tp2-qwen-4b.yaml)).
Next to HyperQwen (16 x 1024 or 32 x 1024 tokens, embeddings per second):

| Embedding server | VRAM per GPU | Embeddings | Single text |
|---|---|---|---|
| 0.6B, on the GPUs (before) | 1486 MiB | 26400-28200 t/s | 0.05 s |
| 4B BF16, layers in RAM, 2048-token batches, 1 layer ahead | 1578 MiB | 5017 t/s | 0.34 s |
| 4B, 4096-token batches, 1 layer ahead | 1560 MiB | 5895 t/s | 0.32 s |
| **4B, 4096-token batches, 2 layers ahead (configuration 3)** | **1692 MiB** | **7153-7158 t/s** | **0.23 s** |
| 4B, 4096-token batches, 3 layers ahead | 1812 MiB | 7560 t/s | 0.22 s |
| 4B, 4096-token batches, 4 layers ahead | 1892 MiB | 7242 t/s | 0.23 s |

As fast as the 4B model on one GPU without offloading (7000 t/s), with 3.6 GB of pinned RAM per GPU. vLLM's FP8
quantization fails with the prefetch offloading ("Cannot copy out of meta tensor"), so the model runs in BF16, which
retrieved as well as FP8 in the [retrieval test](#embedding-models) (R@10 0.922 for both, 0.892 for the 0.6B model).
With 4096-token batches, the server ran out of VRAM next to HyperQwen's previous KV cache of 5.6 GB, which held
299648 tokens; 262144 tokens of context need only ~1.06 times that, so `KV_MEM` is now 5.2 GB (278161 tokens; HyperQwen
13380 instead of 14148 MiB per GPU).

Configuration 3 with these changes, measured as in the previous section (2026-10-29):

| Test | 3 on 2026-10-26 (0.6B) | **3 now (4B in RAM, vision)** |
|---|---|---|
| Generation, 256 tokens | 90.4 | 92.6 |
| Chat, 6 requests | 98.0 | 103.7 |
| Code context of 6.4k / 32k / 80k / 200k tokens | 91.7 / 89.5 / 85.8 / 86.3 | 102.1 / 94.3 / 92.3 / 86.8 |
| Prompt of 16k tokens | (1366) | (1452) |
| Edit | 243.5 | 245.8 |
| 4 x (8000-token prompt + 256 generated) | 25.0 s | 24.7 s |
| 8 x (8000-token prompt + 256 generated), with embeddings | 99.8 s (embeddings 12406 t/s) | 110.9 s (embeddings 3207 t/s) |
| PaperQA2, thinking "low" (q1 / q2 / q3) | 40 / 41 / 46 s | 42 / 44 / 50 s |
| PaperQA2, no thinking | 24 / 25 / 26 s | 26 / 27 / 29 s |
| Building the PaperQA2 index (75 papers) | 126 s | 348 s |
| Peak VRAM per GPU | 15723 MiB | 15807 MiB |

The text speed is the same (the differences are within the run-to-run variation). The PaperQA2 questions take ~2 s
longer: the 4B model's excerpts gave 14-17 % longer prompts, and its answers cited more different papers (question 2:
4 papers instead of 2, question 3: 4 instead of 3). The stress test (a 255k-token prompt, 4 and 8 concurrent
30k-token prompts with embedding batches, and a video, 16 images and a 95k-token prompt with a video at the same time)
peaked at 15781 MiB per GPU, without errors.

Other findings:

- **Not faster:** NCCL's low-latency protocol (`NCCL_PROTO=LL`) for the all-reduces through host memory: generation
  the same (edits 241 vs 246 t/s), prompt processing 16 % slower (1222 vs 1449 t/s at 6.4k).
- The other configurations of this repository have no further optimizations for this one: their CUDA graph and
  prefill chunk settings, MTP 3, FlashInfer and the clock limit of the RTX 3070 were slower or are not needed, and
  HyperQwen's `INT8_ACT` (prompt processing +23-63 % on the RTX 3090, but chat 136 -> 40 t/s, +4 % perplexity) and
  `DFLASH_TOKENS=15` (not with pth-flash-attn) do not fit a generation-bound use. The largest remaining one is
  `iommu=pt` (see [Peer-to-peer copies](#peer-to-peer-copies-between-the-gpus-2026-12-14)), done on 2026-12-14.

## vLLM v0.35, HyperQwen 5db33c8 and peer-to-peer (2026-12-14)

Three changes at once, each measured on its own:

- The stock configurations from the tag `v0.34` to `v0.35` of [`../vllm`](../vllm/README.md) (vLLM 0.35.0, CUDA 13.2).
  The tag `v0.34` had carried vLLM 0.34.0 since 2026-11-29 without being measured here; the numbers above are from
  vLLM 0.31.0.
- HyperQwen from its commit `ce9615c` (vLLM 0.31.0) to `5db33c8` (2026-12-14), the newest, which is still on vLLM
  0.34.0. Its `MAX_LEN` is now 262136: it refuses a context whose 8 look-ahead positions of DFlash2 would go beyond the
  drafter's 262144. The CPU embedding server from `vllm/vllm-openai-cpu:v0.31.0` to `v0.35.0`.
- The kernel has `iommu=pt`, so NCCL uses peer-to-peer copies (see
  [above](#peer-to-peer-copies-between-the-gpus-2026-12-14)); `NCCL_P2P_DISABLE` is commented out.

Quick comparison: each server started with the old and the new image back to back, with `bench_http.py --tests chat
depth edit --depth 32000 --long-requests 1 --repeat 1 --chat-n-predict 256` (and `image` for HyperQwen) and the
retrieval test of `quality_http.py` at 8000 tokens with the old image as the reference; labels "rtx-a4000 update
2026-12-14, ..." in [`../benchmark/results/big-machine.jsonl`](../benchmark/results/big-machine.jsonl). Not comparable
with the full benchmarks above. Generation in t/s, prompt processing in parentheses.

**Configuration 3** (HyperQwen and Qwen3-Embedding-4B, started together):

| | Chat | Code context of 32k | Edits | Image 1280x960 | Retrieval (mean KLD) | Peak VRAM |
|---|---|---|---|---|---|---|
| `ce9615c`, embedding server v0.34 | 104.9 | 92.8 (1282) | 243.7 (1399) | 7.8 s | 40/44 | 15707 MiB |
| `5db33c8`, embedding server v0.35 | 107.6 | 101.6 (1297) | 252.2 (1421) | 9.7 s | 41/44 (0.00018) | 15403 MiB |
| the same with peer-to-peer copies | 112.9 | 106.1 (1473) | 264.0 (1653) | 7.6 s | 41/44 (0.0) | 15551 MiB |
| and the custom all-reduce (not used) | 117.6 | 110.1 (1474) | 274.7 (1651) | 7.4 s | 41/44 (0.0) | 15809 MiB |

The mean KLD of the rows with peer-to-peer copies is against the new image without them, the others against the old
image.

- The new HyperQwen is as fast or faster: the code context differs by the accepted drafts of one sampled text (30.1
  vs 32.8 %), chats and edits +3 %. The image took 9.7 s in that one run, 7.6 and 7.4 s in the next two with the same
  image (on the CPU, which other users share). 300 MiB less VRAM. The KV cache holds 274561 instead of 278161 tokens
  with the same `KV_MEM`, as vLLM 0.34 rounds the block size up to 64 tokens: still 1.05 times the context.
- The embedding server (v0.35): 8608 instead of 8225 t/s; its embeddings agree with sentence-transformers as before
  (cosine similarity at least 0.9997 for 32 test texts, with both images).
- Peer-to-peer copies: prompts +14-16 %, generation +4-5 %, the same answers.
- As it runs now (`docker compose up -d`, both servers together): a prompt of 260636 tokens at 731 t/s, then 4 and 8
  concurrent prompts of 30000 tokens with embedding batches at the same time, peak 15199 MiB; an image, a 20-s video
  (4603 tokens, 25.5 s, previously 35-44 s for the same kind of video) and four images in one request (22.8 s, all
  four read correctly; the two workers exchange the embeddings of the frames and images over NCCL), peak 15319 MiB.

**The stock configurations with tensor parallelism**, with 4 sequences and a shorter context, because neither image
started them as they were (see below):

| | Chat | Code context of 32k | Edits | Retrieval (mean KLD) |
|---|---|---|---|---|
| Qwen3.8-27B (1), 163840 tokens: v0.34 | 52.9 | 59.6 (1266) | 77.6 (1404) | 42/44 |
| v0.35 | 54.8 | 55.5 (1267) | 79.2 (1412) | 42/44 (0.0001) |
| v0.35, peer-to-peer copies | 55.2 | 55.9 (1392) | 79.8 (1569) | 42/44 (0.0) |
| Gemma 4 26B-A4B (2), 237568 tokens: v0.34 | 199.2 | 147.3 (3681) | 228.9 (4822) | 36/44 |
| v0.35 | 201.9 | 141.5 (3890) | 229.7 (5384) | 36/44 (0.00026) |
| v0.35, peer-to-peer copies | 206.2 | 157.2 (4477) | 235.8 (6747) | 36/44 (0.00024) |

- Qwen's code context: the drafts of the sampled text were accepted less often with v0.35 (59.8 vs 70.1 %); per verify
  step, the new image is not slower (25.3 vs 24.8 steps per second). Gemma's differs by 4 %, within the noise of one
  sample, and its prompts are 6-12 % faster.
- **Neither image started configurations 1 and 2 as they were**: with `gpu-memory-utilization: 0.95`, vLLM 0.34 and
  0.35 left only 2.93 GiB of KV cache per GPU to Qwen's attention layers (229376 tokens need 3.99 GiB) and 2.82 GiB to
  Gemma's full-attention layers (262144 tokens need 2.99 GiB) of the 5.05 and 4.83 GiB that it reported as
  available, while ~1.5 GiB per GPU stayed unused. The ~2 GiB per GPU that went elsewhere are about the same for both
  models, and the cause is not known (Qwen's recurrent states, which prefix caching keeps at block boundaries in the
  same pool since vLLM 0.34, and Gemma's sliding-window layers would differ); `max-num-seqs: 4` alone gained only
  0.1 GiB. An explicit `kv-cache-memory-bytes` restores both contexts with 8
  sequences: Qwen 4.6 GB (245928 tokens; a 227876-token prompt at 776 t/s, peak 15252 MiB), Gemma 3.9 GB (317928
  tokens; a 260644-token prompt at 1166 t/s, peak 14636 MiB).
- **Gemma with tensor parallelism crashed with v0.35** ("out of resource: shared memory, Required: 196608, Hardware
  limit: 101376"): the launch parameters of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) for Gemma 4's full-attention
  layers on sm_86 were tuned for an int8 KV cache, and these configurations use a 16-bit one. They now apply only to a
  1-byte KV cache; the table above is with that fix.
- Configurations 3a and 4 (KV cache set explicitly) start unchanged: 206750 and 121035 tokens. Next to their
  embedding servers, with prompts of almost the full context and 4 and 8 concurrent prompts with embeddings: peak
  15665 MiB for 3a (195108 tokens at 831 t/s). **Configuration 4 no longer started**: its FP8 embedding server takes
  4846 MiB per GPU (README of 2026-10: 3.5 GiB) with both images (vLLM 0.34 and 0.35 quantize the BF16 checkpoint
  online, and the memory of loading it is not returned), so the 11.24 GiB that Gemma's startup check needs were not
  free, and Gemma restarted in a loop. It now uses the embedding server of configuration 3 (BF16, layers in RAM,
  1.7 GiB per GPU): a 113188-token prompt at 2319 t/s, 4 and 8 concurrent prompts with embeddings, peak 13975 MiB
  (15914 MiB on one GPU while Gemma loads).

**One GPU and the embedding servers:**

| | Chat | Code context (prompt) | Retrieval (mean KLD) | KV cache |
|---|---|---|---|---|
| Qwen3.8-27B (5): v0.34 | 27.1 | 22.3 at 32k (640) | 43/44 | 46080 tokens |
| v0.35 | 27.1 | 23.6 (707) | 43/44 (0.0002) | 42130 tokens |
| Gemma 4 26B-A4B (6): v0.34 | 122.7 | 67.3 at 24k (2327) | 36/44 | 47568 tokens |
| v0.35 | 123.6 | **103.3 (3504)** | 36/44 (0.0018) | 47568 tokens |

- Gemma on one GPU: +53 % at 24k tokens of context, from the launch parameters of the Triton attention for Gemma 4 on
  sm_86 in `v0.35.patch` (its KV cache is int8).
- Qwen on one GPU: 9 % less KV cache, still 1.03 times its 40960 tokens; a 39460-token prompt at 688 t/s, peak 15635
  MiB.
- Embeddings (16 x 1024 tokens; cosine similarity with sentence-transformers' embeddings of 32 test texts, the same
  with both versions): Qwen3-Embedding-4B on one GPU 6839 / 6809 t/s (at least 0.9998), 0.6B with TP 2 27173 / 31808
  t/s (0.9999), 4B in FP8 with TP 2 7278 / 7979 t/s (0.9956, from the FP8 weights), 0.6B on the CPU 1003 / 1019 t/s
  (1.00000).

## Embedding models

Which embedding model finds the right excerpts on the actual corpus? [`../agx_ai/benchmark/embedding_retrieval_eval.py`](../agx_ai/benchmark/embedding_retrieval_eval.py)
gave 300 random chunks of the PaperQA2 index (1668 chunks of 5000 characters, ~2M tokens, 71 papers) to Gemma 4,
which wrote one specific question per chunk (269 questions; 31 chunks such as reference lists were skipped). Each
embedding model then ranked all 1668 chunks for each question, without an instruction prefix, as PaperQA2 does.
Recall@k: how often the chunk that the question was written from is among the top k. PaperQA2 gives the top
`evidence_k = 10` chunks to the LLM. The results are in
[`../benchmark/results/big-machine-embedding.jsonl`](../benchmark/results/big-machine-embedding.jsonl).

| Model | Server | R@1 | R@5 | R@10 | MRR | Dimensions | Time for the 1668 chunks |
|---|---|---|---|---|---|---|---|
| Qwen3-Embedding-4B BF16 | vLLM, 1 GPU | 0.651 | 0.877 | **0.922** | 0.757 | 2560 | 308 s |
| Qwen3-Embedding-4B FP8 | vLLM, 1 GPU | 0.651 | 0.874 | **0.922** | 0.756 | 2560 | 361 s |
| Qwen3-Embedding-4B Q6_K | llama.cpp, 1 GPU | 0.654 | 0.874 | **0.922** | 0.756 | 2560 | 636 s |
| Qwen3-Embedding-8B FP8 | vLLM, 1 GPU | 0.651 | 0.881 | 0.918 | 0.755 | 4096 | 680 s |
| Qwen3-Embedding-8B BF16 | vLLM, TP 2 | 0.643 | 0.874 | 0.918 | 0.754 | 4096 | 418 s |
| Qwen3-Embedding-8B Q6_K (llama.cpp production) | llama.cpp, 1 GPU | 0.639 | 0.874 | 0.914 | 0.748 | 4096 | 1025 s |
| Qwen3-Embedding-0.6B BF16 | vLLM, 1 GPU | 0.569 | 0.844 | 0.892 | 0.687 | 1024 | 51 s |
| EmbeddingGemma 2 BF16 | llama.cpp, 1 GPU | 0.320 | 0.554 | 0.673 | 0.430 | 768 | 265 s |

- The 4B model retrieves as well as the 8B model on this corpus, at about half the time and memory. FP8 and Q6_K
  lose nothing measurable.
- The 0.6B model misses the right chunk among the top 10 for 3 more questions in 100, but embeds 6 times as fast.
- EmbeddingGemma 2 (September 2026, 768 dimensions) is trained with task prefixes (`task: search result | query: `,
  `title: none | text: `), which PaperQA2 does not add; without them, it is far behind. vLLM 0.31 does not support it.
- See below for EmbeddingGemma 2 with its prefixes on the larger corpus of 2026-12-15.

### EmbeddingGemma 2 on the GPUs with its prefixes (2026-12-15)

The index had grown to 4950 chunks (170 papers, ~6M tokens), so the questions were written again, by Qwen4-35B-A3B
(241 questions from 300 sampled chunks), and both models were measured on them. The prefixes are the `query` and
`document` prompts of each model's `config_sentence_transformers.json` (`--query-prefix`, `--doc-prefix`):
EmbeddingGemma 2 `task: search result | query: ` and `title: none | text: `, Qwen3-Embedding a query instruction
(`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:`) and nothing before
the documents. Both next to Qwen4 in [`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4) (`QWEN4_EMBEDDING_CONFIG`).
Embedding speed: the chunks as requests of 16 from 5 documents at once (as PaperQA2 indexes), and one request of
64 x 500 tokens (`bench_http.py --tests embedding --embed-texts 64 --embed-tokens 500`).

| Model | Prefixes | R@1 | R@5 | R@10 | MRR | Dimensions | Chunks, PaperQA2-like | 64 x 500 tokens | VRAM per GPU |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-Embedding-4B BF16, layers in RAM, TP 2 | none | 0.519 | 0.797 | 0.880 | 0.639 | 2560 | 8860 t/s | 8704-8869 t/s | 1928 MiB |
| Qwen3-Embedding-4B BF16, layers in RAM, TP 2 | query instruction | 0.548 | 0.768 | **0.884** | **0.657** | 2560 | | | |
| EmbeddingGemma 2 BF16, DP 2 ([`config-embedding-dp2-gemma2.yaml`](config-embedding-dp2-gemma2.yaml)) | none | 0.278 | 0.485 | 0.552 | 0.375 | 768 | **142200 t/s** | **125002-125974 t/s** | **886 MiB** |
| EmbeddingGemma 2 | query + document | 0.461 | 0.768 | 0.846 | 0.594 | 768 | | | |
| EmbeddingGemma 2 | `task: question answering` + document | 0.456 | 0.768 | 0.838 | 0.587 | 768 | | | |
| EmbeddingGemma 2 | query only | 0.344 | 0.585 | 0.664 | 0.455 | 768 | | | |
| EmbeddingGemma 2 | query + `title: <the paper's title> \| text: ` | 0.432 | 0.672 | 0.743 | 0.542 | 768 | | | |

- **The prefixes are essential for EmbeddingGemma 2**: R@10 0.552 without them, 0.846 with both. The document prefix
  matters as much as the query prefix. Its `QuestionAnswering` prompt is no better than the `query` one. The model
  card's document prompt has a slot for the title, but the papers' real titles (from PaperQA2's manifest) made it
  worse than `title: none` (R@10 0.743): every chunk of a paper then starts with the same text, which pulls them
  together, so the chunk that answers a question stands out less from its neighbours.
- **Qwen3-Embedding-4B still retrieves best** (R@10 0.884 vs 0.846, MRR 0.657 vs 0.594), so it stays the default.
  Its query instruction changes little (R@1 +0.03, R@5 -0.03), and as it touches only the queries, the index stays.
- **EmbeddingGemma 2 is 16 times as fast** and takes less than half the VRAM: the whole index embeds in under a
  minute instead of ~11 minutes. Its config ([`config-embedding-dp2-gemma2.yaml`](config-embedding-dp2-gemma2.yaml))
  has the layout measurements: one copy per GPU (`data-parallel-size: 2`) is 1.6 times as fast as tensor parallelism,
  which costs more over PCIe than this small model gains. The towers for images and audio are not loaded
  (`limit-mm-per-prompt` 0), so the text model takes 0.28 GiB per GPU.
- The embeddings of vLLM 0.35 on the GPUs match sentence-transformers 6.3 in FP32 (`embedding_compare.py`, cosine
  similarity 0.99994-0.99999, also beyond the 512-token sliding window).
- [`../../phd-research/phd_code/literature/paperqa/`](../../phd-research/phd_code/literature/paperqa/) adds the
  prefixes of the model's `config_sentence_transformers.json` itself (and a separate index for a document prefix).
- The questions are generated from single chunks, and some could be answered by several chunks or papers, so the
  absolute recall is a lower bound; the comparison between the models is what matters.

## PaperQA2

[`paperqa`](../../phd-research/phd_code/literature/paperqa/) (then `paperqa_ask.py`) with `PAPERQA_SETUP=vllm-rtx-a4000`, a separate index per
embedding model (`PAPERQA_INDEX_DIR`), and three questions:

1. What sets the peak frequency of the sound-wave GW spectrum?
2. How does the sound speed affect the GW spectrum from sound waves?
3. What are the main sources of uncertainty in predicting the gravitational wave spectrum from a first-order phase
   transition?

Time per question in s (the `ask` call; +3 s for starting Python), and the number of excerpts used for the answer
(contexts, at most 10):

| Configuration | Thinking | q1 | q2 | q3 | Generated tokens per question |
|---|---|---|---|---|---|
| 1 + 8: Qwen TP 2, 0.6B on the CPU | low | 56 (10) | 59 (10) | 61 (10) | 5600-6300 |
| 3: Qwen TP 2 + 0.6B TP 2 | low | 60 (10) | 62 (10) | 64 (8) | 5600-6100 |
| 3: Qwen TP 2 + 0.6B TP 2 | off | 29 (10) | 29 (10) | 32 (7) | 1700-2000 |
| 5 + 7: Qwen 1 GPU, 4B on GPU 0 | low | 130 (10) | 146 (10) | 150 (10) | 5800-7300 |
| 5 + 7: Qwen 1 GPU, 4B on GPU 0 | off | 53 (10) | 55 (8) | 54 (7) | 1600-2000 |
| 2 + 8: Gemma TP 2, 0.6B on the CPU | on | 84 (9) | 89 (6) | 105 (2) | 20000-24000 |
| 2 + 8: Gemma TP 2, 0.6B on the CPU | off | 8 (10) | 11 (10) | 9 (4) | 1200-2000 |
| 4: Gemma TP 2 + 4B TP 2 | on | 94 (9) | 68 (7) | 113 (3) | 15000-24000 |
| 4: Gemma TP 2 + 4B TP 2 | off | 10 (10) | 11 (10) | 10 (5) | 1500-2000 |
| 6 + 7: Gemma 1 GPU, 4B on GPU 0 | off | 13 (10) | 14 (6) | 15 (5) | 1600-1700 |

Building the index of the 71 papers (2M tokens): 97 s with the 0.6B model on both GPUs (3), 309 s with the 4B model
next to Gemma (4), 39 min with the 0.6B model on the CPU (8).

Findings:

- **The generated tokens dominate.** A question needs ~16-22k prompt tokens (the evidence summaries of 10-20
  excerpts and the answer), which take only a few seconds, but Qwen at reasoning effort "low" generates ~600 tokens per
  summary. So the generation speed under 4 concurrent requests and the amount of thinking decide.
- **Gemma 4 thinks much more.** It has no effort levels, so `PAPERQA_THINKING=low` means full thinking: up to 3000
  tokens per summary, ~22k per question, and fewer excerpts were judged relevant. PaperQA2 sends temperature 0, and in
  the first run one response looped until the 262k context was full (the speculative decoding acceptance at 100 %
  for minutes) and the agent timed out after 500 s. `paperqa_ask.py` therefore caps the generated tokens per request
  (`PAPERQA_MAX_TOKENS`, default 8192). Even then, the third question failed once, as the answer step got no content.
  Without thinking (`PAPERQA_THINKING=0`), Gemma is reliable and 6-9 times as fast.
- **Prefix caching and CPU KV offloading do not help PaperQA2.** Asking question 1 again took as long (56 s): 1600 of
  72k prompt tokens hit the prefix cache, none the CPU cache, as the summaries are generated anew and the KV cache
  on the GPUs (75-374k tokens) is far larger than one question needs. For Qwen, the Gated DeltaNet states are also
  only cached at 784-token blocks. The offloading is kept for long chats in the 2-GPU configurations (8 GiB of pinned
  RAM), but not on 1 GPU, where its GPU buffers made Qwen run out of memory.
- The answer quality is compared in [Comparison with llama.cpp](#comparison-with-llama-cpp).

## Comparison with llama.cpp

The llama.cpp presets of [`../llama-cpp-rtx-a4000`](../llama-cpp-rtx-a4000) on the same machine (build b11541,
see its README), with the same benchmark and the same PaperQA2 questions:

| | llama.cpp | vLLM |
|---|---|---|
| **Qwen3.8-27B, 2 GPUs** | UD-Q4_K_M, tensor split, MTP, + Qwen3-Embedding-4B Q6_K | HyperQwen (W4A16), TP 2, DFlash2, + Qwen3-Embedding-0.6B (3 on 2026-10-26; with the 4B model: 42-50 s and 26-29 s per question) |
| Context | 98304 | 262144 |
| Chat / 32k context | 52.5 / 47.7 t/s | 98.0 / 89.5 t/s |
| Prompt processing (16k) | 981 t/s | 1366 t/s |
| 4 x 8000-token prompts | 44.7 s | 25.0 s |
| PaperQA2, thinking "low" | 89-103 s per question | 40-46 s |
| PaperQA2, no thinking | 47-50 s | 24-26 s |
| **Gemma 4 26B-A4B QAT, 2 GPUs** | UD-Q4_K_XL, layer split, MTP, + Qwen3-Embedding-4B Q6_K | int4 (Google's Q4_0), TP 2, MTP, + Qwen3-Embedding-4B FP8 (4) |
| Context | 262144 | 114688 (262144 without the embedding model) |
| Chat / 32k context | 134.7 / 72.4 t/s | 198.3 / 77.5 t/s |
| Prompt processing (16k) | 3306 t/s | 4184 t/s |
| 4 x 8000-token prompts | 16.7 s | 9.0 s |
| PaperQA2, no thinking | 25-29 s | 10-11 s |
| **Gemma 4 26B-A4B QAT, 1 GPU** | 19 layers of experts on the CPU, + embedding on GPU 0 | all on GPU 1 (6), + Qwen3-Embedding-4B on GPU 0 (7) |
| Context | 262144 | 30720 |
| Chat / 32k context | 60.6 / 53.3 t/s | 125.5 / 83.8 t/s (at 16k) |
| 4 x 8000-token prompts | 25.4 s | 13.2 s (4 x 6000) |
| PaperQA2, no thinking | 34-40 s | 13-15 s |
| **Building the PaperQA2 index** | 702 s (4B, 1 slot) | 97 s (0.6B, 3), 309 s (4B FP8, 4) |
| **Start** | ~15 s; the models are unloaded after 10 min of inactivity and reloaded in seconds | 1.5-2.5 min; the GPU memory stays allocated |

- **Speed.** With the same model, vLLM answers PaperQA2 questions 2.2 (Qwen with HyperQwen; 1.6 with stock vLLM) to
  2.5 (Gemma) times as fast and builds the index 2-7 times as fast. It processes prompts faster, batches the
  concurrent requests better, and its embedding server is twice as fast as llama.cpp's single slot. llama.cpp fits
  more context with Gemma on one GPU (262144 with the experts on the CPU vs 30720). Before the int8 KV cache and
  HyperQwen, llama.cpp generated faster with Qwen at long contexts (32k: 47.7 vs 32.6 t/s); now vLLM does (89.5 t/s).
- **Quality.** The answers of the same model on the two backends are equivalent; the differences between the runs
  are within the variation of the excerpts that are selected. Between the models, Qwen3.8-27B with thinking at
  "low" gave the most complete and precise answers (e.g. for question 2: the shift of the peak to $k_* \sim 2 c_s k_p$,
  the low-frequency tilt $k^{3-2\nu}$, the change of the fluid solutions and the $f_2 \propto 1/c_s$ break). Without
  thinking, Qwen covered nearly the same points. Gemma without thinking gave well-structured but shallower answers,
  missing e.g. the peak shift in question 2 and keeping fewer excerpts in question 3 (2-5 instead of 7-10).
- **Mixed.** llama.cpp for the LLM and vLLM for the embeddings works (`PAPERQA_EMBED_BACKEND=vllm`; tested with
  llama.cpp's single-GPU Gemma and configuration 7: 33-38 s per question, the same as with llama.cpp's own embedding
  model). The question time is dominated by the LLM, so a mixed setup only speeds up building the index. vLLM is
  faster in both roles, so mixing is useful only if the LLM has to run on llama.cpp (see below).
- **Tensor split for Gemma in llama.cpp** loads (with ubatch-size 1024), but crashes on the first request
  (`fattn.cu:762: fatal error`); layer split works. Experts on the CPU with 2 GPUs (`n-cpu-moe = 6`) are slower
  (chat 94 vs 135 t/s) and not needed, as the full context fits on the GPUs.

## Recommendation

For PaperQA2 on this machine: **vLLM, configuration 3** (Qwen3.8-27B with HyperQwen and Qwen3-Embedding-4B with its
layers in RAM, both with tensor parallelism on both GPUs, the default in [`.env`](.env)), with `PAPERQA_BACKEND=vllm` (now `PAPERQA_SETUP=vllm-rtx-a4000`):

- ~45 s per question at reasoning effort "low", or ~27 s without thinking (`PAPERQA_THINKING=0`) with answers of
  nearly the same quality. Stock vLLM (3a) needs 1.5 times as long, llama.cpp 2 times as long with the same model.
- The better of the tested embedding models for this corpus (the right excerpt among the top 10 for 92 instead of 89 %
  of the questions); the index of all 75 papers is rebuilt in ~6 min. The 0.6B model
  (`EMBEDDING_CONFIG=config-embedding-tp2-qwen.yaml`) rebuilds it in ~2 min, with ~2 s shorter questions.
- 262136 tokens of context for other clients, at ~87-104 t/s from short chats to 200k tokens of context, and images
  and videos (the vision tower on the CPU, which pauses the other requests while it computes).

If speed matters more than depth, **configuration 4** with `PAPERQA_THINKING=0`: Gemma 4 answers in ~10 s, with
shallower answers. Gemma's thinking is not worth it in PaperQA2: it made the questions 6-9 times as slow, looped once
and failed one question.

A mixed setup brings no benefit for PaperQA2. llama.cpp remains the better choice when the GPUs should be free most
of the time (its router unloads idle models after 10 minutes and reloads them in seconds, while vLLM keeps the GPU
memory allocated), for long single conversations (Gemma with 262144 tokens of context on one GPU, faster generation
at long contexts), or for switching between many models on one port.

## Commands

```sh
cd ../benchmark
# Serving speed of the LLM, with the embedding server (--mixed: embedding batches during the concurrent requests)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9931 --embedding-url http://localhost:9933 \
    --env-file ../llama-cpp/llama-cpp.env --tests generation prompt concurrency embedding chat depth edit \
    --prompt-tokens 16000 --concurrency 1 4 8 --concurrent-prompt-tokens 8000 --depth 6400 32000 80000 --repeat 1 \
    --chat-n-predict 256 --mixed --server-config ../vllm-rtx-a4000/config-qwen3.8-27b-tp2.yaml --label "..."
# Stress test of the memory: a prompt of almost the full context, then concurrent long prompts with embeddings
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9931 --embedding-url http://localhost:9933 \
    --env-file ../llama-cpp/llama-cpp.env --tests prompt concurrency --prompt-tokens 255000 \
    --concurrency 4 8 --concurrent-prompt-tokens 30000 --mixed --repeat 1 --timeout 3600 \
    --server-config ../vllm-rtx-a4000/docker-compose.yml --label "..."
# PaperQA2 (from ../../phd-research; time each question)
PAPERQA_THINKING=low uv run paperqa ask "What sets the peak frequency of the sound-wave GW spectrum?"
# A configuration variant on a test server (port 9935); stop the production containers first
CACHE_VOLUME=vllm-rtx-a4000_vllm-cache GPUS=0,1 DOCKER_ARGS="--memory 40g \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" uv run -m agx_ai.benchmark.vllm.test_server \
    ghcr.io/agenttix/agx-ai/vllm:v0.35 /tmp/config-variant.yaml ../llama-cpp/llama-cpp.env
# The CPU image (no GPUs, see docker-compose.yml)
GPUS=none NAME=vllm-cpu DOCKER_ARGS="--cpus 16 -e VLLM_CPU_OMP_THREADS_BIND=nobind -e OMP_NUM_THREADS=16" \
    uv run -m agx_ai.benchmark.vllm.test_server vllm/vllm-openai-cpu:v0.35.0 ../vllm-rtx-a4000/config-embedding-cpu.yaml \
    ../llama-cpp/llama-cpp.env 9935
# Embedding retrieval test: export the chunks of a PaperQA2 index, write the questions once, then test each model
cd ../../phd-research && .venv/bin/python -c 'import glob, json, pickle, zlib, pathlib
for f in sorted(glob.glob("literature/index/pqa_index_*/docs/*")):
    d = pathlib.Path(f).read_bytes()
    try: d = zlib.decompress(d)
    except zlib.error: pass
    for t in pickle.loads(d).texts: print(json.dumps({"name": t.name, "text": t.text}))' > /tmp/chunks.jsonl
cd ../agx-ai/benchmark
uv run -m agx_ai.benchmark.embedding_retrieval_eval questions --chunks /tmp/chunks.jsonl --out /tmp/questions.jsonl --n 300 \
    --url http://localhost:9931 --env-file ../llama-cpp/llama-cpp.env --concurrency 8
uv run -m agx_ai.benchmark.embedding_retrieval_eval eval --chunks /tmp/chunks.jsonl --questions /tmp/questions.jsonl \
    --url http://localhost:9933 --env-file ../llama-cpp/llama-cpp.env --label "..."
```
