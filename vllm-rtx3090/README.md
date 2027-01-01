# vLLM on RTX 3090

vLLM on the RTX 3090 of agx-z2e, as an alternative to [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090) on the same GPU
and port (9931). Only one of them fits on the GPU at a time. There are three Docker Compose configurations:

- [`docker-compose.yml`](docker-compose.yml) (`docker compose up -d`): Qwen3.8-27B, Gemma 4 26B-A4B or Gemma 4 31B
  entirely on the GPU, with the tag `v0.36` of the image of [`../vllm`](../vllm) (`vllm/vllm-openai:v0.36.0`, CUDA 13.2,
  with [`../vllm/v0.36.patch`](../vllm/v0.36.patch); v0.35.0 until [2027-01-01](changelog.md#vllm-v0360-and-the-generic-image-2027-01-01)). The model is selected by commenting the config volume lines in or
  out.
- [`docker-compose.qwen4.yml`](docker-compose.qwen4.yml) (`COMPOSE_FILE=docker-compose.qwen4.yml uv run agx-ai start vllm-rtx3090` from the
  root of the repository): Qwen4-35B-A3B with the same image, optionally with the Radeon VII, see [`qwen4.md`](qwen4.md).
- [`../vllm-rtx3090-flash-next/docker-compose.yml`](../vllm-rtx3090-flash-next/docker-compose.yml) (`docker compose
  stop` here, then `docker compose up -d` there): Qwen3.8-Flash-Next with most of its experts in RAM, with a
  third-party vLLM runtime and its vision tower on the CPU for images and videos (see
  [Qwen3.8-Flash-Next](#qwen38-flash-next)).

For Qwen3.8-27B, [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md) (the HyperQwen image, with the
DFlash2 drafter) is faster for one to three users or agents on the same GPU and port: chat 136 vs 83 t/s, 128 / 110 /
80 t/s at 6.4k / 32k / 100k tokens of context, and 290 t/s when the model copies code, with 139264 tokens of context.
The configuration here stays the stock-vLLM alternative, and is faster for 4 concurrent agents.

All use the API key of the llama.cpp servers. Like the llama.cpp presets, each configuration keeps vLLM at ≤ 21 GiB of
VRAM (peaks 18954-21486 MiB with full-context prompts). The desktop used 2.7 GiB during these measurements, which
left 0.8-1.0 GiB free:

| Configuration | Model | KV cache | Context | Chat | Generation at 6.4k / 32k / 100k tokens | Prompt processing |
|---|---|---|---|---|---|---|
| [`config-qwen3.8-27b.yaml`](config-qwen3.8-27b.yaml) (default) | Qwen3.8-27B GPTQ int4, MTP 2, pth-flash-attn | int8 | 155648 | 81-86 t/s | 83 / 79 / 66 t/s, 60 t/s at 153k | 1210 t/s at 6.4k, 690 t/s at 153k |
| [`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml) | Gemma 4 26B-A4B QAT (Google's Q4_0, bit-exact), [embedding in RAM, int4 drafter, MTP 3](#gemma-4-with-vllm-v0350-2026-12-10) | int8 | 262144 | 350 t/s | 288 / 205 / 127 t/s, 98 t/s at 150k; code edits 402 t/s | 8560 t/s at 6.4k, 3680 t/s at 100k, 1920 t/s at 260.6k |
| [`config-gemma-4-31b-qat.yaml`](config-gemma-4-31b-qat.yaml) | Gemma 4 31B QAT (Google's w4a16), [embedding in RAM, int4 drafter, MTP 6](#gemma-4-with-vllm-v0350-2026-12-10) | int8 | 76800 | 114-135 t/s | 108 / 77 (at 36.5k) / 59 (at 58k) t/s; code edits 181 t/s | 1400 t/s at 6.4k, 1090 t/s at 36.5k, 840 t/s at 75.3k |
| [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next) | Qwen3.8-Flash-Next W4A16 (int8 dense layers) + FP8 n-gram table, MTP 3, experts in RAM, [135 experts per layer on the Radeon VII](../vllm-rtx3090-flash-next/changelog.md#radeon-vii-experts-2026-11-23) (needs the whole Radeon VII), [expert prefetch into the L3 cache and loader threads](../vllm-rtx3090-flash-next/changelog.md#cpu-kernel-and-prefetch-2026-11-24), [predicted by the next layer's router](../vllm-rtx3090-flash-next/changelog.md#pre-gating-prefetch-2026-11-24), int8 lm_head, the CPU pool with real-time priority, [the Radeon VII's experts in prefill too and re-ranked from their use](../vllm-rtx3090-flash-next/changelog.md#radeon-vii-in-prefill-and-automatic-re-ranking-2026-11-25), [2 requests at a time](../vllm-rtx3090-flash-next/changelog.md#2-parallel-requests-max_num_seqs2) (+13-20 % in total for two clients, measured with the RAM at its stock settings), [short and medium prompts split between the CPU and the streamed experts](../vllm-rtx3090-flash-next/changelog.md#split-prefill-and-int8-cpu-prefill-2026-12-02), [fewer launches on the RTX 3090 between the CPU's expert requests](../vllm-rtx3090-flash-next/changelog.md#decode-kernels-2026-12-09) (edits +2.5 %, 2026-12-09), RAM at DDR4-3466 (the speeds; at the stock DDR4-2666 on 2026-12-02: chat 58 t/s, edits 80 t/s); optionally [up to 1M tokens of context with the attention K/V in RAM and YaRN, or a routing bias toward the GPUs' experts (edits +35-81 %, some quality cost)](../vllm-rtx3090-flash-next/changelog.md#ideas-from-millie-runtime-kv-in-ram-yarn-and-a-routing-bias-2026-12-04) | int8 | 262144 (1000000 optionally) | 61.7 t/s | 74 / 71 / 74 t/s, 82 t/s in code edits | 2105-2380 t/s at 6.4k, 2640 t/s at 260k; the first token of 0.15-2.5k-token prompts after 0.55-1.5 s (2.1 s before 2026-12-02) |
| [`config-diffusiongemma-26b-a4b.yaml`](config-diffusiongemma-26b-a4b.yaml) | [DiffusionGemma](#diffusiongemma) 26B-A4B AWQ int4 (block diffusion), no MTP | int8 | 98304 | 281 t/s end to end | 194 / 148 t/s, 80 t/s at 64k (after the first 256-token block) | 2120 t/s at 6.4k, 1650 t/s at 64k |
| [`config-phai-a1-35b-1m.yaml`](config-phai-a1-35b-1m.yaml) | [Phai-A1-35B-1M](#phai-a1-35b-1m) (Qwen3.6-35B-A3B fine-tune) int4 experts + int8 dense layers, round-to-nearest, built locally; grafted MTP head, MTP 3, vision tower on the CPU | int8 | 98304 | 215-227 t/s | 226-231 / 228 t/s (36.5k), 186 t/s at 94k; edits 341-360 t/s | 8730 t/s at 6.4k, 4580 t/s at 97k |
| [`config-phai-a1-35b-1m-262k.yaml`](config-phai-a1-35b-1m-262k.yaml) | The same with [1.7 GiB of the experts in RAM](#262144-tokens-of-context-2026-11-22) | int8 | 262144 | 132 t/s | 136 / 142 t/s (36.5k), 133 t/s at 100k, 125 t/s at 200k; edits 212 t/s | 5590 t/s at 6.4k, 2060 t/s at 260k |

**Compared with llama.cpp on this GPU** ([`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#results-of-the-current-presets)):

- **Qwen3.8-27B: vLLM is better.** It fits 52 % more context (155648 vs 102400) and generates 65-155 % faster at
  every context length (chat 81-86 vs 49 t/s, 79 t/s at 32k vs 42 t/s at 36.5k, 66 vs 26 t/s at 100k), and processes
  long prompts about as fast (100k tokens: 812 vs 776 t/s). With
  [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md), even faster.
- **Gemma 4 26B-A4B: vLLM is better since 2026-12-10.** It fits the model's maximum of 262144 tokens (llama.cpp: 159744)
  and generates faster at every length (chat 350 vs 240 t/s, 6.4k: 288 vs 183 t/s, 32-36k: 205 vs 169 t/s, 100k: 127 vs
  121 t/s; llama.cpp's speeds are from 2026-09 to 2026-11).
- **Gemma 4 31B: vLLM is better since 2026-12-10.** It fits 1.27 times the context (76800 vs 60416), and measured on the same
  day generates 39-88 % faster (chat 114-135 vs 73 t/s, 108/92/77/59 vs 69/63/50/43 t/s at 6.4k/16k/36.5k/58k tokens of
  context, code edits 181 vs 96 t/s) and processes prompts 14-30 % faster (1403/1317/1087/925 vs 1076/1093/938/810 t/s). See
  [Gemma 4 with vLLM v0.35.0](#gemma-4-with-vllm-v0350-2026-12-10). llama.cpp also takes images.
- **DiffusionGemma: vLLM is much better.** It generates 2.7 times as fast in chat (281 vs 106 t/s end to end) and
  fits 6 times the context (98304 vs 16384), as llama.cpp's draft implementation keeps a full-size KV cache in all
  layers. llama.cpp processes 8k-token prompts faster (2470 vs 1750 t/s). See [DiffusionGemma](#diffusiongemma).
- **Qwen3.8-Flash-Next: vLLM is better, except for images.** Both fit the full 262144 tokens of context and generate
  ~27-32 t/s in chats, bound by the memory bandwidth of the CPU (vLLM: 52 t/s when copying code with MTP). vLLM stays at ~28 t/s up to 100k tokens of context
  (llama.cpp: 20 t/s at 100k), processes prompts 2.4-2.8 times as fast (1650-2090 vs 600-780 t/s) and supports
  videos (~35 s for 30 s of 1080p). llama.cpp processes images faster (3.2 s vs ~8 s for 1280x960, as vLLM's vision
  tower runs on the CPU), starts in 1.5 min instead of 7, and uses the stock image. See
  [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#qwen38-flash-next). These vLLM figures are from 2026-10;
  with the Radeon VII's experts and the CPU kernel changes of 2026-11-24, vLLM generates 53 t/s in chats and 65-67
  t/s up to 100k tokens of context.
- **Phai-A1-35B-1M: vLLM is faster, llama.cpp fits more context.** vLLM generates 17-23 % faster in chats (215-227
  vs 184 t/s), 46 % faster at 36.5k tokens of context (228 vs 156 t/s) and 37-56 % faster in code edits, and processes
  prompts 1.4-1.7 times as fast. llama.cpp fits 1.5 times the context (151552 vs 98304). Both run the vision encoder
  on the CPU. With 262144 tokens of context, both keep some experts in RAM, and vLLM is still faster: chat 132 vs 114
  t/s, 125 vs 66 t/s at 200k tokens, edits 212 vs 184 t/s, prompts 1.3-1.7 times as fast. See
  [Phai-A1-35B-1M](#phai-a1-35b-1m).
- **Inkling 2 Mini: vLLM is faster.** vLLM needs its own image ([`../vllm-inkling`](../vllm-inkling), the nightly with
  patches for sm_86 and int8 attention and LM head weights) and generates 2.5 times as fast with 98304 tokens of context
  (chat 129 vs 51 t/s; with the drafters, edits 336 vs 80 t/s with 57344 tokens), 1.9 times as fast with 131072 tokens
  (experts of 2 layers in RAM), and about as fast with 262144 tokens (48 t/s, experts of 9 layers in RAM), while
  llama.cpp fits 118784 tokens. See [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#inkling-2-mini).

The rest of this file has the measurements behind the settings. They were made on 2026-10-12 with the tools in
[`../agx_ai/benchmark`](../agx_ai/benchmark/README.md), on test servers ([`../agx_ai/benchmark/vllm/test_server.py`](../agx_ai/benchmark/vllm/test_server.py),
port 9933) with the production containers stopped. The results are in
[`../benchmark/results/agx-z2e-kubuntu.jsonl`](../benchmark/results/agx-z2e-kubuntu.jsonl) (labels starting with
"z2e vLLM"). VRAM figures are those of the vLLM processes (`nvidia-smi --query-compute-apps`), i.e. without the desktop.

## Hardware

| | |
|---|---|
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-38-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads, 8 CCXs of 4 cores; AVX2, no AVX-512) |
| RAM | 128 GB DDR4 in 4 channels (8 x 16 GB Kingston 9965745-002.A00G unbuffered DIMMs, ECC), 125.6 GiB visible to the OS; DDR4-2666 until 2026-11-24, overclocked to DDR4-3466 since (0 ECC errors) |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop (1.9-2.7 GiB of VRAM); driver 610.43.02 (CUDA 13.3), power limit 350 W (default), PCIe 4.0 x16 |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |
| Other GPUs | AMD Radeon VII ([`../vllm-radeon-vii`](../vllm-radeon-vii)), NVIDIA GeForce GTX TITAN (Kepler, unused) |

## Setup

```sh
# Image: ../vllm (built by ../.github/workflows/deploy-docker-vllm-v0.36.yml)
docker pull ghcr.io/agenttix/agx-ai/vllm:v0.36
# Qwen3.8-27B into the Hugging Face cache
uvx --from 'huggingface_hub[hf_xet]' hf download JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB --revision mtp-int8
# Gemma 4 26B-A4B: the bit-exact QAT checkpoint with the embedding in FP16 (~10 min on the CPU), the same as for
# ../vllm-radeon-vii
docker run --rm --memory 60g -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint repack_gemma4_qat.py ghcr.io/agenttix/agx-ai/vllm:v0.36 \
    --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-embed16-head4 --embed-bits 16 --lm-head-bits 4
# Gemma 4 31B: Google's compressed-tensors checkpoint (23 GB), then the lm_head in int4 (~2 min)
uvx --from 'huggingface_hub[hf_xet]' hf download google/gemma-4-31B-it-qat-w4a16-ct
docker run --rm --memory 60g -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint quantize_gemma4_ct_embedding.py ghcr.io/agenttix/agx-ai/vllm:v0.36 \
    --embed-bits 16 --lm-head-bits 4 --out /out/gemma-4-31B-it-qat-w4a16-ct-embed16-head4
# The MTP drafters of both in int4, with the lm_head's rows of the 28928 most frequent tokens
for m in 26B-A4B 31B; do
    docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
        -v "$PWD/../vllm":/v:ro --entrypoint quantize_gemma4_assistant.py ghcr.io/agenttix/agx-ai/vllm:v0.36 \
        --repo google/gemma-4-$m-it-qat-q4_0-unquantized-assistant --draft-vocab /v/gemma4_draft_vocab.txt:65536 \
        --out /out/gemma-4-$m-it-qat-q4_0-ct-assistant-v
done
# Qwen3.8-Flash-Next (129 GB) and its runtime
uvx --from 'huggingface_hub[hf_xet]' hf download albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE \
    --revision ef554143369a706525336f6b42a09094835dc077
docker pull ghcr.io/agenttix/agx-ai/vllm-flash-next:latest
# Stop llama.cpp on this GPU and start vLLM
docker compose -f ../llama-cpp-rtx3090/docker-compose.yml stop
docker compose up -d
# Or Qwen3.8-Flash-Next instead
docker compose stop && docker compose -f ../vllm-rtx3090-flash-next/docker-compose.yml up -d
```

The first start compiles kernels for a few minutes; later starts take 1.5-2 min (the caches are in the `vllm-cache`
volume). The Flash-Next runtime takes ~7 min to start, as it loads 125 GB and copies 56 GiB of experts into its RAM
arena.

## The Triton attention fix (in ../vllm/v0.34.patch)

On Ampere, vLLM supports quantized KV caches only with its Triton attention: FlashAttention 2 supports none, the
Triton backend's FP8 cache needs sm_89+, and FlashInfer's FP8 cache works but allows no full CUDA graphs with
speculative decoding. With Triton attention and MTP, the generation slowed down sharply with the context length
(Qwen3.8-27B: 58.6 t/s at 6.4k and 23.7 t/s at 32k tokens of context), as the kernel splits the KV cache over several
programs ("3D" kernel) only for single-token decoding, not for the 3-token verification batches of MTP. The
batches then ran with one program per KV head (4 for Qwen) over the whole context. The patch also uses the split
kernel for these batches, and larger query blocks for the prefill on sm_86 (see [`../vllm/README.md`](../vllm/README.md)):

| Test (t/s, prompt processing in parentheses) | Qwen3.8-27B unpatched | patched | Gemma 4 26B-A4B unpatched | patched |
|---|---|---|---|---|
| Generation at 6.4k tokens of context | 58.6 (1088) | 83.5 (1102) | 112.1 (4935) | 207.9 (5133) |
| Generation at 32k | 23.7 (725) | 64.0 (714) | 43.3 (2939) | 127.2 (3012) |
| Generation at 100k | | | 16.7 (1398) | 84.1 (1399) |
| Prompt of 32k / 96k tokens | 743 / 395 | 890 / 582 | 3044 / - | 3130 / - |

The long-context retrieval answers of [`../agx_ai/benchmark/quality_http.py`](../agx_ai/benchmark/quality_http.py)
are the same with and without the patch (Qwen: 88/88 identical at 17k and 61k tokens; Gemma: 43/44 identical, same
score). Before the patch, FlashInfer with an FP8 cache was the fastest option at long contexts (Qwen: 55 t/s at 32k),
but 37 % slower in chats (51.5 vs 81 t/s) because of the piecewise CUDA graphs.

Until the image of [`../vllm`](../vllm) is rebuilt by the workflow, the measurements were made with a local build of it.

## Qwen3.8-27B

[`JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB`](https://huggingface.co/JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB)
(`mtp-int8` revision): GPTQ int4 (group size 128), int4 embedding and lm_head, MTP head in int8; 13.5 GiB on the GPU
with the MTP head, without the vision tower. The other int4 checkpoints keep the embedding and the lm_head in BF16
(2.4 GiB each), which would cost ~100k tokens of context here.

| Variant (all with MTP 2) | Context | Chat | Gen. 6.4k | Gen. 32k | Prompt 32k / 96-145k | Peak VRAM |
|---|---|---|---|---|---|---|
| Triton, int8 KV, unpatched | 98304 | 81.0 | 58.6 | 23.7 | - / 399 (96k) | 19196 MiB |
| FlashInfer, FP8 KV, unpatched | 98304 | 51.5 | 54.0 | 55.0 | - / 807 (96k) | 19886 MiB |
| FlashAttention 2, BF16 KV, unpatched | 49152 | 85.0 | 60.7 | 30.1 | - | 19116 MiB |
| Triton, int8 KV, patched (until 2026-10-26) | 147456 | 76.5-86.3 | 83.4 | 68.3-68.6 | 934 / 450 (145k) | 20976 MiB |
| The same with MTP 3 | 147456 | 88.0 | 83.4 | 71.1 | 919 / - | 21036 MiB |
| The same with 4096-token prefill chunks | 139264 | 81.9 | 84.9 | 64.0 | 926 / - | 20938 MiB |
| **pth-flash-attn, int8 KV, FP16 recurrent state (current, 2026-10-26)** | 155648 | 82.8 | 83.4 | 79.4 | 1054 / 693 (153k) | 21036 MiB |

On 2026-10-26, the attention moved to the pth-flash-attn kernel of [`../vllm`](../vllm/README.md) (`attention-backend:
CUSTOM`, also for the MTP drafter), and the recurrent state to FP16, both from
[HyperQwen](../vllm-rtx3090-hyperqwen/changelog.md#combining-the-optimizations). Measured that day with the same tests
(the Triton row again for comparison: chat 86.3, 79.6 / 66.7 / 40.5 t/s at 6.4k / 32k / 100k): 83.4 / 79.4 / 66.3 t/s,
prompt processing 1209 / 1054 / 812 instead of 1143 / 867 / 544 t/s. The FP16 state gives 6.5 % more tokens in the
same KV cache (168848 instead of 158480), with no measurable effect on the speed. The notes below are from 2026-10-12
with the Triton attention.

Checked on 2026-10-26 with the current settings:

- **MTP 3 instead of 2** (with CUDA graphs for up to 16 tokens): only edits are faster (125.6 / 119.3 instead of
  112.2 / 102.9 t/s, short / after 32k tokens), everything else slower: chat 76.7 instead of 82.8 t/s, 77.9 / 72.6 /
  61.3 instead of 83.4 / 79.4 / 66.3 t/s at 6.4k / 32k / 100k tokens of context, prompt processing 1038 / 909 / 699
  instead of 1209 / 1054 / 812 t/s. MTP 2 stays.
- **The CPU KV offloading** of 16 GiB is large enough: a 25030-token conversation that two 100k-token prompts had
  evicted from the GPU came back in 1.7 s instead of 25.0 s, with the same greedy answer
  ([`../agx_ai/benchmark/vllm/prefix_return.py`](../agx_ai/benchmark/vllm/prefix_return.py)). This image stores ~36 KB per token
  (8.1 GB for the 225k tokens of the test), much less than HyperQwen's ~100 KB with its recurrent-state snapshots
  (see [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md#cpu-kv-offloading)), so 16 GiB holds ~470k
  tokens.

- The context was the maximum for the 21 GiB: the KV cache of 6.4 GB holds 158480 tokens (~40 KiB per token including the
  recurrent states), and vLLM needs 1.05-1.07 times the context. 163840 tokens (6.9 GB) ran out of memory on the
  first request with the desktop using 2.7 GiB.
- MTP 3 was 2-4 % faster than MTP 2 (within the run-to-run variation of 76-86 t/s in chat) and leaves less context.
- At 100k tokens of context: 44.6 t/s (553 t/s prompt processing); llama.cpp: 25.9 t/s (776 t/s).
- **CPU KV offloading** (16 GiB of pinned RAM, `kv-offloading-backend: native`) takes no GPU memory and does not slow
  down generation. A 25k-token conversation that was evicted from the GPU by a 140k-token prompt came back in 4.0 s
  instead of 25.8 s.

### External draft model: Qwen3.5-4B-Qwen3.8-27B-Draft (2026-11-23)

[`nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`](https://huggingface.co/nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft) is a complete
4.2B Qwen3.5 model (`Qwen3_5ForCausalLM`, 24 Gated DeltaNet and 8 attention layers, 8.4 GB in BF16) trained to
propose tokens for Qwen3.8-27B; NVIDIA reports 5.58 accepted tokens per step at 16 drafts vs 3.81 for the MTP head.
**It does not work with vLLM v0.33.0, so there is no configuration for it here.** Tried with an int4 version of the
draft ([`../agx_ai/vllm/quantize/qwen35_dense_w4a16.py`](../agx_ai/vllm/quantize/qwen35_dense_w4a16.py): round-to-nearest int4
projections, BF16 tied embedding, 3.1 GB) next to the int4 target of
[`config-qwen3.8-27b.yaml`](config-qwen3.8-27b.yaml), `speculative-config: {"method": "draft_model", "model":
"/models/Qwen3.5-4B-Qwen3.8-27B-Draft-W4A16", "num_speculative_tokens": 4}`, 32768 tokens of context:

- vLLM turns every Qwen3.5 draft config (`qwen3_5_text` included) into an MTP head (`Qwen3_5MultiTokenPredictor`)
  and fails with `There is no module or parameter named 'embed_tokens.weight'`. Skipping that rewrite for a
  `Qwen3_5ForCausalLM` checkpoint in `SpeculativeConfig.hf_config_override` (`vllm/config/speculative.py`) makes it
  load (19.4 GiB of VRAM at 32k tokens).
- The draft model speculator of the default (v2) model runner (`StandaloneARSpeculator`) does not keep the recurrent
  state of a hybrid draft model: the draft acceptance fell from 12.5 % in chat to 1-2 % with 6.4-16k tokens of
  context, and generation to 10-15 t/s (83 t/s with MTP). The draft model itself is fine: served alone, the int4
  version answers coherently.
- The v1 model runner (`VLLM_USE_V2_MODEL_RUNNER=0`) refuses it: `Speculative Decoding with draft models or parallel
  drafting does not support M-RoPE yet`.

The fix of the first point is not in [`../vllm/v0.34.patch`](../vllm/v0.34.patch), as it does not make the draft
usable. On this GPU, the draft would also have to beat the MTP head and the DFlash2 drafter of
[`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen) (136 t/s in chat), which cost the target almost nothing,
while the 4B draft costs ~20 % of a target step per drafted token (see
[`../llama-cpp-draft`](../llama-cpp-draft/README.md), where it works but is slower than MTP).

## Gemma 4 with vLLM v0.35.0 (2026-12-10)

Both Gemma configurations were limited by VRAM: the 31B model fit 40960 tokens without its MTP drafter, with an int4 KV
cache, and llama.cpp was twice as fast. With the image tag `v0.35` (vLLM v0.35.0 with
[`../vllm/v0.35.patch`](../vllm/v0.35.patch)), both are faster than llama.cpp and fit more context. All numbers are from
the same GPU at 84-88 °C, where it is limited by its temperature and power (~1450 MHz).

**31B.** Generation in t/s, prompt processing in parentheses:

| | Before (v0.33, int4 KV, no MTP) | v0.35, MTP 4, BF16 drafter | + int4 drafter | + reduced vocabulary | + MTP 6 | **final: tuned attention, more context** | llama.cpp b12242, same day |
|---|---|---|---|---|---|---|---|
| Context | 40960 | 61440 | 61440 | 61440 | 61440 | **76800** | 60416 |
| Chat | 36 | 111 | 119 | 124 | 129 | **114-135** | 73 |
| 6.4k tokens | 32 (775) | 98 (1279) | 105 (1238) | 102 (1288) | 106 (1253) | **108 (1403)** | 69 (1076) |
| 16k | 28 | 84 (1076) | - | - | - | **92 (1317)** | 63 (1093) |
| 36.5k | 24 | 76 (782) | 74 (774) | 76 (783) | 79 (776) | **77 (1087)** | 50 (938) |
| 58k | - | - | - | - | - | **59 (925)** | 43 (810) |
| Code edit | - | 123 | 140 | 145-154 | 181 | **181** | 96 |
| Peak VRAM | 20988 MiB | 21686 MiB | 21042 MiB | 20882 MiB | 20884 MiB | **21486 MiB** | 21540 MiB |

What freed the VRAM:

- **The KV cache of the global layers** was padded to the page size of the sliding-window layers, i.e. stored at twice its
  size. The patch doubles their block size first and pads only the remaining 0.8 %. An int8 cache of 61440 tokens then takes
  less than the int4 cache of 40960 tokens did for its context.
- **The embedding in pinned RAM** (`cpu-offload-params: [embed_tokens]`): 0.75 GiB of VRAM, and it can stay unquantized.
  The GPU reads only the rows of the current tokens over PCIe.
- **The drafter in int4** ([`quantize/gemma4_assistant.py`](../agx_ai/vllm/quantize/gemma4_assistant.py)): its weights were
  trained for Q4_0, so it drafts as well as in BF16 (acceptance 57 % with both), with 252 instead of 896 MiB.
- **An lm_head for 28928 of 262144 tokens** (those that occurred in the model's own answers and in source code,
  [`../vllm/gemma4_draft_vocab.txt`](../vllm/gemma4_draft_vocab.txt)): 124 MiB, acceptance 56 %. The target verifies each
  draft, so this does not change the output.

With drafts this cheap, more of them pay off (61440 tokens of context; chats vary by ±10 % from run to run):

| Drafted tokens | Chat | 6.4k | 36.5k | Code edit |
|---|---|---|---|---|
| 3 (BF16 drafter) | 100 | 92 | 73 | 106 |
| 4 | 124 | 102 | 76 | 145 |
| 5 | 124 | 102 | 82 | 151 |
| **6** | 129 | 106 | 79 | **181** |

**Attention in prefill.** The launch parameters of Triton's kernel for sm_86 were tuned only for Qwen (head size 256, 6 query
heads per KV head). For a 512-token chunk at 32k tokens of context, the 31B model's global layers (head size 512) now take 26
instead of 50 ms (64 query rows, tiles of 64 keys, 8 warps, 1 stage), and the sliding-window layers 0.54 instead of 1.02 ms
(32 rows, tiles of 32 keys, 4 warps, 1 stage): +40 % prompt processing at 36.5k. Not faster: the CUDA-core attention of the
image (`VLLM_CUDA_CORE_ATTN=1` with `dtype: float16`: prompts 2-7 % slower) and chunks of 1024 tokens (+0-3 % for 0.5 GB).

**26B-A4B** gets the same changes, and with them the model's full 262144 tokens of context:

| | Before (v0.33, ctx 163840, MTP 2) | **v0.35, ctx 262144, MTP 3** |
|---|---|---|
| Chat | 255 | **350** |
| 6.4k tokens | 196 (5030) | **288 (8560)** |
| 32k | 130 | **205 (6330)** |
| 100k | 84 | **127 (3680)** |
| 150k | 70 (1004) | **98 (2840)** |
| Code edit | - | **402** |
| Full context | (1020 at 153k) | **(1920 at 260.6k)** |
| Peak VRAM | 20860 MiB | **18954 MiB** |

Conversations that return after others continue from the 16 GiB of pinned RAM in 0.6-1.4 s (three of 30000 tokens each with
31B, two of 67000 with 26B-A4B), with the right answers about facts in them.

**Other models on v0.35.0:** Qwen3.8-27B (`config-qwen3.8-27b.yaml`, unchanged): chat 89 (81-86 before), 86 / 75 t/s at 6.4k /
32k (83 / 79), prompts 1666 / 1542 t/s, peak 20676 MiB. DiffusionGemma and Phai-A1-35B-1M were not tested with v0.35.0 (their
checkpoints are not on this computer at the moment); if they fail, use the tag `latest` (v0.34.0).

Not done: a faster attention in decoding for long contexts (the 31B model's 10 global layers still cost ~1.3 ms each per
step at 36.5k tokens, ~8 times the time to read their cache), and the vision tower on the CPU (`GEMMA4_VISION_DEVICE=cpu`).

## The engine's sleeping wait (2026-12-11)

`v0.35.patch` has a fix for an engine that kept a CPU core busy while it waited for the GPU (PyTorch 2.14.0 ignores
`torch.Event(blocking=True)` on CUDA). With Qwen3.8-27B, the engine takes 14 instead of 101 % of a core while generating. Quick
comparison of the images without and with it, back to back (t/s):

| Model | Wait | Chat | Code context of 32k | Edits | Prompt of 32k | Peak VRAM |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | busy | 91.3 | 91.0 | 126.3 | 1641 | 20676 MiB |
| | sleeping | 91.4 | 91.1 | 123.3 | 1648 | 20674 MiB |
| Gemma 4 26B-A4B | busy | 359.7 | 200.7 | 416.0 | 6639 | 18954 MiB |
| | sleeping | 363.2 | 217.7 | 415.8 | 6672 | 18954 MiB |
| Gemma 4 31B | busy | 136.5 | 80.3 | 212.7 | 1159 | 21484 MiB |
| | sleeping | 136.4 | 80.2 | 212.1 | 1156 | 21484 MiB |

The output is the same (Qwen3.8-27B and Gemma 4 31B bit-identical; Gemma 4 26B-A4B changes one answer of 44 between runs).
DiffusionGemma and Phai-A1-35B-1M were not tested, as their checkpoints are not on the computer.

## Gemma 4 26B-A4B (2026-10-12)

The bit-exact checkpoint of [`../vllm-radeon-vii`](../vllm-radeon-vii/README.md#checkpoints-2026-10-09) (all linear
weights from Google's Q4_0 GGUF), with Google's QAT MTP drafter. The 24 GB leave room for a better embedding than
on the 16 GB GPUs:

| Embedding / lm_head | On the GPU with the drafter | KV cache | Context | Chat | Gen. 32k | Gen. 100k |
|---|---|---|---|---|---|---|
| fp16 / int8 | 16.09 GiB | 2.8 GB, 108455 tokens | 106496 | 263.5 | 134.0 | 83.8 |
| **int8 / int8 (current)** | 15.41 GiB | 4.2 GB, 173323 tokens | 163840 | 255.0 | 130.2 | 84.0 |

The int8 embedding (round-to-nearest, group size 128) of
[`../agx_ai/vllm/quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py) is practically lossless and gives
~55k more tokens of context. With the int4 embedding and lm_head of the 16 GB GPUs, the context could be ~12k tokens
larger. At 150k tokens of context: 69.9 t/s (1004 t/s prompt processing); llama.cpp at 163k: 103.5 t/s (2008 t/s). With
the CPU KV offloading of the configuration (16 GiB, as for Qwen), the peak with a 16k-token context was 20938 MiB (31B:
20948 MiB).

## Gemma 4 31B (2026-10-12)

[`google/gemma-4-31B-it-qat-w4a16-ct`](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct) has the linear weights
in int4 (group size 32) but the embedding and the lm_head in BF16 (2.6 GiB each), 20.6 GiB on the GPU.
[`../agx_ai/vllm/quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py) quantizes both to int4 (with an
int8 lm_head, the model ran out of memory while loading): 16.9 GiB on the GPU. That leaves ~3 GB for everything else,
and vLLM needs much more KV cache for this model than llama.cpp: it reserves the sliding window and a prefill chunk for
each of the 50 sliding-window layers, and pads the KV cache of the 10 global layers (4 KV heads of 512) to the page size
of the sliding-window layers (16 KV heads of 256).

| Variant | KV cache | Context | Chat | Gen. 6.4k | Gen. 16k | Gen. 36.5k | Peak VRAM |
|---|---|---|---|---|---|---|---|
| int8 KV, no MTP | 2.3 GB | 12176 at most | (not benchmarked) | | | | |
| **int4 KV, no MTP (current)** | 2.9 GB | 40960 | 35.6 | 32.1 | 27.6 | 23.8 | 20988 MiB |
| int4 KV, MTP 2 | 1.3 GB | 8192 | 74.8 | 45.8 | | | 20782 MiB |
| llama.cpp: q8_0 KV, MTP | | 61440 | 76.9 | 72.7 | 68.1 | 55.8 | |

- `hf-overrides` limits `max_position_embeddings` to the context: the rotary embedding caches are otherwise
  allocated for 262144 positions (0.375 GiB).
- The int4 KV cache retrieves as well as int8: at 9k tokens of context, 43/44 correct with both; at 21k (int4 only),
  42/44.
- With MTP, the drafter (0.9 GB) leaves room for only 8192 tokens of context; this variant is commented out in the
  configuration.

## Qwen3.8-Flash-Next

Qwen3.8-Flash-Next is a 125B MoE (512 experts, 10 active, 6B active parameters) with a 51B-parameter n-gram embedding
table and a hybrid attention (Gated DeltaNet and Qwen Sparse Attention). Stock vLLM 0.31 supports it, but only with
the whole model on GPUs: its CPU offloading (`cpu-offload-gb`) copies the offloaded weights to the GPU for every step,
and `VLLM_PLE_CPU_OFFLOAD` keeps the n-gram table pinned in RAM in BF16 (102 GB) or FP8 (51 GB), which does not fit
next to the 60+ GB of int4 experts. The vLLM CPU backend would need the whole model in RAM too (and AVX-512 for its
fast paths).

[`DominikBucko/qwen38-flash-next-3090`](https://github.com/DominikBucko/qwen38-flash-next-3090) is a vLLM build for
exactly this case (one RTX 3090 and 64 GB of RAM): the GPU keeps the dense weights and the most used ("hot") experts,
an AVX2 thread pool computes the other ("cold") experts from RAM during decode while the GPU computes a share of them
over PCIe, and prefill streams all experts through the GPU. The n-gram table (FP8) is read in place from the
checkpoint. It uses [`albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE`](https://huggingface.co/albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE)
(Intel's AutoRound W4A16 experts and an FP8 n-gram table, 125 GB). With 68 GiB for the container (71 GiB since images and videos run on the CPU), all 23808 cold
experts fit in its RAM arena (56 GiB). The compose file uses [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next/README.md):
the author's [v0.1.0 release image](https://github.com/DominikBucko/qwen38-flash-next-3090/releases/tag/v0.1.0)
(the later commits of the repository, up to `10b24c2` of 2026-10-11, change only documentation) with image and video
input, the vision tower running on the CPU so that it takes no VRAM and does not slow down text. A 1280x960 image takes
~8 s until the first token, a 30-s video ~35 s (~6000 tokens). With the vision tower on the GPU, the first image ran
out of GPU memory. None of the fixes of
[`../vllm/v0.34.patch`](../vllm/v0.34.patch) would help this model: its sparse attention has its own split-K kernels, it
does not use the Qwen3.5/3.8 model code, and its decode is bound by the CPU. The settings are in the `environment` of
the service in [`../vllm-rtx3090-flash-next/docker-compose.yml`](../vllm-rtx3090-flash-next/docker-compose.yml).

| Settings | Chat | Gen. 6.4k | Gen. 32k | CPU / GPU time per decode step | Peak VRAM |
|---|---|---|---|---|---|
| 16 hot experts per layer, GPU share 0.22 (default) | 26.9 | 27.6 | 26.8 | | 20330 MiB |
| **20 hot experts, GPU share 0.3 (current)** | 27.9 | 28.2 | 28.0 | 55 / 16 ms | 20724 MiB |
| 20 hot experts, GPU share 0.5 (capped at 8 experts per layer) | 29.0 | 27.9 | 27.0 | 55 / 16 ms | 20724 MiB |
| 20 hot experts, GPU share 0.5 with up to 16 experts per layer, 28 CPU threads | 24.3 | 23.7 | 24.7 | 48 / 33 ms | 20724 MiB |

- **Decode is bound by the CPU's memory bandwidth.** The runtime's defaults (32 hot experts, 23.4 GB) do not fit in
  21 GB; each hot expert per layer costs 116 MiB of VRAM. Per decode step (4 tokens with MTP 3), the CPU computes
  ~800 cold experts (1.9 GB of weights) in ~55 ms, ~35 GB/s from the 4 channels of DDR4-2666, while the GPU needs only
  ~16 ms. The runtime's author measured 43-51 t/s on a Threadripper PRO with 8 memory channels. More GPU share
  (PCIe reads) or more CPU threads (which then compete with the serving processes) made it slower.
- MTP with 3 drafted tokens accepts ~2 tokens per step with the server's sampling (temperature 1.0); MTP 2 does not
  start, as its prefix-cache block size (3184 tokens) conflicts with the runtime's check of the retention interval
  (a multiple of 3200).
- **Prefill** streams all experts through the GPU in 8192-token chunks: 1650-2060 t/s, without slowing down with the
  context (Qwen Sparse Attention).
- The runtime serves one request at a time (others queue). It takes ~7 min to start:
  it loads the 125 GB checkpoint and copies the cold experts into a RAM arena with transparent huge pages (only 23.6 of
  56 GiB got huge pages, as the RAM was fragmented after days of uptime).
- The runtime's serve script had no option for `gpu-memory-utilization`, whose default (0.92) fails vLLM's startup
  check next to the desktop; [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next/README.md) adds it (0.8).

Since 2026-11-23, the Radeon VII computes a share of the cold experts during decode, and the experts are ranked by
their measured use: chat 42.7 t/s, 55.8 / 55.2 / 52.4 t/s at 6.4k / 32k / 100k tokens of context, code edits 59.5
t/s (+32 %, +64-69 %, +14 %). See [`../vllm-rtx3090-flash-next/README.md`](../vllm-rtx3090-flash-next/changelog.md#radeon-vii-experts-2026-11-23).
Since 2026-11-24, a faster int8 kernel, a prefetch of the next layer's likely experts into the L3 cache, loader
threads, a faster sampler and an int8 lm_head: chat 52.8 t/s, 65.5 / 65.4 / 67.3 t/s, edits 68.2 / 68.2 t/s (+24 %,
+17-28 %, +15 %); see [CPU kernel and prefetch](../vllm-rtx3090-flash-next/changelog.md#cpu-kernel-and-prefetch-2026-11-24).
Since later that day, the CPU pool's threads run with the real-time policy SCHED_FIFO, so other programs give way
to them: with 64 busy threads of other programs, 46 / 63-65 t/s in chats and edits instead of 20 / 27, and the same
speed as before without them; see
[GPU kernels, the Radeon VII and CPU isolation](../vllm-rtx3090-flash-next/changelog.md#gpu-kernels-the-radeon-vii-and-cpu-isolation-2026-11-24).
And the prefetch predicted by the next layer's router: chat 54.3 t/s, 67.9 / 69.4 / 69.4 t/s, edits 69.8 / 70.5 t/s
(+3 %, +3-6 %, +2-3 %); see [Pre-gating prefetch](../vllm-rtx3090-flash-next/changelog.md#pre-gating-prefetch-2026-11-24).
The measurements below are from before.

### Context size (2026-10-13)

With the runtime's defaults, vLLM fitted 135168 tokens of context and llama.cpp the full 262144, although vLLM's int8
KV cache needs less per token. What takes the 21 GiB (llama.cpp's weights estimated from its per-tensor types):

| | vLLM (runtime defaults, 20 hot experts) | llama.cpp ([preset](../llama-cpp-rtx3090/preset-qwen3.8-flash-next.ini)) |
|---|---|---|
| Dense weights (Gated DeltaNet, attention, shared experts, lm_head, hyper-connections, routers) | 7.97 GiB in BF16 | ~3.7 GiB in 4-6-bit types (Q4_K-Q6_K, IQ4) |
| Token embedding | 1.18 GiB in BF16 on the GPU | IQ4_XS in RAM |
| Routed experts on the GPU | 20 per layer, 2.27 GiB | 6 of 48 layers, ~6.5 GiB |
| MTP module | 1.65 GiB, and its attention layer makes the KV cache ~1.5 times as large per token | none (not in llama.cpp yet) |
| KV cache | 3.05 GB for 141504 tokens (~21.5 KB per token with MTP, ~14.5 KB without) | 7.2 GiB for 262144 tokens (~29 KiB per token, q8_0) |
| Vision encoder | 0 (on the CPU) | ~1 GiB |
| Activations and buffers | ~1.8 GiB above the idle level during prefill (8192-token chunks, expert streaming) | ~2.4 GiB (ubatch 2048) |

The main difference is the precision of the dense weights: the checkpoint has everything but the routed experts and
the n-gram table in BF16 (9.15 GiB, ~5.4 GiB more than llama.cpp's quantization), and the MTP module. Quantizing the
dense weights to int8 like [`../vllm-rtx3070`](../vllm-rtx3070/README.md#qwen38-flash-next) would save ~3.3 GiB, but it
needs a re-quantized 65 GB checkpoint and int8 support in the runtime's custom kernels. Not needed here, as the two
cheaper steps were enough:

- **The token embedding in pinned RAM** (`QWEN38_EMBED_UVA=1`, an option of the runtime): the GPU reads the rows of
  the prompt's tokens over PCIe. -1.18 GiB of VRAM, no measurable effect on the speed.
- **Fewer hot experts**: decode is bound by the CPU's memory bandwidth, so 14 instead of 20 hot experts per layer
  (-0.68 GiB) cost no measurable speed either.

| Variant (all with the token embedding in RAM) | Context | KV cache | Chat | Gen. 6.4k / 32k / 100k | Prompt 260k | Peak VRAM |
|---|---|---|---|---|---|---|
| Before: embedding on the GPU, MTP 3, 20 hot experts | 135168 | 3.05 GB | 27.5 | 28.1 / 27.4 (36.5k) / 28.7 | 2058 t/s (133k) | 20804 MiB |
| MTP 3, 20 hot experts | 135168 | 3.05 GB | 27.1 | 28.0 / 29.1 / - | - | 19684 MiB |
| No MTP, 20 hot experts | 135168 | 3.05 GB (209941 tokens) | 25.5 | 25.5 / 25.4 / - | - | 17360 MiB |
| No MTP, 40 hot experts | 262144 | 4.05 GB | out of GPU memory on the first request (idle 19758 MiB) | | | |
| No MTP, 36 hot experts | 262144 | 3.85 GB (278812 tokens) | 25.8 | 26.3 / 25.8 / 26.4 | 2177 t/s | 20858 MiB |
| MTP 3, 7 hot experts | 262144 | 5.95 GB (333406 tokens) | 26.0 | 26.3 / 26.5 / 28.2 | 2046 t/s | 20816 MiB |
| **MTP 3, 14 hot experts (current)** | 262144 | 5.15 GB (287594 tokens) | 26.5 | 26.6 / 28.3 / 28.4 | 2087 t/s | 20876 MiB |

- Without MTP, decode is ~8 % slower at the same context; its KV cache is a third smaller, so more experts fit on the
  GPU, but that does not make up for it.
- The peak is ~1.8 GiB above the idle level after loading (prefill buffers), so the idle level has to stay below
  ~19.1 GiB.
- The runtime needs a KV cache of ~1.05 times the context. With MTP, the cache costs ~15 KB per additional token
  (5.95 GB held 333406 tokens), less than the ~21.5 KB per token of the smaller cache suggested.

### CPU pool threads (2026-10-26)

With `QWEN38_CPU_EXPERTS_STATS=64`, the runtime logs the decode step times. With the settings of 2026-10-14, a step
(4 tokens with MTP 3) took 63 ms of CPU time for ~920 cold experts (~37 GB/s from the RAM), 20 ms of GPU time and a
6.5 ms tail, one after the other: the GPU waits for the CPU's result in every layer. Each layer has only ~19 cold
experts, one work item each, so the 24 threads of the pool are not all busy, but the pool is bound by the memory
bandwidth anyway: splitting each expert into 5 slices of 128 columns (`QWEN38_CPU_EXPERTS_SLICES`) made it slower.
Fewer threads leave more cores to the serving processes that drive the GPU:

| CPU pool (`QWEN38_CPU_EXPERTS_CPUS`) | Chat | Gen. 6.4k | Edit (copy) | CPU / GPU / tail per step |
|---|---|---|---|---|
| 24 threads, 3 per 4-core CCX (the runtime's default) | 25.6 | 27.4 | 39.9 | 63 / 20 / 6.5 ms |
| 48 threads, the same cores with SMT | 21.6 | 22.7 | 37.8 | 77 / 18 / 6.2 ms |
| 24 threads with 5 slices per expert | 25.2 | 25.2 | 39.7 | 71 / 16 / 5.6 ms |
| **16 threads, 2 per CCX (the best with FP32)** | 28.0 | 30.0 | 46.0 | 59 / 16 / 5.6 ms |
| 16 threads, GPU share 0.45 | 27.2 | 27.6 | 46.2 | 59 / 17 / 5.6 ms |
| 16 threads, prefetch distance 16 instead of 6 rows (`PF_ROWS` of the kernel) | 27.7 | 27.7 | 45.7 | 62 / 16 / 5.6 ms |
| 8 threads, 1 per CCX | 25.4 | 26.5 | 42.5 | 66 / 16 / 5.6 ms |

One run of each test (the chat test varies by ~±10 %, the depth test by ~±5 %; the edit test, a file copied with
one change at a draft acceptance of 98 %, by ~1 %). With 16 threads and `--repeat 2`: chat 28.7 t/s,
27.0 / 27.6 / 26.2 t/s at 6.4k / 32k / 100k tokens of context, 45.9 / 45.6 t/s in edits (short / after 32k tokens),
prompt processing 1690 / 1986 / 1984 t/s, peak 20896 MiB. So +15 % in code edits and +12 % in chats; at long contexts,
the difference is within the noise.

Not applicable here (checked on 2026-10-26):

- **HyperQwen's optimizations** (see [`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md)) are for the
  Qwen3.5/3.8 model code with full attention: the pth-flash-attn kernel needs causal attention with head size 256
  (Flash-Next has Qwen Sparse Attention with its own kernels), DFlash2 and its lookup drafting need a DFlash2 drafter,
  which does not exist for Flash-Next, and HyperQwen's image has no Flash-Next support. The FP16 recurrent state would
  only save VRAM (one sequence), and more hot experts on the GPU made little difference (see above).
- **Stock vLLM** ([`../vllm`](../vllm)'s image, as in [`../vllm-rtx3070`](../vllm-rtx3070/README.md#qwen38-flash-next))
  reads the cold experts over PCIe (~25 GB/s, ~2.4 GB per decode step with MTP 3) instead of computing them on the
  CPU, which reads ~41 GB/s. In this runtime, a larger GPU share (more PCIe reads) did not help either, as both read the
  same RAM.

### CPU expert kernel (2026-10-26)

The RAM of this machine reads 71-72 GB/s with 8-16 threads (28 GB/s with one), but the CPU pool reached only ~41 GB/s:
one thread computed an expert at only ~8 GB/s (11 GB/s from the cache), as the runtime's AVX2 kernel converts each
int4 weight to FP32 for an FMA, and one thread zeroed and summed the output buffers of all threads in every layer.
[`../vllm-rtx3090-flash-next/cpu-moe.patch`](../vllm-rtx3090-flash-next/README.md) adds int8 and int16 activations
(summed exactly in int32 with `vpmaddubsw`/`vpmaddwd`) and removes that overhead. Developed with the offline
benchmark of [`../vllm-rtx3090-flash-next/cpu_moe_bench`](../vllm-rtx3090-flash-next/README.md#offline-benchmark-of-the-cpu-expert-kernel),
which has the kernel measurements; in the server (one run each, MTP 3):

| CPU experts | Chat | Gen. 6.4k | Edit (copy) | CPU / GPU / tail per step |
|---|---|---|---|---|
| FP32, 16 threads (above) | 28.0 | 30.0 | 46.0 | 59 / 16 / 5.6 ms |
| INT16 activations, 16 threads | 29.7 | 27.5 | 48.3 | 55 / 18 / 5.7 ms |
| INT8 activations, 8 threads | 29.1 | 30.5 | 50.1 | 53 / 17 / 5.6 ms |
| INT8, 8 threads, 28 instead of 14 hot experts (163840 tokens of context) | 31.8 | 30.0 | 51.0 | 50 / 17 / 5.6 ms |
| INT8, 8 threads, int8 dense layers | 30.1 | 31.1 | 51.7 | 53 / 14 / 5.5 ms |
| INT8, 8 threads, int8 dense layers, 36 hot experts | 33.1 | 34.9 | 53.2 | 48 / 15 / 5.6 ms |
| INT8, 8 threads, int8 dense layers, 32 hot experts (peak 21876 MiB: too much) | 34.2 | 32.8 | 52.7 | 50 / 15 / 5.6 ms |
| **INT8, 8 threads, int8 dense layers, 24 hot experts (current)** | 31.2 | 32.9 | 52.3 | 51 / 14 / 5.6 ms |

- **Integer activations**: INT8 with 8 threads is the fastest, and leaves the most cores to the serving processes.
  Its relative error per expert is ~1 % (FP32: 1e-7; INT16: 6e-5). The quality test (retrieval at 8k and 32k tokens
  of context without MTP, 88 questions, with the token probabilities of all answer tokens) shows no difference: INT16,
  which is practically exact, measures the noise floor of the GPU's non-deterministic sums.

  | Run (no MTP) | Correct | Same answers as FP32 | Mean KL divergence | Top-token flips |
  |---|---|---|---|---|
  | FP32 CPU experts (reference) | 83/88 | | | |
  | INT16 activations | 82/88 | 86/88 | 0.0027 | 2 of 575 |
  | INT8 activations | 82/88 | 85/88 | 0.0026 | 3 of 570 |
  | INT8 activations, int8 dense layers, 24 hot experts (current) | 83/88 | 85/88 | 0.0018 | 3 of 570 |

- **More hot experts** pay off little on their own: 28 instead of 14 per layer cut the cold experts per step by
  6 % (946 -> 887) and made edits 2 % faster. The int8 dense layers (Gated DeltaNet and attention projections, see
  [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next/README.md#checkpoint-with-int8-dense-layers-2026-10-26))
  free 2.6 GiB and also shorten the GPU part of a step (17 -> 14 ms), as there is less to read; with the freed VRAM,
  24 hot experts fit (each costs ~200 MiB of peak VRAM with the prefill buffers).
- The current configuration with `--repeat 2`: chat 32.4 t/s, 33.4 / 32.7 / 32.0 t/s at 6.4k / 32k / 100k tokens of
  context, 52.4 / 51.8 t/s in edits (short / after 32k tokens), prompt processing 1752 / 1994 / 1958 t/s and 2054 t/s
  for 260000 tokens, peak 20238 MiB. Compared with the settings of 2026-10-14 measured the same day (24 FP32
  threads): chat +27 %, generation +22-31 %, edits +31 %.

Tested afterwards, not better (2026-10-26, one run each, the current configuration otherwise):

- **GPU share** 0.15 / 0.3 (current) / 0.45: edits 52.2 / 52.3 / 52.5 t/s, CPU 52 / 51 / 50 ms and GPU 14 / 14 /
  17 ms per step: no difference.
- **28 hot experts**: edits 49.8 t/s (24: 52.3), as the GPU part grows (16 instead of 14 ms per step) by more than
  the CPU part shrinks; peak 21286 MiB.
- **An int8 lm_head** (1.2 GB of BF16 read in every step) does not start: the MTP drafter computes its reduced draft
  vocabulary with the target's lm_head, which the runtime requires to be unquantized (`reduced draft vocabulary
  requires an unquantized LM head`). It would also need the model to pass its quantization config to the lm_head.
- **More tokens per step for edits** (a step verifies at most 4 tokens, and copying code accepts 98 % of the 3 MTP
  drafts): not attempted. Batches of more than 4 tokens leave the runtime's CUDA-graph decode path for the CPU
  experts and fall back to its prefill paths (all cold experts streamed through the GPU, or the CPU without CUDA
  graphs). It would need a larger request slot in the CPU kernel, the GPU bridge kernel and the GPU share, CUDA
  graphs for the larger batches, and a drafter that copies from the context in addition to MTP, which vLLM does not
  combine (one method at a time; its `ngram` and `suffix` methods alone would lose MTP's ~2 accepted tokens per step
  in normal text).

Ideas not tried yet:

1. **The CPU frequency policy** `performance` instead of `powersave`/`balance_performance` (a system-wide setting,
   so not changed): the serving processes, which gained most from the freed cores, may gain from it too.
2. **Faster RAM**: the INT8 kernel reads ~59 GB/s with 8 threads, 82 % of the measured bandwidth, and is far from
   its compute limit, so it should gain from faster RAM almost proportionally (measure with
   [`../vllm-rtx3090-flash-next/cpu_moe_bench/run.sh`](../vllm-rtx3090-flash-next/cpu_moe_bench/run.sh) first, then
   retune the thread count). The rest of a step (GPU ~14 ms, tail ~5.6 ms of ~70 ms) does not change.

### Other settings (2026-10-14)

- **CPU KV offloading does not work with this runtime.** vLLM's native offloading (`kv-offloading-size`) requires
  every KV cache group's block size to be a multiple of the prefix-cache hash size (3200 tokens), but the runtime keeps
  the raw keys of the sparse attention's open compression group in a ring buffer of 8 rows (`CircularBufferSpec`:
  the compression ratio 4 plus the 3 drafted tokens), and the connector fails at startup (`tokens_per_block=8 not
  divisible by tokens_per_hash=3200`). The ring needs no offloading (vLLM's GPU prefix cache already excludes it and
  gives each request a fresh one), but skipping it would mean patching the per-group bookkeeping of the offloading
  connector's scheduler and worker. Stock vLLM's implementation of the model, which has no such group, offloads
  fine (see [`../vllm-rtx3070`](../vllm-rtx3070/README.md#qwen38-flash-next)). The startup check also rejects KV
  connectors with `expandable_segments`, as in [`../vllm/v0.34.patch`](../vllm/v0.34.patch). Without offloading, the
  GPU prefix cache of ~287k tokens still serves a returning conversation as long as other prompts have not evicted it.
- **MTP 1** (with `VLLM_PREFIX_CACHE_RETENTION_INTERVAL=0`, as the runtime only accepts multiples of 3200 tokens,
  which fit the block size of MTP 3 only): slower, chat 24.0 t/s and 23.1 / 26.2 t/s at 6.4k / 32k tokens of context,
  vs 26.5 and 26.6 / 28.3 t/s with MTP 3. The CPU part of a decode step falls from ~55 to ~36 ms, but the fixed parts
  (~17 ms on the GPU, ~4 ms at the end of the step) stay, and only ~1.6 instead of ~2.05 tokens are accepted per step.
  MTP 1 would have room for 310789 instead of 287594 tokens in the same KV cache.
- **`VLLM_QSA_EXACT_TOPK=1`** is no quality setting: it replaces the top-k kernel of the sparse attention's block
  selection with `torch.topk` and deterministic ordering, which selects the same blocks apart from ties.
- **The CPU's frequency policy** was `powersave` with the energy-performance preference `balance_performance`
  (amd-pstate). As decode is bound by the CPU's memory accesses, `performance` might be a few % faster; not tested, as
  it is a system-wide setting. Transparent huge pages (`madvise`) work: 54.7 of the 56.4 GiB of the expert arena got
  huge pages.

Results with the settings of 2026-10-14 (24 CPU pool threads; `--tests generation prompt chat depth --prompt-tokens
260000`), with llama.cpp for comparison. For the current settings, see [CPU expert kernel](#cpu-expert-kernel-2026-10-26):

| Test | vLLM | llama.cpp ([preset](../llama-cpp-rtx3090/preset-qwen3.8-flash-next.ini)) |
|---|---|---|
| Context | 262144 | 262144 |
| Generation, 256 tokens | 29.6 t/s (MTP acceptance 44 %) | 27.6 t/s |
| Chat, 6 requests | 26.5 t/s (22.3-35.7) | 27.6 t/s |
| Depth 6.4k / 32k (llama.cpp: 36.5k) / 100k | 26.6 / 28.3 / 28.4 t/s | 26.6 / 24.9 / 20.4 t/s |
| Prompt processing at the same depths | 1649 / 1982 / 1979 t/s | 604 / 687 / 689 t/s |
| Full-context prompt (260000 tokens) | 2087 t/s | 778 t/s |
| Image 1280x960, prompt processing | 8.1 s (vision tower on the CPU, image scaled to 1 megapixel) | 3.2 s |
| Video 30 s 1080p | 35.4 s until the first token (5999 tokens) | not supported |
| Peak VRAM | 20876 MiB | 20618 MiB |
| RAM | 71 GiB container limit (56.4 GiB of experts, 1.7 GiB vision tower, 1.2 GiB token embedding, up to ~1.5 GiB more for a video) | ~66 GB |

## DiffusionGemma

[DiffusionGemma 26B-A4B](https://huggingface.co/google/diffusiongemma-26B-A4B-it) (2026-11-20) is Google's
block-diffusion variant of Gemma 4 26B-A4B: it fills a canvas of 256 tokens at once and refines it over up to 48
denoising steps, each a forward pass over the whole canvas, and then moves on to the next canvas. vLLM supports it
natively. The configuration [`config-diffusiongemma-26b-a4b.yaml`](config-diffusiongemma-26b-a4b.yaml) uses the
[cyankiwi AWQ int4](https://huggingface.co/cyankiwi/diffusiongemma-26B-A4B-it-AWQ-INT4) checkpoint (int4 experts and
attention, fp16 dense MLPs and embedding; 15.36 GiB on the GPU), the sampler of the model card (entropy-bounded,
`diffusion_entropy_bound` 0.1), an int8 KV cache with Triton attention and one sequence at a time. With 3.7 GB of KV
cache (141030 tokens), the context is 98304 tokens; a 95000-token prompt peaked at 21082 MiB (23584 MiB with the
desktop). `gpu-memory-utilization: 0.88` ran out of memory after the CUDA graph capture.

Notes:

- vLLM rejects `temperature`, `seed`, `min_p` and `min_tokens` in requests to diffusion models (HTTP 400, also inside
  a stream): the denoising follows the model's own temperature schedule. `bench_http` now drops them and retries.
- The stream sends each 256-token block as one chunk, so the time to the first token includes the denoising of the first
  block. In the table below, "generation" is the speed from the second block on (only answers longer than 256
  tokens), "end to end" the generated tokens over the wall time of the whole request, prompt processing included, and
  prompt processing the prompt over the time to the first chunk (which includes the first block).

[`../agx_ai/benchmark/bench_http.py`](../agx_ai/benchmark/bench_http.py), production containers stopped, desktop
using 2.4 GiB:

| | 98304 context, 3.7 GB KV (current) | 32768 context, 3.0 GB KV |
|---|---|---|
| Chat, 18 requests up to 512 tokens, end to end | **281 t/s** | 251 t/s |
| Prompt processing, 8192 tokens | 1754 t/s | 1610 t/s |
| 6.4k-token code context: prompt / generation / end to end | 2123 / 194 / 87 t/s | 1911 / 271 / 92 t/s |
| 16k | - | 2490 / 180 / 54 t/s |
| 30-32k | 2537 / 148 / 32 t/s | 2331 / 143 / 31 t/s |
| 64k | 1647 / 80 / 11 t/s | - |
| Peak VRAM (vLLM) | 21102 MiB | 20422 MiB |

The two runs have the same settings except for the context and the KV cache size. Their differences at the same depth
(e.g. 194 vs 271 t/s at 6.4k, three requests each) are probably noise: the number of denoising steps per block
depends on the sampled content (up to 48; 10-35 per block in the probes with llama.cpp).

**Compared with autoregressive Gemma 4 26B-A4B on this GPU** ([`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml),
with MTP): DiffusionGemma is no faster in chat (281 t/s end to end vs 255 t/s generation) and generates about as fast
with a long context (148 vs 130 t/s at 32k), but it processes prompts 2.4 times slower (2123 vs 5030 t/s at 6.4k) and
fits 60 % of the context (98304 vs 163840). The 3-6 times speedups of the vLLM blog were measured with FP8 weights on
an H100 and H200, which presumably compute a 256-token canvas almost as fast as one token; the RTX 3090 has less
compute per byte of memory bandwidth, so a denoising step costs more relative to an autoregressive step. With
llama.cpp, the model is 2.7 times slower on this GPU (see [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#diffusiongemma)).
On the Radeon VII, it does not fit with vLLM (see
[`../vllm-radeon-vii`](../vllm-radeon-vii/README.md#diffusiongemma-2026-11-20)).

Not tried: more than one sequence (`max-num-seqs`), FULL CUDA graphs, the NVFP4 and FP8 checkpoints (no FP8/FP4
matrix units on Ampere).

## Phai-A1-35B-1M

Added on 2026-11-21. [Phai-A1-35B-1M](https://huggingface.co/PhaiModelLab/Phai-A1-35B-1M), a coding and agent
fine-tune of Qwen3.6-35B-A3B, has no published checkpoint that fits on this GPU (BF16 70 GB, FP8 35 GB, NVFP4 23.6 GB
with a mean KLD of 0.147 according to its model card), and the published checkpoint has no MTP weights. The checkpoint
of [`config-phai-a1-35b-1m.yaml`](config-phai-a1-35b-1m.yaml) is built locally (commands below) in two steps:

1. [`../agx_ai/vllm/graft_mtp.py`](../agx_ai/vllm/graft_mtp.py) adds the MTP head of the base model Qwen3.6-35B-A3B to a checkpoint
   directory whose other files are symlinks to the Phai checkpoint. The head drafts well for the fine-tune: 43-65 % of
   3 drafts are accepted in chats and at depth, 99 % in code edits (as in
   [prestonlogan's NVFP4 graft](https://huggingface.co/prestonlogan/Phai-A1-35B-1M-NVFP4): 74 %).
2. [`../agx_ai/vllm/quantize/qwen35_moe_w4a16.py`](../agx_ai/vllm/quantize/qwen35_moe_w4a16.py) quantizes it with llm-compressor's
   `model_free_ptq` (round-to-nearest, 1.5 min on the GPU, no calibration): int4 routed experts (also those of the MTP
   layer, which llm-compressor's `oneshot` would leave in BF16, 1.6 GB), int8 attention, Gated DeltaNet and
   shared-expert projections, MTP fc and lm_head, int4 embedding, group size 128. 18.1 GiB on the GPU with the MTP
   layer, without the vision tower.

Quality: the retrieval test of `quality_http.py` (176 questions at 8k-75k tokens, greedy, no MTP) got 152/176, against
154/176 for llama.cpp's imatrix `IQ4_XS` with an f16 KV cache, 156 with q8_0 and 154 in its noise run; all 128 single
lookups were right. The KL divergence against the llama.cpp runs is not meaningful: exactly one top token per answer
differs (176 of 176), a systematic offset between the two servers' answer tokens, not the quantization. A GPTQ
quantization might be more accurate, but the round-to-nearest one is not measurably worse in this test.

Memory: the KV cache of 1.5 GB holds 107730 tokens (int8 per token and head; 10 full-attention layers, plus the MTP
layer), for a `max-model-len` of 98304 with the margin that the recurrent states need. Peak 21150-21170 MiB with a
96804-token prompt.

Results (`bench_http.py`, 2 drafts unless noted; MTP 3 is the configuration):

| Test | MTP 2 | MTP 3 |
|---|---|---|
| Chat, 12 requests | 226.9 t/s (196-269), acceptance 56 % | 214.6-220.6 t/s (158-293), acceptance 43 % |
| Depth 6.4k / 16k / 36.5k / 60k / 94k | 226.2 / 220.0 / 228.0 / 215.1 / 186.2 t/s; prompt 8728 / 8070 / 6643 / 5526 / 4419 t/s | 230.9 / - / 229.2 / - / - t/s |
| Edit after 2.3k / 34k tokens | 306.5 / 290.8 t/s | 359.6 / 340.6 t/s |
| Full-context prompt (96804 tokens) | 4576 t/s | 4580 t/s |
| 1 / 2 / 4 concurrent requests (1024 + 256 tokens) | 259 / 418 / 586 t/s in total | 303 / 374 / 593 t/s in total |
| Peak VRAM of vLLM | 21170 MiB | 21150 MiB |

MTP 3 is 17 % faster in code edits and as fast otherwise (the chat results vary by ±5 % between runs), so the
configuration uses 3, with CUDA graphs for up to 16 tokens (4 sequences of 4 tokens).

### Images and videos (2026-11-22)

Both configurations take images and videos with the vision tower on the CPU (`QWEN38_VISION_DEVICE=cpu`, FP32, 16
threads), which takes no VRAM. `../vllm/v0.34.patch` builds the CPU tower of Qwen3.8-Flash-Next for Qwen3.5/3.6/3.8 too
(`qwen3_5.py`). With vision, the 98304-token configuration is as fast as without (chat 216 t/s, edit 362 t/s,
96804-token prompt 4593 t/s), peak 21110 MiB. A 1280x960 image (991 tokens) takes 7.6-8.5 s until the first token,
a 20-s 640x360 video (a red square moving to the right, "ALPHA" and then "OMEGA"; 4608 tokens) 32-33 s; both answers
were correct (greedy, without thinking).

### 262144 tokens of context (2026-11-22)

[`config-phai-a1-35b-1m-262k.yaml`](config-phai-a1-35b-1m-262k.yaml) keeps part of the routed experts in pinned RAM,
which the GPU reads over PCIe 4.0 for every step (UVA, `offload-backend: uva`, `cpu-offload-params: [experts]`), so
that a 3.5 GB KV cache fits (287011 tokens; 262144 plus the margin of the recurrent states). The repacked experts are
offloaded again after loading only with the fix in `../vllm/v0.34.patch` (without it, they all stayed on the GPU and
the KV cache did not fit). The experts in RAM are read for every verification step of MTP, so the speed depends on
how much is in RAM (chat / depth 6.4k / depth 36.5k / edit, t/s):

| Experts in RAM | KV cache | Chat | Depth 6.4k | Depth 36.5k | Edit | Peak VRAM |
|---|---|---|---|---|---|---|
| 2.7 GiB, MTP 3 | 4.0 GB (327k tokens) | 109.2 | 119.0 | 118.3 | 177.4 | 20850 MiB |
| 2.0 GiB, MTP 3 | 3.5 GB | 128.1 | 129.9 | 139.0 | 196.0 | 20870 MiB |
| 2.0 GiB, MTP 2 | 3.5 GB | 127.4 | 134.6 | 129.6 | 177.8 | 20808 MiB |
| **1.7 GiB, MTP 3** | 3.5 GB | 131.6 | 136.0 | 141.7 | 211.7 | 21290 MiB |

1.7 GiB leaves the peak at that of the other configurations of this GPU. Results of the configuration:

| Test | Result |
|---|---|
| Generation, 256 tokens | 178.3 t/s, acceptance 69 % |
| Chat, 6 requests | 131.6 t/s (116-167), acceptance 46 % |
| Depth 6.4k / 16k / 36.5k / 60k / 100k / 200k | 136.0 / 130.2 / 141.7 / 122.8 / 133.0 / 124.7 t/s; prompt 5586 / 5050 / 4436 / 3946 / 3288 / 2306 t/s |
| Edit after 2.3k tokens | 211.7 t/s, acceptance 99 % |
| Full-context prompt (260644 tokens) | 2065 t/s (2.1 min) |
| Image 1280x960 | 8.5 s |
| Peak VRAM of vLLM | 21290 MiB |

Compared with the 98304-token configuration, chats are 40 % slower and code edits 41 % slower; compared with
llama.cpp's 262k preset ([`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#262144-tokens-of-context-2026-11-22)),
vLLM is faster at every context length.

## Commands

```sh
cd ../benchmark
# Serving speed with a full-context prompt, chat and depth (the configuration of docker-compose.yml)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9931 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth --prompt-tokens 145000 --depth 6400 32000 100000 --repeat 1 \
    --server-config ../vllm-rtx3090/config-qwen3.8-27b.yaml --label "..."
# A configuration variant on a test server (port 9935; stop the production container first)
docker compose -f ../vllm-rtx3090/docker-compose.yml stop
CACHE_VOLUME=vllm-rtx3090_vllm-cache GPUS=0 DOCKER_ARGS="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
    uv run -m agx_ai.benchmark.vllm.test_server ghcr.io/agenttix/agx-ai/vllm:latest /tmp/config-variant.yaml ../llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests chat depth --repeat 1 --depth 6400 32000 --server-config /tmp/config-variant.yaml --label "..."
# Long-context retrieval (output quality of a KV cache type or a patch)
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9935 --env-file ../llama-cpp/llama-cpp.env \
    --tests retrieval --depth 16000 60000 --logprobs 0 --label "..."
docker rm -f vllm-test && docker compose -f ../vllm-rtx3090/docker-compose.yml start
# Phai-A1-35B-1M: graft the MTP head of the base model and quantize (the downloads as in ../llama-cpp-rtx3090/README.md)
uv run ../agx_ai/vllm/graft_mtp.py PhaiModelLab/Phai-A1-35B-1M Qwen/Qwen3.6-35B-A3B ~/.cache/vllm-models/Phai-A1-35B-1M-mtp
docker run --rm --gpus all -v ~/.cache:$HOME/.cache -v ~/.cache/vllm-models:/models -v $PWD/../agx_ai/vllm:/work -w /work \
    --entrypoint sh ghcr.io/agenttix/agx-ai/vllm:latest -c "pip install -q llmcompressor==0.15.0 && \
    python3 quantize/qwen35_moe_w4a16.py $HOME/.cache/vllm-models/Phai-A1-35B-1M-mtp /models/Phai-A1-35B-1M-W4A16-mtp && \
    chown -R $(id -u):$(id -g) /models/Phai-A1-35B-1M-W4A16-mtp"
```
