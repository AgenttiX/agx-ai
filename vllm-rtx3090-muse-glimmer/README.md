# Muse Glimmer 1.5 30B on the RTX 3090 of agx-z2e

Meta's [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (29.6B parameters, dense, 1M tokens of context,
images and video; December 2026) with vLLM on one RTX 3090. It runs Meta's
[INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) as published, with the arithmetic that it was trained
for: 4-bit weights, int8 activations, and a 4-bit KV cache in the global attention layers. vLLM itself reads only the BF16
and the NVFP4 (Blackwell) checkpoints, so a plugin ([`agx_ai/vllm/muse_glimmer`](../agx_ai/vllm/muse_glimmer)) and CUDA kernels for
Ampere ([`kernels/`](kernels)) do the rest. The same port (9931) and API key as the other configurations of the RTX 3090; the
model name is `meta-models/Muse-Glimmer-1.5-30B`.

| Configuration | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| **Default** ([`docker-compose.yml`](docker-compose.yml)): Meta's INT4 checkpoint and its DFlash2 drafter with 15 drafted tokens, or drafts from the context; 4-bit KV cache in the 13 global layers, BF16 in the 39 sliding ones; the token embedding, the vision tower and the RoPE table in RAM | 1048576 per request, 1064584 for all together | 21710 MiB with an image of the largest size; 21130 MiB with 1M tokens, other images and a video | 17.2 GiB | chat 158 t/s; 187 / 135 / 109 t/s at 6.4k / 32k / 100k tokens of context; edits 489 t/s; 1 / 2 / 4 concurrent agents 198 / 197 / 268 t/s in total | 2369 / 1998 / 1822 t/s at 6.4k / 32k / 100k; 1.03M tokens in 31 min (555 t/s); an image of 1280 x 960 pixels (1.7k tokens) 1.3 s | up to 4 requests at once; images (up to 16 per request) and a video; retrieval 88/88 at 8k and 32k tokens, 41/44 at 1.03M; not compared with llama.cpp on this computer |

`bench_http.py --tests chat depth edit image --depth 6400 32000 100000 --chat-n-predict 256 --repeat 2` on 2026-12-23, with
the sampling settings of the checkpoint (temperature 1.0, top-p 0.95, top-k 64) and its default reasoning effort. Three
requests each at 6.4k and 32k tokens and for the edits (`--long-requests 3`), one at 100k. The generation varies with how many drafts
are accepted: 137-257 t/s at 6.4k, 107-156 t/s at 32k, 431-532 t/s for the edits (397 t/s in another run). After a few minutes
of load the GPU reaches 88-89 °C and lowers its clock. VRAM figures are those of the server, without the desktop (1.3 GiB on that day).

## Hardware

| | |
|---|---|
| Computer | agx-z2e |
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-56-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-2666 in 4 channels (8 x 16 GB unbuffered ECC DIMMs), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop; driver 610.43.02, PCIe 4.0 x16, power limit 350 W |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |

The Radeon VII of the computer is not used by this configuration. It runs the embedding model and the reranker of
[`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md). See [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware) for
the details.

## Setup

```sh
uvx --from huggingface_hub hf download meta-models/Muse-Glimmer-1.5-30B-INT4            # 16.0 GB
uvx --from huggingface_hub hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant  # 1.75 GB, the drafter
uv run agx-ai start vllm-rtx3090-muse-glimmer
```

`start` stops the other configurations of the RTX 3090 and also starts the embedding model and the reranker. The server is
ready after ~1 min (2-3 min at the first start, which compiles Triton kernels).

The image `ghcr.io/agenttix/agx-ai/vllm-muse-glimmer` is vLLM's image for the model (`vllm/vllm-openai:muse-glimmer-15` of 2026-12-21,
vLLM 0.36.0rc1.dev494; the tag `muse-glimmer` is older than version 1.5) with the plugin and the kernels, built by
[`deploy-docker-vllm-muse-glimmer.yml`](../.github/workflows/deploy-docker-vllm-muse-glimmer.yml). Locally, from the root of the repository:
`docker build -f vllm-rtx3090-muse-glimmer/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-muse-glimmer .`

**Requests:** the model always reasons. `reasoning_effort` is `low`, `medium`, `high` or `xhigh` (the default); the reasoning is in the
field `reasoning` of the message. Tools use the OpenAI format. Give answers enough `max_tokens`, as they include the reasoning.

## How it fits

| In the VRAM | MiB |
|---|---|
| The layers and the lm_head in 4 bits | 13040 |
| The drafter in 4 bits | 1670 |
| KV cache: 4160 bytes per token in the global layers, and the windows of the sliding layers and the drafter | 4864 |
| CUDA, PyTorch, CUDA graphs and what prompts and images need | 700-1900 |

- **The KV cache** ([`kv_cache.py`](../agx_ai/vllm/muse_glimmer/kv_cache.py)): the 13 global layers have only 2 KV heads of 128 values, so
  1M tokens take 4.1 GiB with 4 bits (13 GiB in BF16). The format is that of the training: per 32 values an fp16 scale and offset.
  The 39 sliding layers need only 2048 tokens and keep BF16, also as trained. vLLM needs pages of one size: 81920 bytes are 256
  tokens of a global layer, exactly 80 of a sliding one, or 16 of the drafter.
- **In RAM** (pinned; the GPU reads what it needs over PCIe): the token embedding (0.64 GiB), the RoPE table for 1M positions
  (256 MiB), the vision tower (3.6 GB, streamed layer by layer into two buffers during an image), and the pixels and the
  embeddings of images and videos.

- **Returning prompts** continue from the prefix cache in the VRAM: a prompt that extends an earlier one from that one's end, and
  another question about the same text at the latest from the last multiple of 20480 tokens (`prefix-cache-retention-interval`;
  [why](changelog.md#another-question-about-the-same-text-missed-the-prefix-cache)). With 1.03M tokens, the
  first question after the prompt took 27 s (31 min before this setting), and most of the others 6-12 s.

## Kernels

- [`gemm_q4.cu`](kernels/gemm_q4.cu): the 4-bit weights times int8 activations on the int8 tensor cores. The weights are stored in the
  order in which the warps read them, so that unpacking is a mask and a shift. A decode step reads all 13 GiB in ~17.5 ms
  (16 ms at the bandwidth that a plain read reaches; Triton: 25.5 ms), for 1 to 16 tokens alike. Prompts are limited by the
  power limit: at 350 W the GPU runs this kernel at ~1470 instead of ~1900 MHz.
- [`attn_q4.cu`](kernels/attn_q4.cu): the attention over the 4-bit cache. The 16 heads that share a KV head are one matrix; the scores are
  computed in int8, the sums in fp16 per tile of 64 keys. Q and K are normalized in this model, so the scores are bounded and the
  parts of a row can be added without a running maximum. A step of 8 tokens over 1M tokens of context takes 22 ms in all 13
  layers.
- [`lookup.cu`](kernels/lookup.cu): drafts from the request's own tokens. If its last 6 tokens or more occurred before, the ones that
  followed there replace those of the drafter: 2.3 times the speed in code edits, and no change in chats.

## Speculative decoding

A decode step takes the same time for up to 16 tokens, as it is spent on reading the weights. So one request uses all 15 tokens
that the drafter proposes. Chat (18 requests of up to 256 tokens) and a file copied with a change, on 2026-12-23:

| Drafts | Chat | Edits |
|---|---|---|
| 7, the most likely ones | 117 t/s | 196 t/s |
| 15, the most likely ones | 124 t/s | 234 t/s |
| 7, sampled | 131 t/s | 185 t/s |
| 15, sampled | 147-149 t/s | 221-226 t/s |
| ... and the drafter with int8 activations | 163 t/s | 238 t/s |
| ... and drafts from the context after a match of 6 tokens | 156 t/s | 539 t/s |
| **... and block verification** (the default) | 161 t/s | 552 t/s |

These runs had room for 262144 tokens and one request. The runs of the same setting differ by ~5 %, in edits by more. Sampled drafts suit the temperature of 1.0 that the model is meant for. With more
requests, each gets fewer drafts: 7 for 2 to 4 requests.

## Images and video

The vision tower runs on the RTX 3090 with its weights in RAM ([`streamed_vision.py`](../agx_ai/vllm/muse_glimmer/streamed_vision.py)), from the
quantized weights of the INT4 checkpoint, unpacked to BF16. Images have up to 4096 tokens (3.2 megapixels). Videos are
sampled at 2 frames per second, up to 128 frames, with up to 256 tokens per two frames. `media_check` read a number and shapes in an
image, the numbers in 4 images in order, and the colour and the direction of a moving square in a video correctly.
An image of the largest size takes ~4 s and has the highest VRAM peak.

## Not tried

- The comparison with llama.cpp and Meta's GGUF on this computer.
- Experts-style offloading to the Radeon VII makes no sense for a dense model. It could compute a part of the global attention
  of long prompts, or the vision tower (see [`TODO.md`](TODO.md)).
- The checkpoints that others quantized from BF16, which are closer to it but larger ([`changelog.md`](changelog.md)).

## Commands

```sh
uv run -m agx_ai.benchmark.bench_http --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests chat depth edit image --depth 6400 32000 100000 --long-requests 1 --repeat 2 --chat-n-predict 256 --label "..."
uv run -m agx_ai.benchmark.quality_http --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env \
  --tests retrieval --depth 8000 32000 --label "..."  # 1M tokens (40 min): --depth 1030000 --answer-tokens 4096 --timeout 4500
# The kernels against references, and their times (with the server stopped)
docker run --rm --gpus '"device=0"' --memory 16g --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-muse-glimmer \
  -m agx_ai.vllm.muse_glimmer.bench_kernels
docker run --rm --gpus '"device=0"' --memory 24g --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-muse-glimmer \
  -m agx_ai.vllm.muse_glimmer.bench_attn
```

The results are in [`../benchmark/results/agx-z2e-kubuntu.jsonl`](../benchmark/results/agx-z2e-kubuntu.jsonl) with labels that start with
`z2e vLLM Muse Glimmer 1.5`.
