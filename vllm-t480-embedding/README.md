# Embedding models on the ThinkPad T480 (GeForce MX150, Pascal) with vLLM

Serves text embeddings on the NVIDIA GeForce MX150 (2 GB, Pascal GP108, sm_61) of the ThinkPad T480 on port 9933,
with the Pascal image of [`../vllm-t480`](../vllm-t480/README.md) (vLLM v0.36.0 built for sm_61). **It replaces the
LLM of `../vllm-t480` (or `../llama-cpp-t480`) on the GPU**: the LLM takes the whole 2 GB, so only one of them runs at
a time (`uv run agx-ai start vllm-t480-embedding` stops the others, and the other way round). The model is selected with
the volume lines in [`docker-compose.yml`](docker-compose.yml).

| Config | Model | Context | VRAM | RAM | 500-token texts | 100-token texts | 8000-token texts | Notes |
|---|---|---|---|---|---|---|---|---|
| [`config-embeddinggemma2.yaml`](config-embeddinggemma2.yaml) (default) | EmbeddingGemma 2 (BF16 checkpoint in FP16), text only, up to 32 sequences and 8192 tokens per step | 8192 | 643 MiB idle, 1187-1245 MiB peak | 3.0 GiB | **1706-1849 t/s** (0.26 s for one) | 2022-2110 t/s (0.07 s for one) | 763 t/s (10.3 s for one) | Its attention with PyTorch's SDPA ([below](#embeddinggemma-2-the-attention-with-sdpa)): Triton's kernel does not fit its heads of 512 on Pascal |
| [`config-qwen3-embedding-0.6b.yaml`](config-qwen3-embedding-0.6b.yaml) | Qwen3-Embedding-0.6B (BF16 checkpoint in FP16), its token embedding in pinned RAM, prefill chunks of 1024 tokens | 8192 | 1857 MiB idle (with the KV cache), 1981 MiB peak | 3.0 GiB (0.3 GiB of it the pinned token embedding) | **609-621 t/s** (0.77 s for one) | 668-676 t/s (0.16 s for one) | 153 t/s (51 s for one) | The causal attention with SDPA too ([below](#qwen3-embedding-06b-the-context-and-the-causal-attention-with-sdpa)); the token embedding in RAM makes room for the 8192-token context |

Both give the embeddings of sentence-transformers in FP32 on the CPU: cosine similarity 0.999998-1.000000
(EmbeddingGemma 2) and 0.999997-1.000000 (Qwen3-Embedding-0.6B) for the 10 texts of 5 to ~3000 tokens of
[`../agx_ai/benchmark/embedding_compare.py`](../agx_ai/benchmark/embedding_compare.py). Their retrieval quality is
therefore that of the models themselves; see [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md#retrieval-2026-12-14)
and [`../vllm-zen2-qwen3-embedding`](../vllm-zen2-qwen3-embedding/README.md) (the 0.6B model found the right PaperQA2
chunk among the top 10 for 89 % of the questions, the 4B model for 92 %).

**Not served: Qwen3-VL-Embedding-2B.** Its 2.13 B parameters take 4.3 GB in BF16, and its text model alone (1.72 B
parameters with the tied token embedding) 3.4 GB in FP16 or ~1.7 GB in int8, with the 1.95 GiB that CUDA reports on the
MX150. Only an int4 checkpoint of its text model (~1.1 GB) would fit, and that is a lossy quantization of an embedding
model, which would need a retrieval test first (TODO.md).

## Hardware

The ThinkPad T480 of [`../vllm-t480`](../vllm-t480/README.md#hardware): Kubuntu 26.04.1 LTS, Intel Core i7-8550U
(4 cores, 8 threads), 32 GB DDR4-2400 in dual channel, no NPU, the iGPU (Intel UHD Graphics 620, Gen 9.5) for the
display, and the dGPU NVIDIA GeForce MX150 (Pascal GP108, compute capability 6.1, 384 CUDA cores, 2 GB GDDR5 on a
64-bit bus, 48 GB/s, PCIe 3.0 x4, no power limit reported; driver 580.196.11). The GPU throttles at its vBIOS target of
70 °C ([`../vllm-t480`](../vllm-t480/changelog.md#the-gpu-alone-2026-12-14)), so the speeds of long runs vary by ±5 %.

## Usage

```sh
docker compose -f ../vllm-t480/docker-compose.yml stop
docker compose up -d
```

- The selected `config-*.yaml` is given to `vllm serve --config`, with the API key of `../llama-cpp/llama-cpp.env`
  (see [`../llama-cpp`](../llama-cpp/README.md)). The models must be in the Hugging Face cache (`HF_HUB_OFFLINE=1`):
  `hf download google/embeddinggemma-2` and `hf download Qwen/Qwen3-Embedding-0.6B`. Startup takes ~1 min.
- The API is OpenAI-compatible at http://localhost:9933/v1/embeddings, with the model id `google/embeddinggemma-2`
  (768 dimensions, Matryoshka 128-768) or `Qwen/Qwen3-Embedding-0.6B` (1024 dimensions, any smaller size with
  `dimensions`). The embeddings are normalized.
- Use the task prefixes of the model cards: EmbeddingGemma 2's queries `task: search result | query: `, documents
  `title: none | text: `; Qwen3-Embedding's queries
  `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` and documents none.
- Inputs of up to 8192 tokens work; longer ones are rejected with HTTP 400.
- The image has `embedding.patch` and `encoder_sdpa.py`. The measurements below mounted them into an image from before
  2026-12-16 (the commands at the end); the image with vLLM v0.36.0 gives the same embeddings, at the same speed
  ([comparison](../vllm-t480/changelog.md#vllm-v0360-2026-12-30)).

## EmbeddingGemma 2: the attention with SDPA

vLLM picks its Triton backend for EmbeddingGemma 2 (heterogeneous heads: 256 in the sliding-window layers, 512 in the
global ones), and its bidirectional attention goes to the prefill kernel of `triton_prefill_attention.py`. On the MX150
its first step failed at startup: `out of resource: shared memory, Required: 65536, Hardware limit: 49152`. vLLM halves
the tile until its estimate fits 48 KiB, but the estimate assumes 2-byte elements, and Triton computes the dot products
of sm_6x in FP32 (no tensor cores): the smallest tile (16 rows) of the heads of 512 still needs 64 KiB.

PyTorch's SDPA on the MX150 (one text, 4 query heads per 2 KV heads, FP16 inputs):

| Head size, tokens | Memory-efficient backend, FP16 | Memory-efficient, FP32 | Math backend, FP16 | Math, FP32 |
|---|---|---|---|---|
| 256, 512 (window 512) | 46.4 ms | 2.26 ms | 2.86 ms | 2.24 ms |
| 256, 2048 (window 512) | 617 ms | 31.4 ms | 35.5 ms | 31.5 ms |
| 512, 512 | 79.8 ms | 3.67 ms | 4.07 ms | **3.01 ms (0.71 TFLOPS)** |
| 512, 2048 | 1253 ms | 57.1 ms | 50.0 ms | **42.9 ms (0.80 TFLOPS)** |

The memory-efficient backend computes FP16 in FP16 (Pascal's FP16 arithmetic is 1/64 of FP32: 0.03 TFLOPS); the math
backend's GEMMs are cuBLAS's with FP32 sums. [`../agx_ai/vllm/patches/encoder_sdpa.py`](../agx_ai/vllm/patches/encoder_sdpa.py)
(the approach of the Radeon VII's [`encoder_attn.py`](../vllm-radeon-vii/agx_gfx906/encoder_attn.py)) computes the
encoder attention below sm_70 with the math backend in FP32: the texts of a step in groups of similar lengths (padded,
with a key mask), long texts in chunks of query rows that see only the keys within the sliding window, and the query
heads of a KV head as rows of that head (the math backend's `enable_gqa` copies the keys and values for every query
head). [`../vllm-t480/embedding.patch`](../vllm-t480/embedding.patch) calls it from `TritonAttentionImpl`.

Variants (2026-12-16, 64 texts per request, two runs each; the first runs are faster, as the GPU heats up to its
70 °C target):

| Variant | 500-token texts | 100-token texts | Peak VRAM | Cosine similarity |
|---|---|---|---|---|
| **FP16 weights, SDPA in FP32, 8M scores per call, 8192 tokens and 32 sequences per step (the config)** | 1831, 1713 t/s (1912 on the first start) | 1993, 2032 t/s | 1245 MiB | 0.999998-1.000000 |
| the same again later | 1754, 1654 t/s | 1942, 1952 t/s | 1245 MiB | |
| SDPA in FP16 (`VLLM_ENCODER_SDPA_FP32=0`) | 1721, 1616 t/s | 1950, 1928 t/s | 1269 MiB | 0.999998-1.000000 |
| 32M scores per call | 1850, 1733 t/s | 2000, 1986 t/s | 1487 MiB | |
| 16384 tokens and 64 sequences per step | 1841, 1719 t/s | 1933, 1927 t/s | 1589 MiB | |
| the token embedding in pinned RAM (`cpu-offload-params: [embed_tokens]`) | 1764, 1640 t/s | 1990, 1952 t/s | 1245 MiB | (not offloaded: the model has no hook for it) |
| FP32 weights (1.03 GiB) | out of memory at the first batch (1961 MiB) | | | 1.000000 (startup check) |

## Qwen3-Embedding-0.6B: the context and the causal attention with SDPA

The checkpoint takes 1.11 GiB in FP16, 296 MiB of it the token embedding, which vLLM's UVA offload did not move
(`make_layers` offloads only the decoder layers). `embedding.patch` created it in pinned RAM with
`cpu-offload-params: [embed_tokens]` (vLLM v0.36.0 does that itself, with the same memory use): the model then took 0.82 GiB, and only the rows
of a step's tokens are read over PCIe (533-542 vs. 527-534 t/s for 500-token texts, the same embeddings). That made room
for a KV cache of 8320 tokens (FP16, 112 KiB per token; with 500 MB, 4352 tokens and a context of 4096).

| Prefill chunk (`max-num-batched-tokens`) | 500-token texts | 100-token texts | Peak VRAM |
|---|---|---|---|
| 512 | 570, 556 t/s | 702, 702 t/s | 1857 MiB |
| **1024 (the config)** | 568, 558 t/s; 574, 561 t/s | 701, 711 t/s; 724, 697 t/s | 1877 MiB |
| 2048 | 534, 518 t/s | 674, 652 t/s | 1901 MiB |
| 4096 | 537, 526 t/s | 707, 706 t/s | 1969 MiB |
| 8192 (whole texts in one step) | out of memory | | |

A text of 8000 tokens took 77-78 s (103 t/s): Triton's unified attention reaches ~0.1 TFLOPS on Pascal for these causal
heads of 128 (the attention of 8000 tokens is ~7 TFLOP). With `VLLM_PREFILL_SDPA=1`, `embedding.patch` computes the
causal attention with `encoder_sdpa.prefill()` instead: whole texts in groups as above, and a chunk that continues a text
reads the keys and values of the whole text from the paged KV cache (vLLM has already written those of the step). The
module's unit tests compare both paths with a plain reference ([`../tests/vllm/patches/test_encoder_sdpa.py`](../tests/vllm/patches/test_encoder_sdpa.py));
on the MX150 the error was within FP16 rounding (6e-5 for the paged path).

| Causal attention (chunks of 1024 tokens) | 500-token texts | 100-token texts | 8000-token texts | Peak VRAM |
|---|---|---|---|---|
| Triton's unified attention | 568, 558 t/s | 701, 711 t/s | 103-104 t/s (77 s per text) | 1877 MiB |
| SDPA for steps of whole texts only | 589, 572 t/s | 712, 708 t/s | 104 t/s | 1993 MiB |
| **SDPA, also for continued texts, 2M scores per call (the config)** | 598, 582 t/s | 636, 630 t/s | **150 t/s (53 s per text)** | 1941-1981 MiB |
| SDPA, 8M scores per call | 606, 580 t/s | 651, 657 t/s | out of memory | 1983 MiB |
| the math backend's `enable_gqa` (the keys and values copied for the 16 query heads) | 630, 599 t/s | 650, 656 t/s | out of memory | 1981 MiB |

The SDPA path is faster for long texts and slower for many short ones (each group is one call, and 64 texts of 100
tokens make several groups). Texts of 8000 tokens matter more for documents than a few percent on short ones, so the
compose file sets it. Its scores per call (`VLLM_PREFILL_SDPA_MAX_SCORES`, default 2M = 8 MiB in FP32) are limited by
the ~100 MiB that the 8192-token KV cache leaves.

## Final measurements (2026-12-16)

The configurations as committed (`VLLM_PREFILL_SDPA=1` as in the compose file), with `bench_http.py --tests
embedding --embed-texts 64 --embed-tokens 500` and 100 (twice each, alternating) and `--embed-texts 4 --embed-tokens
8000`, after `embedding_compare.py`. No errors in the logs. "Peak" is the whole GPU (nothing else on it).

| Model | 500-token texts | 100-token texts | 8000-token texts | Peak VRAM | RAM of the container | Cosine similarity with sentence-transformers |
|---|---|---|---|---|---|---|
| EmbeddingGemma 2 | 1849, 1706 t/s | 2110, 2022 t/s | 763 t/s (10.3 s per text) | 1187 MiB | 3.0 GiB | 0.999998-1.000000 |
| Qwen3-Embedding-0.6B | 621, 609 t/s | 676, 668 t/s | 153 t/s (51 s per text) | 1981 MiB | 3.0 GiB | 0.999997-1.000000 |

EmbeddingGemma 2 is ~3 times as fast as Qwen3-Embedding-0.6B (its 24 layers of width 768 against 28 of 1024, and a
sliding window of 512 tokens in most layers), and 5 times for long texts. For comparison, the Threadripper 3970X
embeds 500-token texts with EmbeddingGemma 2 at 4260-4700 t/s and with Qwen3-Embedding-0.6B at 2070-2090 t/s
([`../vllm-zen2-embeddinggemma2`](../vllm-zen2-embeddinggemma2), [`../vllm-zen2-qwen3-embedding`](../vllm-zen2-qwen3-embedding)).

The results are in [`../benchmark/results/agx-t480-kubuntu.jsonl`](../benchmark/results/agx-t480-kubuntu.jsonl)
(labels starting with "t480 vLLM MX150").

## Not tried

- Qwen3-VL-Embedding-2B in int4 (above).
- An int8 KV cache for Qwen3-Embedding-0.6B (`int8_per_token_head` with `VLLM_CUDA_CORE_ATTN=1`): half the KV cache,
  room for longer contexts or larger SDPA calls, but a quantized KV cache changed the embeddings of
  Qwen3-Embedding-4B measurably on the Radeon VII (cosine similarity down to 0.9973).
- SDPA only for the long texts of a step and Triton for the short ones (the 100-token texts were ~8 % faster with
  Triton).
- The CPU (llama.cpp or vLLM's CPU image on the i7-8550U), which would leave the GPU to the LLM.

## Commands

```sh
# References: sentence-transformers in FP32 on the CPU (the "embedding" extra of pyproject.toml)
uv run --extra embedding -m agx_ai.benchmark.embedding_compare --sentence-transformers google/embeddinggemma-2 \
    --save /tmp/st-embeddinggemma-2.json
# A test server with the changed files mounted into the published image (until it is rebuilt)
V=/opt/venv/lib/python3.12/site-packages/vllm
CACHE_VOLUME=vllm-t480-embedding_vllm-cache DOCKER_ARGS="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e VLLM_PREFILL_SDPA=1 -v $PWD/agx_ai/vllm/patches/encoder_sdpa.py:$V/v1/attention/ops/encoder_sdpa.py:ro \
    -v /tmp/triton_attn.py:$V/v1/attention/backends/triton_attn.py:ro -v /tmp/qwen3.py:$V/model_executor/models/qwen3.py:ro" \
    uv run -m agx_ai.benchmark.vllm.test_server ghcr.io/agenttix/agx-ai/vllm-pascal:latest \
    vllm-t480-embedding/config-embeddinggemma2.yaml llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.embedding_compare --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env \
    --reference /tmp/st-embeddinggemma-2.json
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env \
    --tests embedding --embed-texts 64 --embed-tokens 500 --server-config vllm-t480-embedding/config-embeddinggemma2.yaml
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env \
    --tests embedding --embed-texts 4 --embed-tokens 8000
docker rm -f vllm-test
```

(`/tmp/triton_attn.py` and `/tmp/qwen3.py`: the image's files with `../vllm-t480/embedding.patch` applied.)
