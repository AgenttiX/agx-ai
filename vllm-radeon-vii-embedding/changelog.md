# Changelog

The changes of this configuration with their measurements, newest first. Those before 2026-12-16 are in
[`README.md`](README.md).

## 2027-01-01: vLLM v0.36.0

The image `vllm-gfx906:v0.36` instead of `v0.33` ([what changed in it](../vllm-radeon-vii/README.md#vllm-v0360-2027-01-01)). The default pair with its
weights in RAM (`docker-compose.ram.yml`), two runs each, Mistral 5 Nano's expert worker idle:

| | v0.33.0 | v0.36.0 |
|---|---|---|
| Embeddings, 64 x 500 tokens | 5495 / 5534 t/s | 5548 / 5353 t/s |
| The same, 256 texts, only this server | 5625 t/s | 5629 t/s |
| Rerank 20 x ~600 tokens | 5728 / 5781 t/s | 5042 (the first requests) / 5907 t/s |
| RAM of the embedding server after a start (anonymous + pinned) | 3.87 + 4.50 GB | 3.80 + 4.51 GB |
| Scores with the caption before, between and after two images | 0.709 / 0.719 / 0.672 | 0.711 / 0.719 / 0.672 |

- The embeddings are the same (cosine similarity of 10 texts at least 0.999998, mean 1.000000).
- `docker stats` shows up to 13 GiB per server after a start, as it counts the page cache of the checkpoint. It is given back when needed.
- Only the default pair was tested. The other models of this directory use the same kernels, whose tests pass.

## 2026-12-20: no busy CPU core while idle

Each server kept a CPU core at 100 %, also while idle: ROCm's profiler, which PyTorch registers at each start. Now off in the
image ([`../vllm-radeon-vii/README.md`](../vllm-radeon-vii/README.md#fixes-in-the-image)). Measured with the weights in RAM
next to Mistral 5 Nano, which was generating a long answer all the time; medians, the starts in the order on, off, on:

| ROCm's profiler | CPU cores per idle server | Mistral, pair idle | Embeddings, 1 x 10 / 64 x 400 words | Rerank 1 x 10 / 20 x 300 words |
|---|---|---|---|---|
| Registered (before) | 1.01 / 1.01 | 67.6 / 67.9 t/s | 0.20 / 5.68, 5.66 s | 0.20 / 1.61, 1.67 s |
| Off | 0.01 | 67.2 t/s | 0.20 / 5.67 s | 0.20 / 1.61 s |

The embeddings are the same (cosine > 0.999997), the scores within 0.002, as between two identical requests.

## 2026-12-19: several images per input

- Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B take up to 8 images per input instead of 1, each scaled down to 1 instead
  of 1.25 megapixels, as on big-machine, with which LiteLLM balances the load. As close to transformers as with one image,
  about the same VRAM (README.md).
- The reranker keeps the order of the images and texts of a document (`../vllm-radeon-vii/score-order.patch`, in the image
  since 2026-12-19): vLLM v0.33 put all images first.

## 2026-12-19: ports

- The embedding model on port 9933 instead of 9934, the reranker on 9934 instead of 9935 (the scheme of `AGENTS.md`).
  LiteLLM's credentials `agx-z2e-vllm-embedding` and `agx-z2e-vllm-reranker` need the new ports.

## 2026-12-18: the weights in RAM next to Mistral 5 Nano

- `docker-compose.ram.yml` with `config-qwen3-vl-embedding-2b-ram.yaml` and `config-qwen3-vl-reranker-2b-ram.yaml`: the
  decoder layers (vLLM's prefetch offloading), the token embeddings and the vision towers in pinned RAM; 2.8 GiB of the
  Radeon VII for both instead of ~11.5 GiB, the same embeddings and scores, 5579 instead of 5607 t/s.
- The image of `../vllm-radeon-vii` with `weights-in-ram.patch` (streamed_tower.py's hooks, exactly sized pinned RAM:
  4.4 instead of 8.9 GB locked per server).
- 40 of the 60 compute units (`HSA_CU_MASK`): Mistral 5 Nano generates 76 instead of 41-44 t/s while both servers work
  without a pause; embeddings 4384 instead of 5567 t/s.
- `uv run agx-ai start vllm-rtx3090-mistral5` starts this variant before Mistral (before: it stopped the pair).

## 2026-12-16: the default is Qwen3-VL-Embedding-2B + Qwen3-VL-Reranker-2B

- `docker compose up -d` starts both (before: EmbeddingGemma 2, the reranker with `--profile rerank`), the reranker after
  the embedding model is ready. `uv run agx-ai start` starts them after Qwen4 on agx-z2e. RAM limits of 20 GiB each
  (2.9 GiB in use).
- Next to Qwen4 of `../vllm-rtx3090-hyperqwen-qwen4` with both servers busy and new images and videos: peak 15616 MiB of the
  Radeon VII, no fallbacks to the CPU. An image then takes Qwen4 6.7 instead of 1.3 s and a video 32 instead of 5.7 s.
- All servers restarted at the same time (as after a reboot) were healthy after 2 min.
- Plain `input` with the chat format's prefixes, for LiteLLM: R@1 0.513 (README.md).
