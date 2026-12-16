# Changelog

The changes of this configuration with their measurements, newest first. Those before 2026-12-16 are in
[`README.md`](README.md).

## 2026-12-16: the default is Qwen3-VL-Embedding-2B + Qwen3-VL-Reranker-2B

- `docker compose up -d` starts both (before: EmbeddingGemma 2, the reranker with `--profile rerank`), the reranker after
  the embedding model is ready. `uv run agx-ai start` starts them after Qwen4 on agx-z2e. RAM limits of 20 GiB each
  (2.9 GiB in use).
- Next to Qwen4 of `../vllm-rtx3090-hyperqwen-qwen4` with both servers busy and new images and videos: peak 15616 MiB of the
  Radeon VII, no fallbacks to the CPU. An image then takes Qwen4 6.7 instead of 1.3 s and a video 32 instead of 5.7 s.
- All servers restarted at the same time (as after a reboot) were healthy after 2 min.
- Plain `input` with the chat format's prefixes, for LiteLLM: R@1 0.513 (README.md).
