# TODO

- Qwen3-Embedding-4B in int8 (W8A16, ~4 GB) or int4, so that it fits next to Qwen4's vision service; check the cosine
  similarity against `../vllm-zen2-qwen3-embedding` with `agx_ai/benchmark/embedding_compare.py`.
- Check the Radeon VII peak with a video in Qwen4 next to the embedding server.
- Measure Qwen4's generation speed while the embedding server is busy (both use the Radeon VII).
- Add the embedding server to LiteLLM if the CPU embedding servers on port 9933 are replaced by it.
- Move to `vllm-gfx906:latest` once `../vllm-radeon-vii` moves `latest` to v0.33 (see its README).
