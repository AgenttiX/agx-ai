# TODO

- Check the Radeon VII peak with a video in Qwen4 next to the embedding server.
- Measure Qwen4's generation speed while the embedding server is busy (both use the Radeon VII).
- Add the embedding server to LiteLLM if the CPU embedding servers on port 9933 are replaced by it.
- Qwen3-Embedding-4B: its attention (Triton's unified kernel, 17 % of the GPU time) could take GEMMs like
  EmbeddingGemma 2's (`agx_gfx906/encoder_attn.py`) for prompt chunks without earlier context, with a causal mask:
  at most ~10 %. The fork's `VLLM_TORCH_SDPA_PREFILL` was 27 % slower.
- Measure the Radeon VII peak with EmbeddingGemma 2's new kernels next to Qwen4's images (alone, on the retrieval
  corpus: 2888 MiB, 181 MiB more than before).
