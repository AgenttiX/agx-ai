# TODO

- Check the Radeon VII peak with a video in Qwen4 next to the embedding server.
- Measure Qwen4's generation speed while the embedding server is busy (both use the Radeon VII).
- Add the embedding server to LiteLLM if the CPU embedding servers on port 9933 are replaced by it.
- Qwen3-Embedding-4B: its attention now takes ~9 % of the GPU time (3.9 TFLOPS in Triton's unified kernel with the
  tiles of 2026-12-14). More would need a kernel with another structure (e.g. a HIP kernel with dot2 instructions);
  GEMMs with a causal mask were 2-3 times slower than the tuned Triton kernel.
- Measure the Radeon VII peak with EmbeddingGemma 2's new kernels next to Qwen4's images (alone, on the retrieval
  corpus: 2888 MiB, 181 MiB more than before).
