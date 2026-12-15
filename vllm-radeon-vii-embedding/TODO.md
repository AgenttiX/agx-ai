# TODO

- Add the embedding server (and a reranker) to LiteLLM if the CPU embedding servers on port 9933 are replaced by it.
  Clients of Qwen3-VL-Embedding must send `"add_special_tokens": true` with `messages` (see README.md).
- Qwen3-Embedding-4B + Qwen3-Reranker-4B together next to Qwen4's vision service: the embedding server ran out of
  memory under load. Try both with 4096 tokens and smaller KV caches, an int4 reranker, or Qwen4's vision tower on the
  CPU (`QWEN38_VISION_DEVICE=cpu` in `../vllm-rtx3090-hyperqwen-qwen4`).
- Rerankers on the Radeon VII take 4.3-9 s per question (top 20): profile them (int8 dequantization in PyTorch,
  eager mode) and try fewer chunks (top 10) and shorter chunks.
- Qwen3-VL-Reranker-8B was not tried (int8 ~9 GB: only without an embedding model next to it).
- Image retrieval was not evaluated (only text); the VL models were checked to embed images and to fit.
- Qwen3-Embedding-4B: the attention now takes ~4 % of the GPU time (HIP kernel, ~10 TFLOPS of 26.6); the GEMMs
  ~85 %, at rocBLAS's ceiling in FP16. int8 activations (`v_dot4`) would be at most ~1.5 times faster in the GEMMs
  and lose retrieval (R@1 -0.013, see README.md); a faster W8A8 kernel would need better pipelining of the tile loads
  (the prototype: 22-23 TFLOPS-equivalent, 30 without reloads).
- Measure the Radeon VII peak with EmbeddingGemma 2's new kernels next to Qwen4's images (alone, on the retrieval
  corpus: 2888 MiB, 181 MiB more than before).
