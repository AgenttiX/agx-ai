# TODO

- Check the Radeon VII peak with a video in Qwen4 next to the embedding server.
- Measure Qwen4's generation speed while the embedding server is busy (both use the Radeon VII).
- Add the embedding server to LiteLLM if the CPU embedding servers on port 9933 are replaced by it.
- Qwen3-Embedding-4B: the attention now takes ~4 % of the GPU time (HIP kernel, ~10 TFLOPS of 26.6); the GEMMs
  ~85 %, at rocBLAS's ceiling in FP16. int8 activations (`v_dot4`) would be at most ~1.5 times faster in the GEMMs
  and lose retrieval (R@1 -0.013, see README.md); a faster W8A8 kernel would need better pipelining of the tile loads
  (the prototype: 22-23 TFLOPS-equivalent, 30 without reloads).
- attn16.hip is 2.1x instead of 2.7x faster with 2048 tokens after 6000 in the Triton backend's cache layout (K and V
  side by side) than with separate tensors: the strides of the scalar key loads could be tried.
- Measure the Radeon VII peak with EmbeddingGemma 2's new kernels next to Qwen4's images (alone, on the retrieval
  corpus: 2888 MiB, 181 MiB more than before).
