# TODO

- Each server's engine process has a thread that uses a full CPU core from the start, also while idle (found on 2026-12-19,
  with the weights in RAM and in VRAM). It is a native thread without Python code (`py-spy` does not list it), in user
  space; perhaps ROCm's event thread. Find the cause: it takes power, and next to Mistral 5 Nano perhaps the cores of
  its expert threads.
- Plain `input` in the chat format on the server (LiteLLM clients): R@1 0.549 instead of 0.465, or 0.513 with the
  clients' prefixes (README.md), e.g. with a small vLLM middleware.
- Qwen3-Embedding-4B + Qwen3-Reranker-4B fit only with 0.4 GiB to spare (peak 15.6 GiB): an int4 reranker or a
  smaller prefill chunk would give more room.
- Rerankers on the Radeon VII take 4.3-9 s per question (top 20): profile them (int8 dequantization in PyTorch,
  eager mode) and try fewer chunks (top 10) and shorter chunks.
- Qwen3-VL-Reranker-8B was not tried (int8 ~9 GB: only without an embedding model next to it).
- Image retrieval was not evaluated (only text); the VL models were checked to embed and rerank images and to fit.
- Qwen3-Embedding-4B: the attention now takes ~4 % of the GPU time (HIP kernel, ~10 TFLOPS of 26.6); the GEMMs
  ~85 %, at rocBLAS's ceiling in FP16. int8 activations (`v_dot4`) would be at most ~1.5 times faster in the GEMMs
  and lose retrieval (R@1 -0.013, see README.md); a faster W8A8 kernel would need better pipelining of the tile loads
  (the prototype: 22-23 TFLOPS-equivalent, 30 without reloads).
- Measure the Radeon VII peak with EmbeddingGemma 2's new kernels next to Qwen4's images (alone, on the retrieval
  corpus: 2888 MiB, 181 MiB more than before).
- Next to Mistral 5 Nano (`docker-compose.ram.yml`, compute units switched by Mistral's load): while both work, the
  pair keeps 40 of 60 units; a finer rule (e.g. by the Radeon VII's measured latency in Mistral's server, or more units
  for the pair while Mistral's experts are all on the CPU) is untried.
