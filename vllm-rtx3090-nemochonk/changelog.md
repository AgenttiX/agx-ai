# Changelog

## 2026-12-18

- Kernels: the dense layers in int8 (Triton for decode steps, 1.9 GiB less VRAM), MTP drafts from the 32768 most
  frequent tokens, 88 instead of 64 experts per block on the RTX 3090, the Radeon VII's kernels with FP16 dot products
  (20-25 % faster), the CPU's experts in 2-16 parts: chat 64.7 -> 81.0 t/s, generation at 32k 65.4 -> 86.8 t/s (same day,
  [README](README.md#kernels-2026-12-18)); quality unchanged against the exact reference.
- The context: 1048576 tokens with the sparse attention's K/V in pinned RAM (as fast as 262144 in VRAM; 1M in VRAM: chat
  -12 %), 64 experts per block on the RTX 3090 for the desktop's headroom; retrieval 88/88 at 9k and 33k, needles right
  up to 1037380 tokens.
- Benchmarks: Mistral's `reasoning_effort` instead of `chat_template_kwargs`, `quality_http.py --answer-tokens`.

- The configuration: Mistral's fork on Ampere, the experts outside the VRAM (CPU, RAM, Radeon VII), the indexer's CUDA
  kernels, int8 KV cache, CUDA graphs, the token embedding in RAM.
- The exact reference (PyTorch, experts dequantized on the GPU): ~1 s per token; the fast path: mean KLD 0.0004-0.001
  against it.
- Eager mode with MTP: 15-20 t/s; CUDA graphs: 27-38 t/s; the decode ranking: 38-43 t/s; the Radeon VII (whole): 51-56
  t/s; 80 experts per block on the RTX 3090 and 262144 tokens: 53-58 t/s in chat, 64 t/s at 126k tokens; prompts ~1200
  (5k) and ~1700 t/s (126k).
