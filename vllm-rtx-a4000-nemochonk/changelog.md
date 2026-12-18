# Changelog

## 2026-12-18

- The configuration: Mistral 5 Nano on both RTX A4000 with tensor parallelism and the image of
  `../vllm-rtx3090-nemochonk`, next to Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B of `../vllm-rtx-a4000-qwen4`.
- Tensor parallelism in the shared code: each GPU owns every second expert of each block's ranking (its hot ones in its
  VRAM, its cold ones in its pinned RAM with its own CPU server; slot -2 in `bridge.cu` for the other GPU's experts),
  the routed outputs summed with an all-reduce; the token embedding in RAM and the drafts from the frequent tokens
  split by vocabulary. No `expandable_segments` (custom all-reduce).
- Experts per block per GPU: 48 (peak 11259 MiB with a 300k-token prompt), 88 (15841 MiB with the VL servers busy),
  80 the default (peak 14897 MiB with the VL servers busy). Chat 70.2 t/s, prompts at 6.4k / 32k 1766 / 2007 t/s,
  retrieval 88/88 at 10k and 34k tokens, KLD against the exact reference at the noise floor.
