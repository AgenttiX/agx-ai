# TODO

## Optimizations, by the expected gain

A step takes ~13.2 ms in chat and ~14.3 in edits (changelog.md, 2026-12-22 (2)). Tested and not adopted: int4 to 6-bit dense layers and
int4 rows for the drafter, other constants of the experts' scores, one all-reduce per MoE block, cold experts on the GPUs (always, or
only in heavy blocks), both hardware threads of the CPU servers' cores, a CUDA-core GEMV for the dense layers, other tiles of
Humming's w1, the drafter's block predicted from the model's last one, the latent norm in the up-projection's kernel, the lm_head in
parts with overlapped all-gathers, returning PyTorch's cache after prompt chunks, the experts' places in the RAM by their cold usage.

Decode:

1. **The small kernels between and within the blocks** (norms, residual reads, top-k: 2-5 µs each, ~0.35 ms per step outside the
   blocks and more in them): now that an all-reduce takes ~3 µs, fusing them with their neighbours is what is left of the work between
   the MoE blocks. The three GEMVs there run at 280-300 of 448 GB/s.
2. **The logits**: FP32, 80-111 µs per step for the target. In 16 bits half of that, but not exact; sending only the sampler's
   candidates is exact only for greedy requests without grammars, penalties or log-probabilities.
3. **The wait for the CPU**: ~0.3 ms per step are left by the model of 2026-12-21 (not traced since). ~600 MiB of VRAM are free in the
   worst case measured: at most ~100 more hot experts per GPU, or a larger `NEMOCHONK_KV_VRAM`.
4. **The CPU kernel's w1** (82 of 138 µs for one token in the L3 cache) in a transposed layout, perhaps 15-30 % less. With the short
   waits above, probably below 1 % of a step now, and the layout is shared with the GPUs' conversions and the Radeon VII's worker.

Prompts:

5. **The host's work per block of a prompt chunk**: the GPU still waits for the CPU's share at the end of some blocks (~0.25 s of a 32k
   prompt before 2026-12-22), and between the first launches after each read of the counts. The indices of the pairs are copied from
   pageable memory, for which the host waits (pinned copies did not help on 2026-12-21, before the hot experts were launched early).
6. **The all-reduces of prompt chunks** (~1.1 s of a 32k prompt, NCCL): they could overlap with other work only by splitting the chunks into
   halves in the model's code.
7. **The indexer at 1M tokens**: the scores of all positions (~20 % of the GPU's time at ~600k); scoring fewer positions would matter
   most.

Hardware (needs the administrator):

8. **Eight DIMMs of the same size**: about half of the RAM reads at ~45 instead of 70-110 GB/s, probably because of the mixed 32 and
   16 GB modules. First check the channels of the slow part (needs root for the physical addresses).

## Measurements

- `NEMOCHONK_KV_VRAM=129024` over several starts: ~4 % faster at 300k tokens in one start, for 300 MiB (changelog.md, 2026-12-22 (5)).
- The deep retrieval at 1M tokens with the present code (last on 2026-12-18).
