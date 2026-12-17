# TODO

- The context in RAM (the user's request of 2026-12-18): the sparse attention's K/V (528 bytes per token and layer, of
  which each token reads only 2048 rows) in pinned RAM, the indexer's keys (132 bytes) in VRAM, for 1M tokens; measure
  against a VRAM-only 1M context (~6 GB: ~65 fewer experts per block on the RTX 3090).
- The full benchmark (`bench_http.py --tests chat depth edit prompt`, `quality_http.py --tests retrieval`) and a
  prompt of `max-model-len - 1500` tokens for the peak VRAM.
- The RTX 3090's time between the MoE blocks (0.75 ms, ~22 ms per decode step): profile it (Gated DeltaProduct on FLA's
  kernels, the BF16 dense layers: ~7 GB read per step).
- The Radeon VII's kernels: 2-3 times slower than its bandwidth (10 experts: 120 µs of kernels against 42 µs to read them),
  and ~40 µs fixed per request.
- The CPU kernel: a request of 16 experts takes ~0.7 ms at ~70 GB/s; the RAM's sparsity of w2 (83 % zeros) is used, w1's
  rows are read whole.
- Images: the vision tower (1.6 GiB) on the CPU or streamed from RAM.
- The trunk in int8 (the Gated DeltaProduct projections, 4.1 GiB in BF16) for more experts or context on the RTX 3090.
- Several requests at once (`max-num-seqs`), and CUDA graphs for larger decode steps.
- Re-rank the experts from more usage (the MTP head's ranking from its own decode steps).
- The Radeon VII in prompt chunks (its experts are streamed to the RTX 3090 like the others now).
