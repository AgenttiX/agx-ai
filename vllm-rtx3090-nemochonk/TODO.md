# TODO

- Prompt speed deep in the context: the indexer's prompt chunks (BF16 matrix products of each query block over all
  earlier keys, then the top-k) take most of the time beyond ~200k tokens (~425 t/s from 400k to 1M): a fused kernel
  (score and select without the FP32 scores in memory).
- The edit test (`bench_http.py --tests edit`) and the retrieval test at 100k+ tokens (`--answer-tokens 400`).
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
