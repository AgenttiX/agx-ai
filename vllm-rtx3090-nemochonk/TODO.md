# TODO

- Prompt speed deep in the context: the indexer's prompt chunks (BF16 matrix products of each query block over all
  earlier keys, then the top-k) take most of the time beyond ~200k tokens (~425 t/s from 400k to 1M): a fused kernel
  (score and select without the FP32 scores in memory).
- The edit test (`bench_http.py --tests edit`) and the retrieval test at 100k+ tokens (`--answer-tokens 400`).
- Profile a decode step again after the int8 layers (the lm_head is still read in full for the target's rows: ~3.5 ms
  per step).
- The Radeon VII's kernels: still ~2 times slower than its bandwidth (10 experts: ~100 µs of kernels against 42 µs to
  read them), and ~40 µs fixed per request (launches, the doorbell): one kernel for w1 and w2 per job.
- The CPU: the split between the CPU and the Radeon VII by a fixed cost per expert (`NEMOCHONK_CPU_US`,
  `NEMOCHONK_RVII_US`) instead of measured times; w1's rows are read whole (only w2's zero rows are skipped).
- Images: the vision tower (1.6 GiB) on the CPU or streamed from RAM.
- The layers that stayed in BF16 (the Gated DeltaProduct's output projections, 3072 x 1536: int8 was slower there) in a
  kernel tuned for their shape.
- Several requests at once (`max-num-seqs`), and CUDA graphs for larger decode steps.
- Re-rank the experts from more usage (the MTP head's ranking from its own decode steps).
- The Radeon VII in prompt chunks (its experts are streamed to the RTX 3090 like the others now).
