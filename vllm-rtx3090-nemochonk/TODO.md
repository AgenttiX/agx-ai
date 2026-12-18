# TODO

- Prompt speed deep in the context: the indexer's prompt chunks (BF16 matrix products of each query block over all
  earlier keys, then the top-k) take most of the time beyond ~200k tokens (~425 t/s from 400k to 1M): a fused kernel
  (score and select without the FP32 scores in memory).
- The retrieval test at 100k+ tokens (`--answer-tokens 400`).
- Decode step (profile in README.md, "MTP drafts ..."): the waiting for the CPU and the Radeon VII (~4.9 ms per step with
  MTP 3, less with 2), the int8 layers with N = 3072 (96 programs, ~550 GB/s: narrower tiles), the BF16 output and
  decay/beta projections of the Gated DeltaProduct (1.2 ms), the FP32 router (14.6 µs per block, ~430 GB/s), the
  recurrence (still 9-12 serial updates per layer).
- The number of drafts by the content: 3 for edits of copied code (3 % faster there), 2 otherwise.
- The Radeon VII's kernels: still ~2 times slower than its bandwidth (10 experts: ~100 µs of kernels against 42 µs to
  read them), and ~57 µs fixed per request (fewer copies did not help: README.md): one kernel for w1 and w2 per job.
- The CPU: w1's rows are read whole (only w2's zero rows are skipped).
- Next to the embedding pair: while it works without a pause, chat still falls from ~92-97 to 77-84 t/s (the split by
  measured times and the switched compute units, README.md). The Radeon VII's worker then waits 150-210 µs per request
  behind the pair's kernels: a high-priority queue for the worker (`hipStreamCreateWithPriority`) or the pair's long
  GEMMs split into shorter kernels.
- Images: the tower in CUDA graphs or with int8 weights (~0.6 s for 1540 x 1540 pixels, the copies over PCIe overlap);
  several images of a request in one batch are already encoded together (up to `NEMOCHONK_VISION_PATCHES`).
- The layers that stayed in BF16 (the Gated DeltaProduct's output projections, 3072 x 1536: int8 was slower there) in a
  kernel tuned for their shape.
- Several requests at once (`max-num-seqs`), and CUDA graphs for larger decode steps.
- Re-rank the experts from more usage (the MTP head's ranking from its own decode steps).
- The Radeon VII in prompt chunks (its experts are streamed to the RTX 3090 like the others now).
