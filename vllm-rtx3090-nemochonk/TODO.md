# TODO

- Measure the shared changes of 2026-12-19 here: `NEMOCHONK_OVERLAP=0` against the default, and `NEMOCHONK_DIRECT=2`
  (the GPU computes cold experts from RAM; its split does not know about the Radeon VII's experts, which are cold too).
- Measure the shared indexer kernels of 2026-12-18 here (a 1M-token prompt took 31 min before; 16 min on the two RTX
  A4000 with them), including the top-k with the gathered threshold bin (identical selections, 1.25-1.6x on the RTX
  A4000): `bench_http.py --tests depth --depth 1040000`, and `NEMOCHONK_FUSED_INDEXER=0` for the old scores.
- The CPU threads by CCX: `bench_server.cpp` with `NEMOCHONK_CPUS` candidates (on the RTX A4000 server one CCX of two
  CCDs per GPU read 83 instead of 73 GB/s; the 3970X here has 8 CCXs of 4 cores on 4 CCDs).
- The retrieval test at 100k+ tokens (`--answer-tokens 400`).
- Decode step (profile in README.md, "MTP drafts ..."): the waiting for the CPU and the Radeon VII (~4.9 ms per step with
  MTP 3, less with 2), the int8 layers with N = 3072 (96 programs, ~550 GB/s; on the RTX A4000, narrower tiles
  and split-K did not help), the BF16 output and
  decay/beta projections of the Gated DeltaProduct (1.2 ms), the FP32 router (14.6 µs per block, ~430 GB/s), the
  recurrence (still 9-12 serial updates per layer).
- The number of drafts by the content: 3 for edits of copied code (3 % faster there), 2 otherwise.
- The Radeon VII's kernels: still ~2 times slower than its bandwidth (10 experts: ~100 µs of kernels against 42 µs to
  read them), and ~57 µs fixed per request (fewer copies did not help: README.md): one kernel for w1 and w2 per job.
  Only half of w1's time is its loads (39 of 73 µs for ~12 jobs); x in registers and a decode without the table were
  slower (README.md, "The worker's wait under load").
- The CPU: w1's rows are read whole (only w2's zero rows are skipped).
- Next to the embedding pair: while it works without a pause, chat still falls from ~92-97 to ~84 t/s. The worker's
  kernels then take ~2.3 times as long, as they get only the 20 units that the pair leaves free (README.md, "The
  worker's wait under load": queue and wave priorities, blit copies and other tiles did not help; 30 units for the pair
  gave Mistral ~2.5 % for a quarter of the pair's speed). Kernels that need fewer units per byte (above) would help the
  worker, but expect little for Mistral: 10-24 % less latency of the worker moved chat by at most ~2.5 %. What else
  limits it under load is open (a profile of a decode step with the pair working).
- Images: the tower in CUDA graphs or with int8 weights (~0.6 s for 1540 x 1540 pixels, the copies over PCIe overlap);
  several images of a request in one batch are already encoded together (up to `NEMOCHONK_VISION_PATCHES`).
- The layers that stayed in BF16 (the Gated DeltaProduct's output projections, 3072 x 1536: int8 was slower there) in a
  kernel tuned for their shape.
- Several requests at once (`max-num-seqs`), and CUDA graphs for larger decode steps.
- Re-rank the experts from more usage (the MTP head's ranking from its own decode steps).
- The Radeon VII in prompt chunks (its experts are streamed to the RTX 3090 like the others now).
