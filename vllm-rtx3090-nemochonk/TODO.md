# TODO

- Measure the merge with the RTX A4000's changes of 2026-12-19 here (changelog.md): the CPU kernel's new w2 (on by
  default). `NEMOCHONK_DIRECT` (the GPU computes cold experts from RAM) was slower on the RTX A4000 since the cold experts
  start before the mixer, so it is probably not worth testing here.
- The dense layers take 6.6 of ~12.9 ms per step, and the largest run at ~800 GB/s: only fewer bytes would help, but
  int4 was too inaccurate and 6 bits slower than int8 on the RTX A4000s (`../vllm-rtx-a4000-nemochonk/README.md`).
- The wait for the cold experts: still ~1 ms per step, mostly at the start of an answer on a new topic. The scores'
  constants (half-life 300 steps, the weights of the old scores, the ranking and the prompt: `experts/placement.h`) come
  from the usage of 37 answers, not from a sweep of the speed.
- vLLM's main thread works ~8 ms per step in Python (block tables and metadata of the 32 recurrent layers, one by one).
  It overlaps with the GPU's work, but it would be the next limit: in the profiles the GPU was idle for 0.9 ms per step.
- The whole Radeon VII (`NEMOCHONK_RVII_PER_BLOCK=`) and more experts per block on the RTX 3090 with the present code.
- Humming's w1 of the hot experts (1.1 ms per step, ~41 µs per block for 12 experts against ~24 µs for the bytes): a
  kernel of its own on the tensor cores.
- The retrieval test at 100k+ tokens (`--answer-tokens 400`).
- The number of drafts by the acceptance (6 % faster edits on the RTX A4000s): `NEMOCHONK_DRAFTS=2,3` in docker-compose.yml, and
  in config.yaml `num_speculative_tokens` 3 and `cudagraph_capture_sizes` [1, 3, 4].
- Prompt chunks of 8192 tokens (`max-num-batched-tokens`): 5-9 % faster on the RTX A4000s. Check the peak of the VRAM.
- The Radeon VII's kernels: 57 µs fixed per request and 8.4 µs per job (`rvii_experts/README.md`).
- The CPU: w1's rows are read whole (only w2's zero rows are skipped).
- Next to the embedding pair while it works without a pause (77-83 t/s in chat before the changes of 2026-12-19): not
  measured since.
- Images: the tower in CUDA graphs or with int8 weights (~0.6 s for 1540 x 1540 pixels, the copies over PCIe overlap);
  several images of a request in one batch are already encoded together (up to `NEMOCHONK_VISION_PATCHES`).
- Prompts: the copies over PCIe still take longer than the GPU's work (3.3 s against 2.6 s for 12.7k tokens). The hot experts
  could be chosen for the prompt's own usage between its chunks.
- Several requests at once (`max-num-seqs`), and CUDA graphs for larger decode steps. The indexer's decode path takes
  the tokens of a step as one request's (`agx_indexer.ONE_REQUEST`, set with `max-num-seqs: 1`).
