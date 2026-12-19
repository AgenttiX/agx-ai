# TODO

- **Garbage without drafts:** with `speculative-config` removed from `config.yaml`, the model answers with random tokens
  from the first one on (or NaN log-probabilities), also with the image before 2026-12-19. The default (MTP) is right.
  Not the cause: the CUDA graphs (`--enforce-eager`), async scheduling, the int8 dense layers (`NEMOCHONK_INT8=0`), the
  token embedding in RAM (`NEMOCHONK_EMBED_RAM=0`). Next: one GPU (`../vllm-rtx3090-nemochonk`), the reference
  (`NEMOCHONK_REFERENCE=1`), and what the MTP drafter's loading sets up for the target.
- The RAM is what limits a decode step now: the CPU's experts and the GPUs' direct ones share its bandwidth, and only
  the fast part of it has enough (README.md, "One CPU pool, the fast part of the RAM ..."). Eight DIMMs of the same size
  should make all of it fast (a hardware change; first check the channels of the slow part, which needs root for the
  physical addresses).
- The places of the K/V rows and of the VL servers' weights in RAM are not chosen by speed.
- The CPU kernel's w1 is now most of its time (~130 of ~213 µs for one token): its rows are read whole for every token.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
- The quality measurement with the whole vocabulary and more text (the top 20 of 1641 prompt tokens and of 3404 answer
  tokens so far).
- Everything in the TODO of `../vllm-rtx3090-nemochonk` that applies (drafts by content).
