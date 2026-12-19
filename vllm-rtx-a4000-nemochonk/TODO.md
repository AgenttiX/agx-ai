# TODO

- `NEMOCHONK_ADAPT` (the experts in the VRAM follow the conversation; ~10 GiB more RAM, so check `mem_limit`) and
  `NEMOCHONK_KV_VRAM` (the latest K/V rows in the VRAM too, 306 MB per GPU), which gave the RTX 3090 a large part of its
  gain of 2026-12-19. Both are off in `docker-compose.yml`, as they have not been tested with tensor parallelism.
- Measure a 1M-token prompt with the merged code of 2026-12-19 (README.md, "The cold experts before the mixer"): its peak
  VRAM (the code needs ~225 MiB more per GPU when idle; 14491 / 14522 MiB before) and its speed.
- The RAM's bandwidth: only the fast part of it has enough (README.md, "One CPU pool, the fast part of the RAM ...").
  Eight DIMMs of the same size should make all of it fast (a hardware change; first check the channels of the slow part,
  which needs root for the physical addresses).
- The places of the K/V rows and of the VL servers' weights in RAM are not chosen by speed.
- The CPU kernel's w1 is now most of its time (~130 of ~213 µs for one token): its rows are read whole for every token.
- A new profile of a decode step: the one in README.md is from before the cold experts started before the mixer.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
- The quality measurement with the whole vocabulary and more text (the top 20 of 1641 prompt tokens and of 3404 answer
  tokens so far).
- Everything in the TODO of `../vllm-rtx3090-nemochonk` that applies (drafts by content).
