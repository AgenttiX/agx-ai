# TODO

## Optimizations, by the expected gain

A decode step takes ~16.5-17.5 ms. The gains are upper bounds from the profile of 2026-12-19 (README.md, "The experts follow
the conversation"), not measurements.

Decode:

1. **Fewer bytes in the dense layers** (7.0 ms per step, at the VRAM's bandwidth): int4 weights for the largest ones, at best
   ~3 ms (~18 %). It needs a quality check per layer type, as they were trained with FP8 weights. It would also free VRAM for
   more experts. The same work helps the RTX 3090.
2. **The number of drafts by the content**: 3 for copied code (6 % faster edits on the RTX 3090), 2 otherwise. Edits only.
3. **Better choices of the experts** (the wait: up to 2.5 ms, ~15 %): tune the scores' constants in `experts/placement.h` (half-life,
   the weights of the prompt and the ranking), which come from 37 answers on the RTX 3090 with 104 experts per block. An
   offline replay with the recorded usage first, then the served speed. Cheap to try, also for `NEMOCHONK_HOT`.
4. **The int8 lm_head** (1.0 ms for 201 MB, ~200 GB/s, where the other layers reach 335-385): another tile size or grid, up to
   ~0.45 ms (~3 %).
5. **The GPU's idle time** (1.5 ms per step under the profiler, which exaggerates it): vLLM's main thread prepares the
   metadata of the recurrent layers one by one. First measure it without the profiler (Nsight Systems).
6. **The hot experts' w1** (1.3 ms): a kernel of its own instead of Humming's, perhaps 0.5 ms.
7. **The all-reduces** (1.5 ms, 109 per step): fuse those of small layers that follow each other, perhaps 0.3-0.5 ms.
8. **The CPU kernel's w1** reads its rows whole for every token (~130 of ~213 µs for one token). Less important now, with 4.3
   instead of 6.0 cold experts.

Prompts and memory:

9. **The hot experts for the prompt's own usage between its chunks**: fewer copies over PCIe, which still take longer than the
   GPU's work on the RTX 3090.
10. **A smaller peak of the VRAM**: up to 2.7 GiB more than idle, partly PyTorch's cache. If it were limited, 52 experts per block
    would fit (1-2 % faster).
11. **The places of the experts in the RAM** (`NEMOCHONK_PLACE`): the experts that start in the VRAM get the slowest places, though
    they can become cold now. The places of the K/V rows and of the VL servers' weights are not chosen by speed.

Hardware (needs the administrator):

12. **Eight DIMMs of the same size**: about half of the RAM reads at ~45 instead of 70-110 GB/s, probably because of the mixed 32 and
    16 GB modules. First check the channels of the slow part (needs root for the physical addresses).

## Measurements

- `NEMOCHONK_KV_VRAM` between 0 and 64512, and 300k tokens with the present defaults.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
- The quality measurement with the whole vocabulary and more text (the top 20 of 1641 prompt tokens and of 3404 answer
  tokens so far).
- Everything in the TODO of `../vllm-rtx3090-nemochonk` that applies (drafts by content).
