# TODO

## Optimizations, by the expected gain

A step takes ~14.7 ms in chat and ~15.9 in edits (README.md, "The GPU's work in decode steps"). Tested
and not adopted: int4 to 6-bit dense layers, other constants of the experts' scores, one all-reduce per MoE block, cold experts on the
GPUs (always, or only in heavy blocks), both hardware threads of the CPU servers' cores, a CUDA-core GEMV for the dense layers, other
tiles of Humming's w1. vLLM's own work leaves the GPU idle for only 0.1 ms per step.

Decode:

1. **The wait for the CPU**, now with the next block's experts in its L3 caches (`NEMOCHONK_PREDICT`): 20-35 % of the preloads are
   complete when the next request comes, and 47 % of the preloaded experts are used. Since the hot experts run next to the mixer, the GPU
   waits for the CPU in about half of the blocks again (48 % in a trace of edits, 30 % before).
   - A correction of the router fitted to the model's own answers finds 70 instead of 63 % of the cold experts, with 69 instead of
     57 % of the predicted ones used (offline). It needs 42 MB of weights (too large for the repository), made by a fitting script.
   - The first block of a step and the drafter's have no prediction (2 of 29).
2. **The work between the MoE blocks** (57 µs per block in the median before the latent projections in int8, which save ~10; always on
   the critical path): the all-reduce of the experts'
   latent sum, its norm and up-projection, the residual and the next block's reads, router, down-projection and top-k. E.g. the router
   and the down-projection in one launch (they read the same input), or fewer small kernels around the all-reduce.
3. **The exchange of the logits** (0.2-0.4 ms): only the candidates of the sampler instead of the whole vocabulary.
4. **The CPU kernel's w1** (82 of 138 µs for one token in the L3 cache): a transposed layout, so that the scales are applied once per
   32 inputs, perhaps 15-30 % less. Less than 1 % of a step, and the GPUs' and the Radeon VII's kernels read the same layout.

Prompts and memory:

5. **The all-reduces between the GPUs in prompts** (~1.2 of 11.4 s of a 32k prompt before the last change): overlap them with other work.
   At 1M tokens, profile what else takes the time (2032 t/s against 3521 at 100k).
6. **A smaller peak of the VRAM**: partly PyTorch's cache. If it were limited, 52 experts per block would fit (1-2 % faster).
7. **The places of the experts in the RAM** (`NEMOCHONK_PLACE`): the experts that start in the VRAM get the slowest places, though
   they can become cold now. The places of the K/V rows and of the VL servers' weights are not chosen by speed.

Hardware (needs the administrator):

8. **Eight DIMMs of the same size**: about half of the RAM reads at ~45 instead of 70-110 GB/s, probably because of the mixed 32 and
   16 GB modules. First check the channels of the slow part (needs root for the physical addresses).

## Measurements

- Several requests at once with long prompts of different users, and `prefill-schedule-interval` other than 32.
- `NEMOCHONK_KV_VRAM` between 0 and 64512, and 300k tokens with the present defaults.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
