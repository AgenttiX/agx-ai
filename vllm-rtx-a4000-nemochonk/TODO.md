# TODO

## Optimizations, by the expected gain

A step takes ~16 ms in chat and ~18 in edits (README.md, "Prompts without the wait for the CPU"). Tested and not adopted: int4 to
6-bit dense layers, other constants of the experts' scores, one all-reduce per MoE block, cold experts on the GPUs (always, or only in heavy
blocks), both hardware threads of the CPU servers' cores, the experts' projections in int8. vLLM's own work leaves the GPU
idle for only 0.1 ms per step. No known change of the settings makes the steps shorter by more than 1-2 %.

Decode:

1. **The wait for the CPU** (3.4-5 ms per step), limited by the RAM's bandwidth: fewer cold experts or faster RAM (8).
   An idea that needs new code: predict the next block's cold experts from this block's input (the residual changes slowly) and copy
   them to the VRAM in advance, as the PCIe links are mostly idle in decode. First measure with the recorded
   usage how often the prediction is right.
2. **The hot experts' w1** (1.3 ms in edits; a kernel of its own instead of Humming's, perhaps 0.5 ms less, about half of which counts, as
   it overlaps with the CPU's work).
3. **The exchange of the logits** (0.2-0.4 ms): only the candidates of the sampler instead of the whole vocabulary.
4. **The CPU kernel's w1** reads its rows whole for every token (~130 of ~213 µs for one token).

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

- The shared code's changes of 2026-12-20 (`../vllm-rtx3090-nemochonk/changelog.md`): first that the fixed copy of the
  K/V in the VRAM (`NEMOCHONK_KV_VRAM`, a bug here too) costs nothing.
- Several requests at once, as on the RTX 3090 (`max-num-seqs: 4`, `prefill-schedule-interval: 32`, graphs for 3, 6, 9
  and 12 tokens; `../vllm-rtx3090-nemochonk/README.md`, "Parallel requests"). Not tested with tensor parallelism.
- `NEMOCHONK_KV_VRAM` between 0 and 64512, and 300k tokens with the present defaults.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
