# TODO

## Optimizations, by the expected gain

A step takes ~14.5 ms in chat and ~15.5 in edits (README.md, "The wait for the CPU by block"). Tested and not adopted: int4 to
6-bit dense layers, other constants of the experts' scores, one all-reduce per MoE block, cold experts on the GPUs (always, or only
in heavy blocks), both hardware threads of the CPU servers' cores, a CUDA-core GEMV for the dense layers, other tiles of Humming's
w1, the drafter's block predicted from the model's last one, the latent norm in the up-projection's kernel, the lm_head in parts
with overlapped all-gathers, returning PyTorch's cache after prompt chunks. vLLM's own work leaves the GPU idle for only 0.1 ms per
step.

Decode:

1. **The wait for the CPU in the first blocks**: even with 64 hot experts, blocks 0-5 wait ~0.2-0.3 ms each per step, as their
   routers spread the tokens over ~400 of 512 experts. More hot experts there need VRAM (item 4); the offline usage data says 32
   more per GPU in those blocks would leave ~0.26 instead of ~0.40 of their pairs to the CPU.
   - A correction of the router fitted to the model's own answers finds 70 instead of 63 % of the cold experts (offline). It needs
     42 MB of weights (too large for the repository), made by a fitting script.
   - The first block of a step has no prediction; predicting the drafter's from the model's last block did not help.
2. **The work between the MoE blocks** (~45 µs per block, always on the critical path): the all-reduce of the latent sum (6.9 µs,
   latency over PCIe), the norms and reads (7 µs), the top-k (3.4 µs) and the three GEMVs at 280-300 GB/s. Only a fusion across
   the all-reduce (CUDA, vLLM's custom all-reduce) would save more than ~2 µs.
3. **The exchange of the logits** (FP32, 2 MB per GPU and step, 146 µs): exact for all requests only by sending less, e.g. the
   sampler's candidates for greedy requests without grammars, penalties or log-probabilities (needs the sampling metadata in the
   model runner).

Prompts and memory:

4. **The peak of the VRAM in prompts**: PyTorch reserves ~13.1-13.7 GB at the peak of a 32k prompt for ~11.6 GB allocated
   (`NEMOCHONK_MEMORY=10`); the chunk's activations and the fragmentation within it. Fewer distinct sizes of the chunk's tensors
   (e.g. padded to a few sizes) might let the cache reuse its blocks; the room would go to hot experts of the first blocks (item 1).
5. **The host's work per block of a prompt chunk** (the GPU is idle ~15 % of a 32k prompt): sorting the pairs, the split between
   the CPU and the copies, and the waits for the CPU's share. The all-reduces (~1.1 s of a 32k prompt) could overlap with other work
   only by splitting the chunks into halves in the model's code. At 1M tokens, the indexer's scores and its top-k take ~40 % of the
   GPU's time (at ~600k positions): fewer reads of the scores in the top-k, or scoring fewer positions, matter most there.
6. **The places of the experts in the RAM** (`NEMOCHONK_PLACE`): the experts that start in the VRAM get the slowest places, though
   they can become cold now. The places of the K/V rows and of the VL servers' weights are not chosen by speed.
7. **The CPU kernel's w1** (82 of 138 µs for one token in the L3 cache): a transposed layout, so that the scales are applied once per
   32 inputs, perhaps 15-30 % less. The layout is shared with the GPUs' conversions and the Radeon VII's worker.

Hardware (needs the administrator):

8. **Eight DIMMs of the same size**: about half of the RAM reads at ~45 instead of 70-110 GB/s, probably because of the mixed 32 and
   16 GB modules. First check the channels of the slow part (needs root for the physical addresses).

## Measurements

- Several requests at once with long prompts of different users, and `prefill-schedule-interval` other than 32.
- `NEMOCHONK_KV_VRAM` between 0 and 64512, and 300k tokens with the present defaults.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
