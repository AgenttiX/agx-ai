# TODO

## Optimizations, by the expected gain

A step with 3 drafts takes ~19 ms: ~5 ms of waiting for the CPU, ~14 ms of kernels, of which 8.7 ms would be enough for the bytes
read (README.md, "Where the time goes, without a tracing profiler"). The gains are upper bounds, not measurements. Tested
before, and not adopted (README.md, "Drafts by acceptance and larger prompt chunks"): int4 to 6-bit dense layers, other constants
of the experts' scores, one all-reduce per MoE block. vLLM's own work leaves the GPU idle for only 0.1 ms per step.

First: repeat the counters with the present image (2 or 3 drafts), and trace the kernels' names with Nsight Systems
(`--cuda-graph-trace=node`, needs a restart of the server with `nsys`).

Decode:

1. **The long waits for the CPU** (~5 ms per step; half of them would be ~12 % more speed): three quarters are waits of more than
   200 µs. Let the GPUs compute some experts only in the blocks with many cold ones: `NEMOCHONK_DIRECT=3` with a larger
   `NEMOCHONK_DIRECT_OFFSET`, which needs no new code. (With the default offset it was slower, perhaps as it
   also took experts in blocks without a wait.) Then both hardware threads of the CPU servers' 8 cores (476 instead of 507 µs per request in
   isolation).
2. **The kernels that do not use the memory's bandwidth** (up to ~5 ms): find them in the trace. One candidate is the hot
   experts' w1 (1.3 ms; a kernel of its own instead of Humming's, perhaps 0.5 ms less).
3. **The exchange of the logits** (0.2-0.4 ms): only the candidates of the sampler instead of the whole vocabulary.
4. **The CPU kernel's w1** reads its rows whole for every token (~130 of ~213 µs for one token).

Prompts and memory:

5. **The third of a prompt's time in which the cores are nearly idle without a fast copy**: find out in the trace whether these are
   the all-reduces between the GPUs. If so, overlap them with other work or send fewer bytes.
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
