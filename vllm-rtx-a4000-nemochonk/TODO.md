# TODO

## Optimizations, by the expected gain

A decode step takes ~15-16 ms. The gains are upper bounds from the profile of 2026-12-19 (README.md, "The experts follow the
conversation"), not measurements. Tested since, and not adopted (README.md, "Drafts by acceptance and larger prompt chunks"):
int4 to 6-bit dense layers, other constants of the experts' scores, one all-reduce per MoE block. The lm_head already reads at
~400 GB/s.

Decode:

1. **The GPU's idle time** (1.5 ms per step under the profiler, which exaggerates it): vLLM's main thread prepares the
   metadata of the recurrent layers one by one. First measure it without the profiler (Nsight Systems).
2. **The hot experts' w1** (1.3 ms): a kernel of its own instead of Humming's, perhaps 0.5 ms.
3. **The wait for the CPU** (up to 2.5 ms): 17 % fewer cold experts did not make the steps shorter, so first find out which
   blocks wait and for what (the slowest expert, the slow part of the RAM, or the other GPU).
4. **The CPU kernel's w1** reads its rows whole for every token (~130 of ~213 µs for one token).

Prompts and memory:

5. **Even larger prompt chunks** (above 8192 tokens): check the peak of the VRAM. The copies of the experts over PCIe are the
   limit, and a chunk uses nearly all of them. Choosing the hot experts for the prompt between its chunks would thus save little.
6. **A smaller peak of the VRAM**: partly PyTorch's cache. If it were limited, 52 experts per block would fit (1-2 % faster).
7. **The places of the experts in the RAM** (`NEMOCHONK_PLACE`): the experts that start in the VRAM get the slowest places, though
   they can become cold now. The places of the K/V rows and of the VL servers' weights are not chosen by speed.

Hardware (needs the administrator):

8. **Eight DIMMs of the same size**: about half of the RAM reads at ~45 instead of 70-110 GB/s, probably because of the mixed 32 and
   16 GB modules. First check the channels of the slow part (needs root for the physical addresses).

## Measurements

- `NEMOCHONK_KV_VRAM` between 0 and 64512, and 300k tokens with the present defaults.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
