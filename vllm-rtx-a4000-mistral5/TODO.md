# TODO

## Optimizations, by the expected gain

A step takes ~12.7 ms in chat and ~13.6 in edits (changelog.md, 2026-12-22 (9)). In about half of the blocks the GPU waits for the CPU's cold
experts, whose time is mostly that of reading the RAM; in the others its own kernels set the pace. So a shorter kernel gives less than its time.
Tested and not adopted: 1984 instead of 1888 hot experts per GPU, int4 to 6-bit dense layers and int4 rows for the drafter, other constants of
the experts' scores, one all-reduce per MoE block, cold experts on the GPUs (always, or only in heavy blocks), both hardware threads of the CPU
servers' cores, a CUDA-core GEMV for the dense layers, other tiles of Humming's w1 and of the indexer's scores, the drafter's block predicted from
the model's last one, the latent norm in the up-projection's kernel, the lm_head in parts with overlapped all-gathers, returning PyTorch's cache after
prompt chunks, the experts' places in the RAM by their cold usage.

Decode:

1. **Fewer or faster reads of cold experts**: the prediction finds ~63 % of the next block's (70 % with a correction of the router fitted to
   recordings, 42 MB; not tried when served). The first ~25 steps after a prompt wait most, before the hot experts have followed it: the prompt's
   own counts could choose them earlier.
2. **The kernels between the blocks** (~43 µs: the residual reads 5, the router and the down-projection 19, the top-k 4, the submission 7): the top-k and
   the submission in one launch, perhaps 2-3 µs per block.
3. **The VRAM at the peak of a prompt** for more K/V rows (`NEMOCHONK_KV_VRAM=129024`: 6 % shorter steps at 100k tokens, 5 % at 300k, compared with 64512;
   the default of 96768 was not compared). The recurrence of the prompt chunks makes the peak again (~12.8 GB allocated): FLA's kernels keep q and k also
   before their normalization, and the convolved projections (125 MiB) stay until the last part.
4. **The logits**: FP32, 80-111 µs per step for the target. In 16 bits half of that, but not exact; sending only the sampler's
   candidates is exact only for greedy requests without grammars, penalties or log-probabilities.
5. **The CPU kernel's w1** (82 of 138 µs for one token in the L3 cache) in a transposed layout, perhaps 15-30 % less. It counts only for the experts that were
   read into the caches in advance, and the layout is shared with the GPUs' conversions and the Radeon VII's worker.

Prompts:

6. **The all-reduces that nothing overlaps**: those of the blocks without MoE and the ends of the others (0.6-0.9 s of an 8 s prompt before the
   projections were computed in parts; not traced since). The feed-forward could start with the first tokens whose sums have arrived.
7. **The host's work per block of a prompt chunk**: ~0.4 s of an 8 s prompt, a third of it the wait for the CPU's share (`Split` in `agx_share.py`).
8. **The indexer at 1M tokens**: the scores of all positions (~20 % of the GPU's time at ~600k); its kernel is at ~38 TFLOPS, so only scoring fewer
   positions would help.

Hardware (needs the administrator):

9. **Eight DIMMs of the same size**: about half of the RAM reads at ~45 instead of 70-110 GB/s, probably because of the mixed 32 and
   16 GB modules. First check the channels of the slow part (needs root for the physical addresses). With 1, this is what the waits for the CPU
   depend on now.

## Checks

- Changes of the communication, the streams or the memory: `check_push` and `check_kernels` in the image, and the retrieval at 300k tokens with several
  seeds; a fault of 2026-12-22 was hardly visible at 33k tokens (changelog.md, 2026-12-23).
