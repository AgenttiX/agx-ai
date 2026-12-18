# TODO

- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
- The CPU threads: 8 per GPU on cores 1-16; the split between the GPUs' servers and the cores of the CCDs not tuned.
- Images: the vision tower (1.6 GiB, split by TP) on the CPU or streamed from RAM, as for Qwen4.
- 1M tokens of context: ~1.2 GB more VRAM per GPU for the indexer's keys and ~0.7 GiB for the prefill workspace, i.e.
  ~20 experts per block per GPU fewer.
- The rarely used experts from the SSD (with a RAM cache), as the n-gram table of `../vllm-rtx-a4000-qwen4`.
- The quality measurement with the whole vocabulary and more text (the top 20 of 1641 tokens so far).
- Everything in the TODO of `../vllm-rtx3090-nemochonk` that applies (kernels, drafts by content, re-ranking the experts).
