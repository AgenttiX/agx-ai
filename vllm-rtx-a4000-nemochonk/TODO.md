# TODO

- The decode step's CPU share (~420-500 µs per MoE block, ~40 % of a step) is set by the RAM's read bandwidth: ~55-62
  GB/s for the whole socket in a plain read test, shared by both GPUs' servers. More threads, other CCDs or a faster
  kernel did not help (README.md). Fewer bytes per step would: more experts in the VRAM (the VRAM is full at 1M tokens of
  context), re-ranking the experts from more usage, or the rarely used experts' w2 in a more compact form. Check
  whether the mixed DIMMs (4 x 32 GB and 4 x 16 GB) leave part of the RAM interleaved over only 4 channels (a hypothesis),
  and the bandwidth on an idle machine.
- The remaining decode-step GPU time (~650 µs per MoE block): a torch profile with TP 2 (all-reduces, int8 layers with
  the halved shapes of TP 2, the attention reading the K/V from RAM).
- Prompts deep in the context: the indexer's top-k now takes about as long as its scores (each reads the FP32 scores
  five times); a selection with fewer passes over them.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
- Images: the vision tower (1.6 GiB, split by TP) on the CPU or streamed from RAM, as on the RTX 3090.
- The quality measurement with the whole vocabulary and more text (the top 20 of 1641 tokens so far).
- Everything in the TODO of `../vllm-rtx3090-nemochonk` that applies (drafts by content, re-ranking the experts).
