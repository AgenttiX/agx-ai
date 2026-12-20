# TODO

- **Watch for answers without visible text** (seen once, 2026-12-20, image of `0f26bf7`, an agent in Open WebUI):
  ~478,000 tokens at ~70 t/s after a prompt of ~42,000 tokens (~3,400 of them new), the drafts accepted as usual for the
  first seconds and then almost none of ~1 million. The next answers were normal without a restart. A possible cause has
  been fixed since: rows of two cache blocks could be mixed in the VRAM's copy of the K/V (README.md, "Parallel
  requests"), also with one request. Whether it was this one is not known. If it happens again: log or stop an answer
  with NaN logits or a long run of `<unk>` (token 0, which the server removes from the text). LiteLLM limits the answers
  to 32768 tokens now, and up to 3 other requests go on meanwhile.
- Edits were slower on 2026-12-20 than on 2026-12-19 with 2 drafts (209-220 against 222-223 t/s), also with the image of then: another
  start or day, or the changes merged from the RTX A4000s on 2026-12-19. Not investigated.
- The dense layers take 6.6 of ~12.9 ms per step, and the largest run at ~800 GB/s: only fewer bytes would help, but
  int4 was too inaccurate and 6 bits slower than int8 on the RTX A4000s (`../vllm-rtx-a4000-nemochonk/README.md`).
- The wait for the cold experts: still ~1 ms per step, mostly at the start of an answer on a new topic. The scores'
  constants (half-life 300 steps, the weights of the old scores, the ranking and the prompt: `experts/placement.h`) come
  from the usage of 37 answers, not from a sweep of the speed.
- The whole Radeon VII (`NEMOCHONK_RVII_PER_BLOCK=`) and more experts per block on the RTX 3090 with the present code.
- Humming's w1 of the hot experts (1.1 ms per step, ~41 µs per block for 12 experts against ~24 µs for the bytes): a
  kernel of its own on the tensor cores, at most ~4 % per step.
- The retrieval test at 100k+ tokens (`--answer-tokens 400`).
- The Radeon VII's kernel: 25-40 µs fixed per request and 3.6-4.0 µs per job, at most ~2 times as fast is left
  (`rvii_experts/README.md`). It waits for the CPU now, which takes ~4 times as long. After overclocking the CPU and the
  RAM, measure the split again (`NEMOCHONK_STATS=2000`), and then also a kernel for jobs of 2 tokens (four agents: 24 % more
  jobs than needed now).
- The Radeon VII has ~150 µs per block to spare: in prompts it does nothing yet. Its 132 experts per block are streamed to
  the RTX 3090 with the others; computing them there would save up to a third of the copies over PCIe. Not investigated.
- The CPU: w1's rows are read whole (only w2's zero rows are skipped).
- Images: the tower in CUDA graphs or with int8 weights (~0.6 s for 1540 x 1540 pixels, the copies over PCIe overlap);
  several images of a request in one batch are already encoded together (up to `NEMOCHONK_VISION_PATCHES`).
- Prompts: with chunks of 4096 tokens, the copies over PCIe took longer than the GPU's work (3.3 s against 2.6 s for
  12.7k tokens). Not profiled since the chunks have 8192 tokens.
- Several requests: the RAM's bandwidth limits them (README.md, "Parallel requests"), so only more experts on the GPUs
  or fewer bytes per expert would help. While a prompt is read next to an answer, its tokens could get chunks of a size
  that follows the waiting time, instead of every 32nd step.
