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
  int4 was too inaccurate and 6 bits slower than int8 on the RTX A4000s (`../vllm-rtx-a4000-nemochonk/changelog.md`).
- The wait for the cold experts: still ~1 ms per step, mostly at the start of an answer on a new topic. The scores'
  constants (half-life 300 steps, the weights of the old scores, the ranking and the prompt: `../vllm-mistral5/experts/placement.h`) come
  from the usage of 37 answers, not from a sweep of the speed.
- The whole Radeon VII (`NEMOCHONK_RVII_PER_BLOCK=`) and more experts per block on the RTX 3090 with the present code.
- Humming's w1 of the hot experts (1.1 ms per step, ~41 µs per block for 12 experts against ~24 µs for the bytes): a
  kernel of its own on the tensor cores, at most ~4 % per step.
- The retrieval test at 100k+ tokens (`--answer-tokens 400`).
- The Radeon VII's kernel: 25-40 µs fixed per request and 3.6-4.0 µs per job, at most ~2 times as fast is left
  (`rvii_experts/README.md`). It waits for the CPU now, which takes ~4 times as long. After overclocking the CPU and the
  RAM, measure the split again (`NEMOCHONK_STATS=2000`), and then also a kernel for jobs of 2 tokens (four agents: 24 % more
  jobs than needed now).
- The CPU: w1's rows are read whole (only w2's zero rows are skipped). A decode step's experts from the RAM are read at its
  bandwidth (64-66 of 68 GB/s), so only fewer bytes or more of them in the L3 caches help:
  - **Parallel requests and the prediction:** the default (`NEMOCHONK_PREDICT=0`) was decided on single requests. With four
    agents the CPU computes ~10 experts per block instead of ~4, and within one start the prefetch gave 217 and 224 against
    210-211 t/s in total. Compare `concurrent_agents --depth 16000 --agents 4` over 3 + 3 alternating starts.
  - The prefetch (`NEMOCHONK_PREDICT=1`, README.md, "The CPU's experts in the L3 caches") shortens the CPU's part, but the
    GPU's part (the next block's router and `../vllm-mistral5/experts/predict.cu` on a second stream in the CUDA graphs) costs about as
    much: edits 2 % slower across starts. Profile what that part costs in the graph (the kernels, the joins of the
    streams), and make it cheaper, e.g. one kernel for the router's top 10 of the few tokens instead of a GEMM and a
    ranking of 512 experts on one SM. Only then is the rest of this worth it.
  - It finds 47-48 % of the CPU's experts, and 33-34 % of the prefetched ones are used. The prediction takes each token's
    top 10 (`../vllm-mistral5/experts/predict.cu`); try fewer or more, and prefer the experts that several tokens share.
  - With several requests, up to 60 experts are predicted, more than a CCX's L3 cache holds of them (16 MB, ~0.4 MB per
    expert): the last ones read can push out the most probable ones. Four agents: 198-224 t/s with the prefetch, 210-211
    without (the first run of each start slower). Limit the prefetch to what the cache holds, and measure more runs.
  - The split between the CPU and the Radeon VII fits one line to all of the CPU's experts, prefetched or not; it could
    give the CPU the prefetched ones and the Radeon VII the others.
- Images: the tower in CUDA graphs or with int8 weights (~0.6 s for 1540 x 1540 pixels, the copies over PCIe overlap);
  several images of a request in one batch are already encoded together (up to `NEMOCHONK_VISION_PATCHES`).
- Prompts: with chunks of 8192 tokens, the RTX 3090's own work is the limit now (40 fewer copied experts per block: 1 % less
  time), with 1500-4000 tokens still partly the copies (README.md, "Prompts on the Radeon VII"). Not profiled by kernels since
  the chunks have 8192 tokens.
- Several requests: the RAM's bandwidth limits them (README.md, "Parallel requests"), so only more experts on the GPUs
  or fewer bytes per expert would help. While a prompt is read next to an answer, its tokens could get chunks of a size
  that follows the waiting time, instead of every 32nd step.
