# Changelog

## 2026-12-21 (2): the GPU's side, from the RTX A4000s

The vLLM image (`agx_int8.py`, `agx_offload.py`); tested only on the RTX A4000s (`../vllm-rtx-a4000-nemochonk/changelog.md`).

- Fixed: the router of the next block's prediction (`NEMOCHONK_PREDICT`) used the same counters of the split kernel's parts as the
  kernels of the main stream, and on the RTX A4000s it ran at the same time as some of them (the sparse attention's qkv), so that their
  sums could be wrong; it has its own now. No wrong answers were seen. The prediction is off by default here.
- New switches, off by default here: `NEMOCHONK_HOT_EARLY=1` (the hot experts on another stream next to the mixer) and
  `NEMOCHONK_INT8_LATENT=1` (the latent projections in int8). `NEMOCHONK_INT8_OPROJ` changes nothing with one GPU, whose GDP `o_proj`
  was converted already.

## 2026-12-21: the CPU's experts in the L3 caches

The vLLM image, shared with `../vllm-rtx-a4000-nemochonk`; the Radeon VII's worker is unchanged. README.md, "The CPU's experts in
the L3 caches".

- First run here of the CPU kernel of 2026-12-20 (part 2): 266 instead of 320 µs per expert and token on one thread, a decode step's
  request at the RAM's bandwidth (4 experts x 3 tokens: 203 instead of 215 µs). Edits 13.56 instead of 13.74 ms per step (3 and 4
  starts), chat the same.
- The prediction of the next block's experts (`NEMOCHONK_PREDICT=1`) also works with one GPU: the server gets a board of its own with
  lists per L3 cache (8 instead of 4 lists, for the 8 CCXs of the 3970X), and leaves out the Radeon VII's experts. Within one start,
  the CPU's prefetch made decode steps 1-4 % shorter; across starts, with the GPU's part of the prediction, edits were 2 % slower
  (13.83 against 13.56 ms over 7 and 3 starts) and chat the same. **Off by default.** The same quality (retrieval 88/88, identical
  answers).
- The prefetch reads w1 of all predicted experts first, then their w2: more of it is used when the next request comes early
  (offline 2-9 % less time per request at 150-250 µs of idle time, the same at 400 µs; with two servers 1-3 %).
- `NEMOCHONK_STATS`: the prediction's hit rates count only the CPU's experts, not the Radeon VII's.
- New for tests: `NEMOCHONK_PREDICT_SWITCH=1` switches the prefetch of one GPU's server between requests.
- Not run on the RTX A4000s yet: with tensor parallelism, only the order of the prefetch and the number of lists have changed.

## 2026-12-20 (3)

Both images. A worker of the version before serves only the decode steps of the new vLLM image, and the other way round.

- The Radeon VII computes its experts of prompt chunks too, with batched kernels of its own (`rvii_experts/prompt.h`,
  `experts/rvii_prompt.h`): prompts 3298 instead of 2662 t/s at 6.4k tokens, 4575 instead of 3839 t/s at 32k, 4489 instead of
  3947 t/s at 100k; 9-25 % faster next to the working embedding pair.
- `agx_share.py` splits the experts of a chunk between the CPU, the Radeon VII and the copies to the GPU by the measured
  times of all of them. Also used on the RTX A4000s (without the Radeon VII), where it has not been run yet.
- An image of 1280 x 960 pixels: 1.4 s for the whole answer on a warm server (2.1-2.8 s before).
- Fixed: after a restart of the worker, the CPU server used the old table of its experts, so that answers could be wrong.
- First run here with the CPU's share of 2026-12-20 (below): prompts 21-25 % faster at 32k-100k tokens than before it.

## 2026-12-20 (2)

Only the Radeon VII's worker (`rvii_experts/`); the same protocol, so the vLLM image stays.

- One kernel per request instead of three, launched from the worker's own HSA queues: 45 instead of 96 µs for the requests of
  one answer, 115 instead of 328 µs for those of four agents.
- One queue per compute pipe, and the worker leaves a pipe on which its requests wait for the embedding pair: 70 µs instead
  of 3.6 ms while the pair works. Mistral next to the working pair: 13.9 instead of 19.1 ms per step, four agents 184-209
  instead of 118-131 t/s.
- With the pair idle, no difference: the CPU takes ~4 times as long as the Radeon VII now.
- New: `agx_ai/vllm/nemochonk/rvii_replay.py` records the served model's requests and replays them on a worker.

## 2026-12-20

Measured here; the image is shared with `../vllm-rtx-a4000-nemochonk`, where it was tested the same day, with
`max-num-seqs: 4`. Details in README.md.

- Up to 4 requests at once (`max-num-seqs: 4`): four agents 182-186 instead of 102 t/s in total, one request as fast as
  before. A prompt next to answers gets a chunk every 32nd step (`prefill-schedule-interval`).
- Fixed: rows of two cache blocks mixed in the VRAM's copy of the K/V (since 2026-12-19, also with one request).
- Everything together: chat 138-139 t/s, edits 233-234 t/s, prompts 3114-3116 t/s at 32k, 1.04M tokens in 512 s (642 s
  before).
- Prompt chunks of 8192 tokens and 92 instead of 104 experts per block in the VRAM: prompts 14-17 % faster (3211 t/s at
  32k, 3335 t/s at 100k), decode steps less than 1 % longer.
- `NEMOCHONK_DRAFTS=2,3` with `NEMOCHONK_DRAFT_COST=0.21`: edits 218 -> 228-236 t/s. Works next to several requests now:
  the third draft only while one runs.
- The polling thread of the idle CPU server: 20 -> 3 % of a core.
- Measured: no effect of less Python work per step in vLLM (removed again), of more than 16 CPU threads, also with 4
  requests, or of `mistral_common`'s grammar.
- Not run on this machine yet, and not in the numbers above: in prompts, the CPU gets only the tokens of a chunk that its
  experts need, and its share follows measured costs (`agx_share.py`, corrected by the measured times on each machine).
  +12-15 % at 32k-100k tokens on the RTX A4000s (`../vllm-rtx-a4000-nemochonk/README.md`).
- Not run on this machine yet: the CPU kernel is bit-identical and takes 20-35 % less time per expert in the L3 cache
  (`../vllm-rtx-a4000-nemochonk/README.md`, "The CPU kernel, part 2").
- Not run on this machine yet: the jobs of the CPU server are in lists per L3 cache (`BoardList`). Only with tensor parallelism
  (`NEMOCHONK_PREDICT`, off by default); with one GPU, the server's path has not changed.

## 2026-12-19 (3)

Not run on this machine until 2026-12-20.

- Fixed: with `NEMOCHONK_ADAPT` (on by default), replacements of experts in the VRAM could be put in place in the wrong order,
  which wrote weights over other data in the VRAM and broke all later answers until a restart. Seen once on the RTX A4000s
  with more frequent replacements (`../vllm-rtx-a4000-nemochonk/README.md`).
- New, off by default here: `NEMOCHONK_DRAFTS=2,3`, a third drafted token while nearly all are accepted (TODO.md).

## 2026-12-19 (2)

- Fixed: a possible crash at the first request with `NEMOCHONK_KV_VRAM` (on by default): the kernel that writes the K/V rows
  overflowed an int32 if the copy in the VRAM was 2-32 GiB from the rows in the RAM. Seen on the RTX A4000s
  (`../vllm-rtx-a4000-nemochonk/README.md`), not here. The change has not been run on this machine.

## 2026-12-19

- The cold experts start before the block's mixer (the latent MoE reads the block's input): chat 90.0 -> 121.3 t/s, edits
  101.3 -> 140.8 t/s.
- The experts on both GPUs follow the conversation (`NEMOCHONK_ADAPT`, `experts/placement.cu`): 13.7 instead of 18.7 ms per
  step in long answers. All experts in the RAM (+9.4 GiB, `mem_limit` 92g), shared with the Radeon VII's worker (protocol
  version 3: both images have to be updated together).
- Kernels, part 3 (README.md): the recurrence with the kernels around it 38.6 -> 6.5 µs per layer, split-K for the small
  projections, only the nonzero neurons' rows of the hot experts' w2, the indexer's scores and top-k, the K/V of the latest
  64k tokens in the VRAM too. Prompts: the copies of the cold experts overlap with the mixer.
- Fixed: the recurrence in steps of one token (only without drafts) was wrong since 2026-12-18.
- vLLM's threads stay off the expert threads' cores, which are on all four CCDs now.
- All together: chat 141-147 t/s, edits 222 t/s, 166-180 t/s at 32k, prompts 2808-2841 t/s at 32k, 1M tokens in 642 s instead
  of 27-31 min; the quality as before.

## 2026-12-19 (shared code, measured on the RTX A4000)

Developed at the same time as the above and merged with it; not yet measured here. Details in
`../vllm-rtx-a4000-nemochonk/README.md`.

- The CPU kernel's w2: bit-identical, 1.3-1.7x as fast from the L3 cache.
- Off by default here: experts computed by the GPU straight from RAM (`NEMOCHONK_DIRECT`), the measured places in RAM
  (`NEMOCHONK_PLACE`; the Radeon VII's experts then do not follow the conversation, as its worker expects the experts in
  order). Only with tensor parallelism: CPU servers that share their jobs (`NEMOCHONK_STEAL`).
- `agx_ai.benchmark.vllm.expert_usage`: the experts' usage per conversation, and rankings judged on unseen ones.

## 2026-12-18 (shared code, measured on the RTX A4000, 3)

- The indexer's top-k: in rows of at least 131072 positions, the positions of the first pass's threshold bin are kept
  (up to 32768), so that the second and third passes and the counts read only those: three reads of the scores instead
  of five, identical selections, 1.25-1.6x in prompt chunks and 1.35x per decode layer at 1M positions (RTX A4000). Not
  yet measured here.
- `experts/bench_server.cpp`: the CPU server through the decode steps' doorbell (the old timing through
  `nemo_server_wait` included its 20 µs sleeps), one server per GPU with `;`.
- `agx_draft.py`: with TP, the drafted rows balanced between the GPUs in int8 (one GPU: unchanged).

## 2026-12-18 (shared code, measured on the RTX A4000)

- The indexer: prompt chunks and the decode steps of one request scored by a Triton kernel on the tensor cores straight
  from the int8 key pages (no BF16 copy of all keys per chunk and layer; the same selections but for rare swaps at the threshold), the CUDA
  decode kernel
  without its 32-way bank conflicts, the top-k's bin search in two levels: 3.6-4.6x for prompt chunks at 1M positions,
  18.8 -> 6.7 ms per decode step at 1M positions (RTX A4000, ../vllm-rtx-a4000-nemochonk). Not yet measured here.
- The CPU kernel's w1: two blocks of inputs per load (1.37-1.49x per thread in isolation).
- `agx_vision.stream_tower` returns when the tower has no weights (`language-model-only`).

## 2026-12-18

- The Radeon VII's wait under the embedding pair's load: not a wait in front of the pair's kernels, but the worker's own
  kernels ~2.3 times as long on the 20 units that the pair leaves free (the stages timed with HIP events). Queue and
  wave priorities, blit copies, registers instead of LDS and a decode without the table did not help; smaller tiles
  (16 rows of w1, 32 of w2 per workgroup) are 9-12 % faster in the worker's benchmark, with the same results, but no
  faster end to end (83.1 / 86.1 vs 82.7 / 83.9 t/s under load). The pair on 30 instead of 40 units while Mistral
  generates: Mistral ~2.5 % faster (within the noise), the pair ~24 % slower, so it stays at 40.
- The cold experts of a decode step split between the CPU and the Radeon VII by measured times (straight lines fitted
  to the last ~100 requests, the old fixed costs as their prior; `NEMOCHONK_SPLIT=fixed` for the old split), and the
  embedding pair's compute units switched by Mistral's load (40 of 60 while it generates, all otherwise:
  `../vllm-radeon-vii/cu_switch.c`, counter `/dev/shm/nemochonk-busy`). Chat with the pair under load 79 -> 82.4 t/s
  on average with the measured split and the fixed mask, 80.0 t/s with both (4 runs each, ±5 %); with the pair idle
  91-97 t/s in all variants; the
  pair alone 4356-4371 -> 5526-5574 t/s (64 x 500 tokens), reranking 2.1 -> 1.7 s. The worker's protocol is version 2
  (`done_ns`): both images together.
- The default reasoning effort is `high` (the checkpoint's `tekken.json`), not `low` as the README said.
- Images: the Pixtral tower with the weights of its 30 layers in pinned RAM (`agx_vision.py`), copied to the RTX 3090
  layer by layer; 16 images per request, ~0.6 s of tower for 1540 x 1540 pixels, 34 MiB more VRAM at rest, peak 22764
  MiB with the largest images. The model has no video input. Pinned buffers of exactly their size (the token embedding:
  1.5 instead of 2 GiB of locked RAM).
- The Radeon VII shared with the embedding pair in its variant with the weights in RAM (`uv run agx-ai start` starts it
  first): 132 experts per block instead of 172, chat 92.1 t/s (99.2-99.6 with the whole card), 76 t/s while the pair works
  without a pause on its 40 compute units.
- MTP with 2 drafted tokens instead of 3: chat 91.5-93.0 -> 98.9-101.2 t/s, prompts at 32k 1985 -> 2201-2205 t/s (fewer
  cold experts per step, 40-42 % instead of 29 % accepted); the edit test 3 % slower. Not adopted: the CPU's threads
  spread over the four CCDs (no faster, prompts 3-4 % slower), one copy per request on the Radeon VII (4-token requests
  ~20 µs slower).
- Kernels, part 2: the Gated DeltaProduct's `wqkv_gate` in int8 too (the router rule had skipped it; 3.46 GiB less VRAM
  in all), the decode steps' recurrence in a kernel of its own (bit-exact, 2.1x as fast), no huge pages for the host
  buffers (starts of over 10 min with fragmented RAM, now 14-22 s for the experts), 104 experts per block on the RTX 3090:
  chat 80.2 -> 93.3 t/s, generation at 32k 85.6 -> 94.5 t/s (same session); a 1045046-token prompt in 31 min (563 t/s)
  with a peak of 22957 MiB of VRAM (23283 MiB before with 88 experts per block).
- Kernels: the dense layers in int8 (Triton for decode steps, 1.9 GiB less VRAM), MTP drafts from the 32768 most
  frequent tokens, 88 instead of 64 experts per block on the RTX 3090, the Radeon VII's kernels with FP16 dot products
  (20-25 % faster), the CPU's experts in 2-16 parts: chat 64.7 -> 81.0 t/s, generation at 32k 65.4 -> 86.8 t/s (same day,
  [README](README.md#kernels-2026-12-18)); quality unchanged against the exact reference.
- The context: 1048576 tokens with the sparse attention's K/V in pinned RAM (as fast as 262144 in VRAM; 1M in VRAM: chat
  -12 %), 64 experts per block on the RTX 3090 for the desktop's headroom; retrieval 88/88 at 9k and 33k, needles right
  up to 1037380 tokens.
- Benchmarks: Mistral's `reasoning_effort` instead of `chat_template_kwargs`, `quality_http.py --answer-tokens`.

- The configuration: Mistral's fork on Ampere, the experts outside the VRAM (CPU, RAM, Radeon VII), the indexer's CUDA
  kernels, int8 KV cache, CUDA graphs, the token embedding in RAM.
- The exact reference (PyTorch, experts dequantized on the GPU): ~1 s per token; the fast path: mean KLD 0.0004-0.001
  against it.
- Eager mode with MTP: 15-20 t/s; CUDA graphs: 27-38 t/s; the decode ranking: 38-43 t/s; the Radeon VII (whole): 51-56
  t/s; 80 experts per block on the RTX 3090 and 262144 tokens: 53-58 t/s in chat, 64 t/s at 126k tokens; prompts ~1200
  (5k) and ~1700 t/s (126k).
