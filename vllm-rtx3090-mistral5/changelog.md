# Changelog

## 2027-01-01: vLLM v0.36.0

The image tag `v0.36` instead of `latest`: the same fork and `nemochonk.patch` on vLLM v0.36.0 instead of the nightly `0.35.0rc1.dev1031` of
2026-12-15, 24 commits later ([`../vllm-mistral5`](../vllm-mistral5/README.md#image)). v0.36.0 itself does not have the model, so the image
of its own stays. The settings are unchanged. Quick comparison (the `update-vllm` skill), not comparable with the README's numbers:

| | 0.35.0rc1.dev1031 | v0.36.0 |
|---|---|---|
| Chat | 135.5 t/s | 140.7 t/s |
| 32k tokens of context: prompt / generation | 4233 / 162.8 t/s (64.7 % of the drafts accepted) | 4415 / 155.1 t/s (60.3 %) |
| Code edit: prompt / generation | 1637 / 227.9 t/s | 1713 / 238.8 t/s |
| Peak VRAM of the server | 19612 MiB after the start, 19654 MiB later | the same |
| Retrieval at 8k tokens | 44/44 | 44/44, the same answers, mean KLD 0.0010, 12 of 1882 top tokens changed |

The speeds are one run each and not quite under the same conditions: the old image's was the first after its start, with 6 cores
used by other programs, the new one's the fourth, with 2.7 cores. Nine other runs were discarded, as jobs of
other programs ran at the same time, in most of them on 19-60 cores: this configuration's CPU experts make it sensitive to that (chat
40-128 t/s). So there is no sign of a regression, but a difference of a few percent would not have been seen.

## 2026-12-22 (2): from the RTX A4000s

The vLLM image; tested only on the RTX A4000s (`../vllm-rtx-a4000-mistral5/changelog.md`, 2026-12-22 (7) and (8)).

- On by default here too: kernels for the small operations of decode steps (`NEMOCHONK_STEP_KERNELS=1`: the indexer's top-k in one launch
  and its LayerNorm), with the same selections, and the Gated DeltaProduct's norm without a copy.
- With `NEMOCHONK_HOT_EARLY=1` (off here), decode steps also add the CPU's experts and project the sum next to the mixer
  (`NEMOCHONK_HOT_FINISH=1`): 2 % shorter steps there. Worth a test here, with `NEMOCHONK_HOT_EARLY=1`.
- On by default here too: the Gated DeltaProduct of prompt chunks over 4096 tokens at a time (`NEMOCHONK_GDP_PART`; 0: all at once).
  There, the peak of the VRAM with chunks of 8192 tokens was 300 MiB lower, and prompts 0.7 % slower. That VRAM could take ~90 more hot
  experts here.
- `NEMOCHONK_PUSH=1`: the all-reduces of prompt chunks too. It does nothing with one GPU.

## 2026-12-22: the directory renamed

From `vllm-rtx3090-nemochonk` to `vllm-rtx3090-mistral5`, as well as the container of vLLM and the Compose project. The kernel caches are
in volumes with the name of the project, so the first start compiles the kernels again. The labels of the benchmark
results before this have the old name.

## 2026-12-22: from the RTX A4000s

The vLLM image; tested only on the RTX A4000s (`../vllm-rtx-a4000-mistral5/changelog.md`).

- `NEMOCHONK_PUSH=1` (`agx_push.py`, `../vllm-mistral5/experts/push.cu`): small all-reduces and all-gathers between two GPUs. It does nothing with
  one GPU.
- The indexer's top-k skips most scores of prompt chunks from 131072 positions on, with the same selections (`NEMOCHONK_TILES=1`, on by
  default here too): a prompt of 1M tokens 8 % faster there.
- `NEMOCHONK_HOT_EARLY=1` (off here) also launches the first hot experts of a prompt chunk before the host prepares the CPU's share.

## 2026-12-21 (3): from the RTX A4000s again

The vLLM image (`agx_int8.py`, `agx_offload.py`, `nemochonk.patch`'s `moe.py`); tested only on the RTX A4000s
(`../vllm-rtx-a4000-mistral5/changelog.md`). Nothing changes here by default.

- New switches, off by default: `NEMOCHONK_HOT_BLOCKS` (the hot experts per block; not with the Radeon VII's worker, whose
  `rvii_prepare.py` assumes `NEMOCHONK_HOT` in all blocks), `NEMOCHONK_FUSE=1` (the router and the latent down-projection in one
  launch, the same sums) and `NEMOCHONK_MEMORY=s` (PyTorch's peaks of the VRAM in the log).
- The test of the split kernel's counters used `torch.device("cuda")` as the key, which the kernels look up as `cuda:0`; it was
  skipped on computers without CUDA in the test environment, and would have failed with it.

## 2026-12-21 (2): the GPU's side, from the RTX A4000s

The vLLM image (`agx_int8.py`, `agx_offload.py`); tested only on the RTX A4000s (`../vllm-rtx-a4000-mistral5/changelog.md`).

- Fixed: the router of the next block's prediction (`NEMOCHONK_PREDICT`) used the same counters of the split kernel's parts as the
  kernels of the main stream, and on the RTX A4000s it ran at the same time as some of them (the sparse attention's qkv), so that their
  sums could be wrong; it has its own now. No wrong answers were seen. The prediction is off by default here.
- New switches, off by default here: `NEMOCHONK_HOT_EARLY=1` (the hot experts on another stream next to the mixer) and
  `NEMOCHONK_INT8_LATENT=1` (the latent projections in int8). `NEMOCHONK_INT8_OPROJ` changes nothing with one GPU, whose GDP `o_proj`
  was converted already.

## 2026-12-21: the CPU's experts in the L3 caches

The vLLM image, shared with `../vllm-rtx-a4000-mistral5`; the Radeon VII's worker is unchanged. README.md, "The CPU's experts in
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
  `../vllm-mistral5/experts/rvii_prompt.h`): prompts 3298 instead of 2662 t/s at 6.4k tokens, 4575 instead of 3839 t/s at 32k, 4489 instead of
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

Measured here; the image is shared with `../vllm-rtx-a4000-mistral5`, where it was tested the same day, with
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
  +12-15 % at 32k-100k tokens on the RTX A4000s (`../vllm-rtx-a4000-mistral5/changelog.md`).
- Not run on this machine yet: the CPU kernel is bit-identical and takes 20-35 % less time per expert in the L3 cache
  (`../vllm-rtx-a4000-mistral5/changelog.md`, "The CPU kernel, part 2").
- Not run on this machine yet: the jobs of the CPU server are in lists per L3 cache (`BoardList`). Only with tensor parallelism
  (`NEMOCHONK_PREDICT`, off by default); with one GPU, the server's path has not changed.

## 2026-12-19 (3)

Not run on this machine until 2026-12-20.

- Fixed: with `NEMOCHONK_ADAPT` (on by default), replacements of experts in the VRAM could be put in place in the wrong order,
  which wrote weights over other data in the VRAM and broke all later answers until a restart. Seen once on the RTX A4000s
  with more frequent replacements (`../vllm-rtx-a4000-mistral5/changelog.md`).
- New, off by default here: `NEMOCHONK_DRAFTS=2,3`, a third drafted token while nearly all are accepted (TODO.md).

## 2026-12-19 (2)

- Fixed: a possible crash at the first request with `NEMOCHONK_KV_VRAM` (on by default): the kernel that writes the K/V rows
  overflowed an int32 if the copy in the VRAM was 2-32 GiB from the rows in the RAM. Seen on the RTX A4000s
  (`../vllm-rtx-a4000-mistral5/changelog.md`), not here. The change has not been run on this machine.

## 2026-12-19

- The cold experts start before the block's mixer (the latent MoE reads the block's input): chat 90.0 -> 121.3 t/s, edits
  101.3 -> 140.8 t/s.
- The experts on both GPUs follow the conversation (`NEMOCHONK_ADAPT`, `../vllm-mistral5/experts/placement.cu`): 13.7 instead of 18.7 ms per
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
`../vllm-rtx-a4000-mistral5/changelog.md`.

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
- `../vllm-mistral5/experts/bench_server.cpp`: the CPU server through the decode steps' doorbell (the old timing through
  `nemo_server_wait` included its 20 µs sleeps), one server per GPU with `;`.
- `agx_draft.py`: with TP, the drafted rows balanced between the GPUs in int8 (one GPU: unchanged).

## 2026-12-18 (shared code, measured on the RTX A4000)

- The indexer: prompt chunks and the decode steps of one request scored by a Triton kernel on the tensor cores straight
  from the int8 key pages (no BF16 copy of all keys per chunk and layer; the same selections but for rare swaps at the threshold), the CUDA
  decode kernel
  without its 32-way bank conflicts, the top-k's bin search in two levels: 3.6-4.6x for prompt chunks at 1M positions,
  18.8 -> 6.7 ms per decode step at 1M positions (RTX A4000, ../vllm-rtx-a4000-mistral5). Not yet measured here.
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
  [README](#kernels-2026-12-18)); quality unchanged against the exact reference.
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

## Earlier sections of the README

The results of earlier configurations and experiments, moved from [`README.md`](README.md) on 2026-12-21 so that it
describes only the current configuration. The sections are in the order in which they were in the README.

## The worker's wait under load (2026-12-18)

Superseded by [One kernel per request on the Radeon VII](README.md#one-kernel-per-request-on-the-radeon-vii-2026-12-20): the worker did also wait in front of
the pair's kernels, on two of the four compute pipes.

Where the Radeon VII's longer answers under the pair's load come from. The worker alone (Mistral stopped), with the
time of each stage from HIP events, requests of 4 tokens as in the decode steps (each with 3 or 10 random experts, ~12
or ~40 jobs), the client counting its requests in `/nemochonk-busy` like the CPU expert server, so that the pair is on
its 40 units; under load as above. Medians of 400 requests, µs:

| Worker | Pair idle: 4 x 3 / 4 x 10 | Pair under load: 4 x 3 / 4 x 10 |
|---|---|---|
| Before | 181 / 427 (copies 14, w1 189, w2 201, copy back 9 for 4 x 10) | 411-465 / 900-997 (copies 19-44, w1 397-439, w2 433-484, copy back 11-16) |
| Highest queue priority (`hipStreamCreateWithPriority`) | 181 / 427 | 403 / 944 |
| Copies by blit kernels (`HSA_ENABLE_SDMA=0`) | 181 / 426 | 411 / 988 |
| Only on the 20 units that the pair leaves free (`hipExtStreamCreateWithCUMask`) | 378 / 978 | 424 / 1100 |
| Wave priority in the kernels (`s_setprio 3`) | 182 / 427 | 415 / 996 |
| w1 without its arithmetic (only the loads; w1 alone, 4 x 3 / 4 x 10) | w1 39 / 84 instead of 73 / 189 | w1 95 / 187 instead of 181 / 434 |
| **Smaller tiles: 16 rows of w1 and 32 of w2 per workgroup** (adopted) | **165 / 391** | **370-375 / 870-872** |
| Larger tiles (64-128 rows) or a chunk of 1024 or 256 neurons | 208-521 / 520-1209 | 1.1-3.0 times as long |
| x and h in registers instead of LDS | 206 / 516 | 510 / 1323 |
| E2M1 decoded without the table (the nibble's bits as an FP16 subnormal or normal times 2^14) | 192 / 473 | 442 / 1061 |
| The pair on 30 units while Mistral generates | 182 / 427 | 389 / 713 |
| The pair on 20 units while Mistral generates | 181 / 427 | 356 / 613 |

So the worker does not wait in front of the pair's kernels: its own kernels take ~2.3 times as long. They are limited
by the compute units, not by the HBM: on the 20 free units alone, the pair's load costs them only ~10 % (378 -> 424,
978 -> 1100 µs), and they are almost as fast there as on all 60 units under load, so the waves that land on the
pair's 40 units add little. Even the loads alone slow down as much. Priorities of the queue or the waves do not help
(the pair's waves keep their units), and neither do the copies (14-48 µs under load, varying between runs with either
setting, ~5 % of the time). Smaller tiles are 9-12 % faster idle and under load, with the same results (each row's
sum is unchanged); they need fewer registers (28 instead of 53 in w1, 30 instead of 46 in w2), so that 9 and 8 instead
of 4 and 5 waves fit per SIMD, which probably hides more of the loads' latency. What else is left: fewer units for the pair while Mistral generates, or kernels that need fewer units per
byte (the TODO's single kernel per job).

The pair on 30 instead of 40 units while Mistral generates, alternating, the new worker (chat test under load as above;
the pair's tests while Mistral generates requests of 400 tokens without a pause):

| Pair's units while Mistral generates | Mistral chat, pair under load | Pair: embeddings 64 x 500 tokens | Pair: rerank 20 chunks |
|---|---|---|---|
| **40** (default) | 83.7 / 84.8 t/s | 4317 / 4324 t/s | 2.06-2.26 s (once 2.90 s) |
| 30 | 87.1 / 85.7 t/s | 3320 / 3295 t/s | 2.68-2.94 s |

Mistral would gain ~2.5 %, within the noise of single runs, for a quarter of the pair's speed, so the pair keeps 40
units (`EMBEDDING_CU_LAST` of the pair's compose file sets it).

The smaller tiles end to end, alternating with the old worker image (chat under the pair's load, 40 units): 75.5 (one
request at 57 t/s), 83.1 and 86.1 t/s against 82.7 and 83.9 t/s with the old tiles. With the pair idle, alternating too:
93.2 and 94.0 against 91.6 and 92.4 t/s (the worker's request counter checked in each run). No difference beyond the
noise: the split by measured times gives the faster Radeon VII only a little more work. Neither 10 % (tiles) nor 24 %
(30 units for the pair) less latency of the worker under load moved chat by more than ~2.5 %, so the worker's latency is
no longer what limits Mistral there.

## Kernels (2026-12-18)

Profile of a decode step before these changes (torch profiler, 122 steps of 4 tokens, ~34.5 ms each; 64 experts per
block on the RTX 3090):

| Part | ms per step | Note |
|---|---|---|
| Waiting for the CPU and the Radeon VII | 8.4 | the cold experts of 29 blocks |
| Dense layers in BF16 | ~9 | ~6 GiB of weights read per step |
| lm_head | ~7 | 262144 x 3072 BF16, read 5 times per step (the target and the MTP drafts) |
| Humming MoE GEMMs (the hot experts) | 1.7 | |
| Gated DeltaProduct | 1.0 | |
| The rest (attention, indexer, norms, small kernels, gaps) | ~5 | |

The changes, in this order:

- **The dense layers in int8** ([`agx_int8.py`](../agx_ai/vllm/nemochonk/agx_int8.py), `NEMOCHONK_INT8`): 86 layers
  incl. the lm_head converted after loading (one FP32 scale per row and 128 inputs; int8 -> BF16 is exact, the sums in
  FP32), 1.9 GiB less VRAM. Decode steps (up to 16 rows): one Triton kernel (16-row tiles, 32 or 64 columns, 128 inputs
  per step, 5 stages, no split-K); prompt chunks: the weight dequantized into a reused BF16 workspace and cuBLAS. The
  router (FP32), the convolution, the small projections (N <= 3072 and K <= 1536: 3072 x 1536 took 0.55 times the
  speed of BF16) and anything below 4M elements stay in BF16. The lm_head's FP32 logits come from the same kernel
  (`logits_processor.py` patched). In CUDA graphs over 40 distinct weights (4 rows): 3072 x 12288 1.74x, 4096 x 3072
  1.16x, 3072 x 4096 1.11x, 4608 x 3072 1.19x, 18432 x 3072 1.83x, the lm_head 1.92x as fast as BF16.
- **MTP drafts from the 32768 most frequent tokens** ([`agx_draft.py`](../agx_ai/vllm/nemochonk/agx_draft.py),
  [`draft_vocab.txt`](../vllm-mistral5/draft_vocab.txt) from the model's own answers with
  [`agx_ai.vllm.draft_vocab`](../agx_ai/vllm/draft_vocab.py), `NEMOCHONK_DRAFT_VOCAB=file:n`, empty for the whole
  vocabulary): the drafter needs only the argmax, and the target verifies every token, so the output is the same.
- **88 experts per block on the RTX 3090** (`NEMOCHONK_HOT`, `RVII_HOT`) in the VRAM that int8 freed.
- **The Radeon VII's kernels** with FP16 dot products: 20-25 % less time per request
  ([`rvii_experts/README.md`](rvii_experts/README.md)).
- **The CPU's experts in 2-16 parts** ([`../vllm-mistral5/experts/server.cpp`](../vllm-mistral5/experts/server.cpp)): an expert was 2 jobs of half its
  neurons, so a decode step's ~6 CPU experts of a block kept only 12 of the 16 threads busy, each at ~4-5 GB/s. Now a
  step's experts are split until there are at least 2 jobs per thread (6 experts: 8 parts, 48 jobs): 388 -> 324 µs per
  block.

The A/B (same day, `bench_http.py --tests chat depth --depth 6400 32000 --repeat 2 --long-requests 1
--chat-n-predict 256`, the Radeon VII whole):

| Variant | Chat | Generation at 6.4k / 32k | Prompt at 6.4k / 32k | CPU + Radeon VII per block |
|---|---|---|---|---|
| BF16 dense layers, draft vocabulary, 64 experts per block | 64.7 t/s | 64.5 / 65.4 t/s | 1582 / 1922 t/s | |
| int8, the whole vocabulary for drafts, 64 | 65.3 t/s | 59.5 / 71.2 t/s | 1600 / 1924 t/s | |
| int8 and the draft vocabulary, 64 | 70.1 t/s | 69.7 / 77.9 t/s | 1609 / 1921 t/s | 414 µs |
| the same, 88 experts per block | 72.7 t/s | 67.1 / 81.0 t/s | 1656 / 1989 t/s | 395 µs |
| + the Radeon VII's FP16 kernels | 74.2 t/s | 64.2 / 74.8 t/s | 1673 / 1981 t/s | 388 µs |
| **+ the CPU's experts in 2-16 parts** (default) | **81.0 t/s** | **81.1 / 86.8 t/s** | 1671 / 1983 t/s | 324 µs |
| the same with `NEMOCHONK_CPU_US` 35 (fewer experts to the Radeon VII) | 78.5 t/s | 80.0 / 87.3 t/s | 1654 / 1987 t/s | 295 µs |
| the same with `NEMOCHONK_CPU_US` 25 | 75.3 t/s | 76.7 / 75.7 t/s | 1670 / 1950 t/s | 315 µs |

The draft acceptance was 28-31 % in all of them. Quality against the exact reference: mean KLD 0.0005-0.0011, the top
token changed for 0.9-3.0 % of the tokens (the same as before the changes); against the path before them 0.0003-0.0014.
Prompt log-probabilities of ~2000 tokens over the whole vocabulary (~2 GiB of FP32 logits) no longer fit next to 88
experts per block (the engine dies with an out-of-memory error): the quality was measured with 64.

## Kernels, part 2 (2026-12-18)

Profile of a decode step after the changes above (81 steps of ~2.5 tokens, ~24.5 ms of GPU time each, 88 experts per
block):

| Part | ms per step | Note |
|---|---|---|
| A BF16 GEMM of 18432 x 3072, 32 per step | 4.3 | the Gated DeltaProduct's `wqkv_gate`: the int8 conversion skipped every layer with "gate" in its name (meant for the router) |
| Waiting for the CPU and the Radeon VII | 4.0 | 29 blocks |
| Other int8 layers | ~2.2 | ~550-700 GB/s |
| Humming MoE GEMMs | 2.2 | |
| Gated DeltaProduct recurrence | 1.1 | FLA's generic kernel |
| BF16 output and decay/beta projections | 1.2 | |
| lm_head (int8) | 0.96 | 838 GB/s: at the bandwidth |
| Indexer scores and sparse attention | 0.8 | |

The changes:

- **`wqkv_gate` in int8**: the router (`gate`, FP32) is matched by its exact name now; 113 instead of 81 layers, 3.46
  instead of 1.83 GiB less VRAM.
- **The recurrence of decode steps** ([`agx_gdp.py`](../agx_ai/vllm/nemochonk/agx_gdp.py), `NEMOCHONK_GDP`): FLA's
  kernel ran 1 warp per 32 rows of a head's 64 x 128 state (48 programs) and stored the whole state after each of the 12
  updates of 4 tokens (3 Householder steps each, the same slot 3 times). With 4 rows per program (384 programs), the
  state stored and the output computed only after a token's last update (q is zero in the others, and their outputs
  are not used): bit-exact, 19.5 instead of 41.3 µs per layer (32 layers in a CUDA graph). 2 rows: the same; 2-4 warps:
  slower and not bit-exact.
- **No transparent huge pages for the experts' and the K/V's host memory** (`NEMOCHONK_THP=0`): with the RAM fragmented
  (the checkpoint in the page cache, several starts), each 2 MiB fault of the 38 GiB arena waited for the kernel's direct
  compaction (over 1600 s of system time in 6 min): starts took over 10 min, and one failed to pin the experts
  (`Cannot map memory ... size of 0x991980 pages` in the kernel log). Without: the experts load in 14-22 s, with the
  same speed (huge pages: chat 92.4, generation 87.7 / 88.9 t/s; without: 88.6, 85.7 / 97.9 t/s; the CPU 304 µs per
  block without).
- **104 experts per block on the RTX 3090** in the freed VRAM: 21510 MiB idle after a start, a peak of 22957 MiB during a
  1045046-token prompt (31 min, 563 t/s; 23283 MiB before with 88 per block), at least 60 GB of RAM available
  throughout; 88 per block were 3-10 % slower.

| Variant (same session) | Chat | Generation at 6.4k / 32k | Prompt at 6.4k / 32k | CPU + Radeon VII per block |
|---|---|---|---|---|
| Before (commit 405d5fd, 88 per block) | 80.2 t/s | 75.5 / 85.6 t/s | 1645 / 1936 t/s | 312 µs |
| `wqkv_gate` in int8 + the recurrence kernel, 88 per block | 88.6-90.2 t/s | 81.0-85.7 / 86.2-97.9 t/s | 1605 / 1934-1941 t/s | 304-324 µs |
| **The same, 104 per block** (default) | **93.3 t/s** | **84.0 / 94.5 t/s** | 1671 / 1973 t/s | 273 µs |

Quality against the exact reference: mean KLD 0.0006-0.0017 (0.0005-0.0011 before; English rose the most, 0.0011 ->
0.0017), the top token changed for 1.1-3.0 % of the tokens, as before.

## MTP drafts, CPU threads and the Radeon VII's copies (2026-12-18)

Same session, the default above with 104 experts per block, `bench_http.py --tests chat depth --depth 6400 32000
--repeat 2 --long-requests 1 --chat-n-predict 256`, the variants alternating:

| Variant | Chat | Generation at 6.4k / 32k | Prompt at 6.4k / 32k | Draft acceptance | CPU + Radeon VII per block |
|---|---|---|---|---|---|
| MTP 3 (before) | 93.0 / 91.5 t/s | 87.3 / 89.6, 98.0 / 83.6 t/s | 1672 / 1657, 1986 / 1985 t/s | 29 % | 270-273 µs |
| **MTP 2** (default) | **98.9 / 101.2 t/s** | **94.8 / 97.4, 101.9 / 95.5 t/s** | 1679 / 1695, 2201 / 2205 t/s | 40-42 % | 222-225 µs |
| MTP 1 | 99.3 t/s | 94.5 / 91.6 t/s | 1403 / 2170 t/s | 56 % | 194 µs |

Every drafted token adds (token, expert) pairs to each MoE block of a step, which the CPU and the Radeon VII compute
while the RTX 3090 waits (19.3 pairs per block with 3 drafts, 14.5 with 2), and the third draft is accepted rarely. The
edit test (a file copied with a change, `--tests edit`, two runs each) favors 3 slightly: 115.4 / 115.3 against
112.2 / 111.8 t/s. The output is the same (the target verifies every token); the CUDA graph of 3 tokens is smaller
(21359 instead of 21363 MiB after a start), and prompts do not depend on it.

Not adopted:

- **The CPU's 16 threads spread over the four CCDs** (2 per CCX, `NEMOCHONK_CPUS=1-2,4-5,...,28-29` instead of `1-16`,
  which uses 2 CCDs): the CPU's share 12 % shorter (243-290 instead of 286-323 µs per block), but in three alternating
  runs each chat 95.3 vs 92.5 t/s, generation 87.7 / 98.3 vs 90.0 / 99.7 t/s and prompts 3-4 % slower (1590 / 1889 vs
  1640 / 1965 t/s). 24 threads (spread or `1-24`): no faster (93.4-94.5 t/s chat, prompts 5-8 % slower).
- **One copy per request on the Radeon VII** (the jobs and x in one copy instead of two, y written by the kernel into the
  mapped segment instead of copied back): `rvii_bench.py` 1 token x 1 expert 49-50 instead of 57 µs, 16 tokens 885 instead
  of 947 µs, but 4 tokens, as in the decode steps, ~20 µs slower (378-385 vs 356 µs for 4 x 10, 161-165 vs 140 µs for
  4 x 3); the same with y copied back. A request has ~57 µs of fixed cost.

A profile of the default with MTP 3 (78 steps, under the profiler): the wait for the CPU and the Radeon VII ~4.9 ms per
step (170 µs per block), the int8 layers ~4.5 ms (`wqkv_gate` at ~780 GB/s), Humming 2.1 ms, BF16 GEMMs ~1.2 ms, the
lm_head ~1.0 ms, the FP32 router 0.4 ms (14.6 µs per block, ~430 GB/s).

## Kernels, part 3 (2026-12-19)

A profile of the default (99 steps of 3 tokens, a chat answer, the embedding pair idle): 18.5 ms and ~2000 launches per
step. 3.4 ms of it was the wait for the cold experts, ~1 ms the ~18 elementwise kernels around each recurrence, 2.1 ms
Humming, and the small projections took 1.5-6 times as long as their reads. For a prompt of 15160 tokens, the copies of
the cold experts took 4.2 of 7.5 s and hardly overlapped with the 3.4 s of GPU work.

| Change | Before | After |
|---|---|---|
| **The cold experts start before the mixer** (`NEMOCHONK_OVERLAP`): the CPU and the Radeon VII compute during the mixer, the shared and the hot experts | chat 90.0, edits 101.3 t/s | chat 121.3, edits 140.8 t/s (with the drafted lm_head rows in int8) |
| The recurrence from the projections themselves ([`agx_gdp.py`](../agx_ai/vllm/nemochonk/agx_gdp.py)), the same outputs | 38.6 µs per layer with the kernels around it | 6.5 µs |
| The fork's fused convolution and gates, also without Cake | ~24 µs per layer | 5.9 µs |
| A split-K kernel for the small projections ([`agx_int8.py`](../agx_ai/vllm/nemochonk/agx_int8.py)), 3 rows: `o_proj` (int8) / router (BF16, exact) / latent down and up (BF16) / indexer's `wq_b` (int8) | 18 / 19 / 10.4 and 8.6 / 23 µs | 8.6 / 6.0 / 7.8 and 7.2 / 5 µs |
| The drafted lm_head rows in int8 | 257 µs per draft | 136 µs |
| The hot experts' activation and w2 ([`hot.cu`](../vllm-mistral5/experts/hot.cu)): only the rows of the nonzero neurons | ~47 µs per block | ~27 µs |
| The indexer's scores of a step: the pages read once for its tokens, and only those in use (200 / 32k / 1M positions) | 32 / 57 / 892 µs per layer | 5 / 14 / 334 µs |
| The top-k's walks and sums in groups (3000 / 1M positions) | 47 / 111 µs | 33 / 89 µs |
| The K/V of the latest 64k tokens in the VRAM too (`NEMOCHONK_KV_VRAM`, 306 MB, a write-through copy by blocks), beyond 2048 tokens of context | ~216 µs per layer | 13-24 µs |
| Prompts: the cold experts copied during the mixer too, two staging pools, conversions on their own stream | 2146 t/s at 32k | 2651-2798 t/s |
| vLLM's threads off the expert threads' cores and their SMT siblings (the main thread mostly ran on a sibling) | 19.2 ms per step | 17.4 ms per step (with a fixed placement) |

Everything together, with the placement of [Experts that follow the conversation](README.md#experts-that-follow-the-conversation-2026-12-19)
(`bench_http.py --tests chat depth edit --chat-n-predict 256`, the embedding pair idle, the same day):

| | Chat | Generation at 6.4k / 32k / 100k | Edits | Prompts at 6.4k / 32k / 100k |
|---|---|---|---|---|
| Before | 90.0 t/s | 91.2 / 97.2 t/s / - | 101.3 t/s | 1696 / 2146 t/s / - |
| **After** (three runs) | **141.0 / 146.4 / 147.4 t/s** | 138-158 / 166-180 / 145-186 t/s | **222.3 / 221.7 / 222.6 t/s** | 1837-1873 / 2808-2841 / 2677-2927 t/s |

The generation at depth is one answer per run, whose speed follows its draft acceptance (39-80 %). A prompt of 1037450
tokens took 642 s (27-31 min before), with three facts in it answered right; the next request with it started from the
prefix cache.

- **A bug of the previous recurrence kernel**: it was wrong for steps of one token (its inputs were strided views there,
  and it took them as contiguous), which happen only without drafts. The new one gives FLA's results for 1-4 tokens.
- **Quality**: against the exact reference, mean KLD 0.0004-0.0021 over four texts, the top token changed for 0.7-3.4 %
  of the tokens (0.0006-0.0017 and 1.1-3.0 % before); the decode steps against the prefill of the same 1800 tokens
  0.0007; retrieval 88/88 at 9151 and 33144 tokens.
- **MTP 3 again**, as the cold experts hardly wait any more: edits 230 instead of 216 t/s, but 14.3 instead of 12.8 ms per
  step, and chat 129 instead of 141 t/s: MTP 2 stays.
- **The CPU threads on all four CCDs** (2 per CCX, with vLLM off their cores): 12.5 instead of 12.8 ms per step over long
  answers (one run each): adopted.
- **Not adopted**: w1 of the hot experts on the CUDA cores too (78 µs for 12 experts, against ~41 µs of Humming's
  tensor-core kernel: the decoding of the 4-bit values is the limit).

Where the time goes now (8k tokens of context, 47 steps, under the profiler: 12.9 ms per step): the dense layers 6.6 ms
(`wqkv_gate` 2.3 ms at ~800 GB/s, the lm_head 0.96 ms), Humming's w1 1.1 ms, the rest of the hot experts 0.7 ms, the wait
for the cold experts (with the sum) 1.1 ms, the residual streams' norms 0.3 ms, the recurrence with its convolution
0.4 ms.

## Larger chunks, drafts by acceptance (2026-12-20)

| Change | Before | After |
|---|---|---|
| Prompt chunks of 8192 instead of 4096 tokens, with 92 instead of 104 experts per block in the VRAM | 1769 / 2753 / 2919 t/s at 6.4k / 32k / 100k | 2010 / 3211 / 3335 t/s; 12.1-12.3 instead of 12.0-12.2 ms per decode step |
| 3 drafts while one request runs and nearly all are accepted, else 2 (`NEMOCHONK_DRAFTS=2,3`, [`agx_draft_count.py`](../agx_ai/vllm/nemochonk/agx_draft_count.py)) | edits 218 t/s | edits 228-236 t/s |
| The CPU server's polling thread sleeps after each look while idle | 20 % of a core | 3 % |

- **104 experts per block with chunks of 8192** ran out of VRAM next to a desktop of ~2.5 GiB. The experts follow the
  conversation, so 12 fewer cost little.
- **The threshold of the third draft** (`NEMOCHONK_DRAFT_COST`) is 0.21 instead of the RTX A4000s' 0.16, with which chat
  was ~3 % slower (137 against 142 t/s; 140 with 0.21, within the noise).
- **vLLM's Python work per step is not the limit.** In samples of the main thread (py-spy), it seemed busy all the time,
  a sixth of it with the state indices of the 32 recurrent layers. With one copy for all of them, and all drafts in one
  CUDA graph, it waited for the GPU ~24 % of the time, but a step took as long as before with one request and with four.
  Both were removed again. The GPU's idle time in the torch profiler's traces comes from the profiler.
- **The grammar that `mistral_common` adds to each chat request** costs nothing measurable either: 12.1 ms per step with
  and without it.
