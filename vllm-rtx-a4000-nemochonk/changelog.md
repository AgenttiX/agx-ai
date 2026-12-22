# Changelog

## 2026-12-22 (3): the hot experts of prompt chunks before the CPU's preparation

Prompts 1-3 % faster (a part of item 5 of the TODO.md of 2026-12-21). In the trace of a 32k prompt, the GPU did nothing for ~2 ms in each block
after the host had read the number of tokens per expert: the host split the cold experts, copied the pairs and the inputs of the
CPU's experts, and only then launched the block's mixer. With `NEMOCHONK_HOT_EARLY=1` (`_begin_chunk` in `agx_offload.py`), the first
52 hot experts are launched right after the counts, and the copies for the CPU run on another stream into pinned memory. The sums are added in
the same order.

2 + 2 starts in alternating order, with the changes below, two prompts of each length per start (edits: one round):

| | 2.2k (edits) | 6.4k | 32k | 100k |
|---|---|---|---|---|
| Before | 1668 / 1668 t/s | 2849 / 2794 | 3656 / 3638 | 3586 / 3612 |
| **After** | 1722 / 1716 (**+3.1 %**) | 2901 / 2887 (**+2.6 %**) | 3689 / 3705 (**+1.4 %**) | 3645 / 3642 (**+1.2 %**) |

The peaks of the VRAM are the same (15097-15099 / 15034-15036 MiB).

## 2026-12-22 (2): expandable segments and more hot experts

Decode steps another 3-5 % shorter, 8 % with the all-reduces below; the peak of the VRAM on GPU 1 is ~300 MiB lower. Items 1 and 4
of the TODO.md of
2026-12-21.

**`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** was not possible before: vLLM's custom all-reduce shares PyTorch's memory
between the processes, which fails for such segments when the CUDA graphs are captured. With `NEMOCHONK_PUSH=1` no captured
graph does. The holes in the segments from the loading (~600 MiB) and the differences between starts are gone. One start each, 32k and 100k prompts, sampled:

| | Idle | Peak |
|---|---|---|
| Before | 13247 / 13182 MiB | 15145 / 15220 MiB |
| `NEMOCHONK_PUSH=1` | 13247 / 13184 | 15151 / 15466 |
| ... and expandable segments | 12739 / 12674 | 13889 / 13826 |
| **... and 1776 instead of 1392 hot experts per GPU** | 13939 / 13878 | 15095 / 15032 |

**`NEMOCHONK_HOT_BLOCKS`** has 384 more experts per GPU (3.07 MiB each), given to the blocks by the model of 2026-12-21 (a block waits
~900 µs x (cold share - 0.17)): 128 in the first two blocks, 96 in the next four and the drafter's. Predicted waits for the CPU:
0.31 instead of 1.71 ms per step.

ms per decode step, 3 + 3 starts in alternating order (the same test as below, which has the image before both changes):

| | Chat | Edits | 32k, first / second prompt of the start | Peak VRAM |
|---|---|---|---|---|
| Before both | 14.37-14.44 (median 14.43) | 15.38-15.60 (15.56) | 14.75-15.28 (15.14) / 14.06-14.29 (14.23) | 15147-15151 / 15296-15398 MiB |
| `NEMOCHONK_PUSH=1` | 13.83-14.11 (13.86) | 14.93-15.20 (15.06) | 14.35-14.59 (14.49) / 14.00-14.08 (14.05) | 15019-15149 / 15348-15508 |
| **... and these** | 13.08-13.48 (**13.23**, -8.3 % in all) | 14.21-14.29 (**14.25**, -8.4 %) | 13.95-14.17 (**14.00**, -7.5 %) / 13.36-13.73 (13.51, -5.1 %) | 15095-15099 / 15034 |

Prompts of 32k: 3619 against 3573 t/s (+1.3 %).

Checks of these and the next change together: retrieval 88/88 at 9k and 33k tokens (87/88 with the image before), mean KLD 0.0010 against it
(the noise floor); `parallel_check` with 4 clients: 192 answers, all right; four agents with 16k tokens of context each 167 and
178 t/s in total (158-181 before); with four agents of 60k tokens and images on all three servers 15343 / 15286 MiB, no errors.

Not adopted: **the places in the RAM by the cold usage** (item 6: the fastest places for the experts that recorded conversations
used most while they were not among the hot ones, instead of the slowest ones for those that start in the VRAM). Offline, the mean
time to read the cold experts was 11-12 % lower; served, with the changes above, the medians of 3 + 3 starts were 0.5-1.3 % lower, but
the first of the three rounds was worse in all tests, so that a gain was not shown. Little is left of the waits that it would shorten.

## 2026-12-22: all-reduces in one crossing of the bus

Decode steps 3-4 % shorter, with the same results bit by bit. `NEMOCHONK_PUSH=1` (`agx_push.py`, `experts/push.cu` of
`../vllm-rtx3090-nemochonk`), items 2 and 3 of the TODO.md of 2026-12-21.

A decode step has ~110 all-reduces of a few KB, an all-gather of the target's logits and one per draft. vLLM's custom all-reduce
waits until the other GPU has started, reads the other one's input over PCIe, and waits again until its own input has been read:
three crossings of the bus. Now each GPU writes its input into an inbox in the other one's memory and waits for what arrives in its
own. An empty word of the inbox has the value of one NaN, which the sender never sends, and the receiver empties each word after
reading it, so that there are no flags, fences or closing barriers; two slots alternate. Larger tensors (prompt chunks) still take
vLLM's paths.

In CUDA graphs, on both RTX A4000 (`check_push.py`, 0 different results in 3300 comparisons, also with NaNs):

| | Before | Now |
|---|---|---|
| All-reduce of 3 x 768 / 3 x 3072 / 4 x 3072 BF16 (custom all-reduce) | 5.42 / 5.69 / 5.93 µs | 2.63 / 3.11 / 3.33 µs |
| All-gather of 1 x 16384 FP32, a draft (NCCL) | 13.4 µs | 5.1 µs |
| All-gather of 3 / 4 x 131072 FP32, the target (NCCL) | 126 / 157 µs | 80 / 111 µs |

Served, 3 + 3 starts in alternating order, the VL servers running and idle, ms per decode step from the server's counters:

| | Chat | Edits | 32k, first / second prompt of the start |
|---|---|---|---|
| Before | 14.37-14.44 (median 14.43) | 15.38-15.60 (15.56) | 14.75-15.28 (15.14) / 14.06-14.29 (14.23) |
| **`NEMOCHONK_PUSH=1`** | 13.83-14.11 (**13.86**, -4.0 %) | 14.93-15.20 (**15.06**, -3.2 %) | 14.35-14.59 (**14.49**, -4.3 %) / 14.00-14.08 (14.05, -1.3 %) |

Prompts are unchanged (32k at 3588 against 3573 t/s), as is the VRAM.

Not adopted: the drafter's rows of the vocabulary in int4 (106-114 instead of 134 µs per draft, i.e. ~0.5 % of a step, with a
relative error of the logits of 10 instead of 0.6 %).

## 2026-12-21 (2): the wait for the CPU by block

Decode steps 2-3 % shorter (medians of 3 + 3 starts in alternating order: chat 14.59 instead of 14.76 ms, edits 15.61 instead of
16.04, 32k 15.02 instead of 15.49; edits 2.7 % shorter in all three comparisons), prompts unchanged. README.md, "The wait for the CPU
by block, and the rest of TODO.md".

- `NEMOCHONK_HOT_BLOCKS`: the hot experts per block, 64 in the first six blocks, block 8, 18 and the drafter's, 32 or 48 in the
  others, the same total as 48 each. 70 % of the GPU's wait for the CPU was in those blocks, whose routers spread the tokens
  over more experts. Only three numbers: with a list of 21 numbers, the first prompts of a start were 3-7 % slower (probably the
  first use of Humming's kernels for each number of experts).
- `NEMOCHONK_FUSE=1`: the router and the latent down-projection in one launch, with the same sums (~2 µs per block).
- `NEMOCHONK_MEMORY=s`: PyTorch's peaks of the VRAM in the log every s seconds.
- Not adopted: the drafter's block predicted from the model's last one, the latent norm in the up-projection's kernel, the lm_head
  in parts with overlapped all-gathers of the logits (22 µs per step at best), pinned copies of the prompt path's indices,
  returning PyTorch's cache after prompt chunks (the idle VRAM 1.6 GB lower, the peaks the same). Not tried: the CPU kernel's w1
  in another layout.
- The whole (one start, the VL servers running and idle; with the image of `e73c230`, so also with the RTX 3090's order of the
  prefetch, which this configuration had not run before): chat 135 t/s, long answers 136, edits 211; 137 / 133 / 137 t/s at 6.4k /
  32k / 100k, prompts 2799 / 3582 / 3565 t/s; retrieval 132/132; peak VRAM 14923 / 14804 MiB, with four agents of 60k tokens and
  images on all three servers 15057 / 14980 MiB (15425 / 15224 MiB in a start after the A/B's tests); 1M tokens at 2039 t/s.

## 2026-12-21: the GPU's work in decode steps

Decode steps ~5 % shorter in chat and edits, ~2 % at 32k tokens (chat 14.68 instead of 15.52 ms, edits 15.93 instead of 16.89, in two
comparisons of 8 and 6 starts in alternating order); prompts unchanged. README.md, "The GPU's work in decode steps".

- The GDP's `o_proj` in int8 (with TP 2 it was below the size that `agx_int8.py` converts, and went through cuBLAS in BF16).
- `NEMOCHONK_HOT_EARLY=1`: the hot experts start on another stream with the request to the CPU, next to the block's mixer.
- `NEMOCHONK_INT8_LATENT=1`: the routed experts' latent projections in int8, between the MoE blocks (32 MiB less idle VRAM, the same
  peaks; the 225 MiB more of an earlier test did not reproduce).
- Fixed: the router of the prediction shared the split kernel's counters with the kernels of the main stream, and ran at the same time
  as some of them (the sparse attention's qkv) in the published image; no wrong answers were seen.
- Not adopted: a CUDA-core GEMV for the dense layers (faster only for one token), other tiles of Humming's w1 (3-5 µs per block).

## 2026-12-21: the order of the prefetch (not run here yet)

From `../vllm-rtx3090-nemochonk` (its README.md, "The CPU's experts in the L3 caches"), in the shared image:

- The prefetch reads w1 of all predicted experts first, then their w2. Offline on the 3970X with two servers on this machine's
  layout of cores: 344-345 instead of 353-354 µs per request at 260 µs of idle time, 317 instead of 321-323 at 400 µs.
- The boards have 8 lists instead of 4 (for one GPU on the 3970X's 8 CCXs); with tensor parallelism, the servers use as many as
  before.

## 2026-12-20: a faster CPU kernel

Decode steps 1.5-2.2 % shorter (chat 15.66 instead of 15.89 ms, edits 17.13 instead of 17.41), prompts of 32k tokens 2 % faster, both
kernels alternating in one start. README.md, "The CPU kernel, part 2".

- The CPU kernel of the experts: 20-35 % less time per expert in the L3 cache, bit-identical, the same layout in the RAM. Experts that
  come from the RAM are limited by its bandwidth as before.

## 2026-12-20: the next block's experts in the L3 caches, several requests

Decode steps 3-8 % shorter (chat 16.1 instead of 17.0 ms, edits 17.6 instead of 18.3, 32k of context 17.0 instead of 18.5; 6 and 5
starts). README.md, "The next block's experts in the L3 caches, and several requests".

- `NEMOCHONK_PREDICT=1`: while they wait, the CPU threads read the cold experts that the next block probably needs, predicted by its
  router from this block's input.
- Up to 4 requests at once (`max-num-seqs: 4`, `prefill-schedule-interval: 32`): four agents 157-165 t/s in total; one after another, they got what a single one gets (92-108).
- The shared code's changes of the day (`../vllm-rtx3090-nemochonk/changelog.md`) tested here: the fixed copy of the K/V costs nothing.

## 2026-12-20: prompts without the wait for the CPU

Prompts of 32k tokens at 3476-3493 t/s (3012-3030 before, alternating), 100k at 3521 t/s (3114-3179); short prompts and generation
unchanged. README.md, "Prompts without the wait for the CPU".

- The CPU gets only the tokens of a prompt chunk that its experts need, and its share of the experts follows measured costs of
  the CPU and the GPU (`agx_share.py`).
- Not adopted: cold experts on the GPUs in heavy blocks, both hardware threads per core, the experts' projections in int8.

## 2026-12-19: drafts by acceptance, larger prompt chunks

With the VL servers idle: edits 190-195 t/s (182 before, on the same day), 1M tokens in 8.6 min (11), prompts of 100k tokens at
2971-3054 t/s (2725-2899); chat unchanged (117-120). README.md, "Drafts by acceptance and larger prompt chunks".

- `NEMOCHONK_DRAFTS=2,3`: a third drafted token while nearly all are accepted.
- `max-num-batched-tokens` 8192 instead of 4096.
- Fixed: replacements of experts in the VRAM could be put in place in the wrong order, which overwrote other data and broke
  all later answers (rare with the default settings; shared code).
- Not adopted: other constants of the experts' scores, int4 to 6-bit dense layers, one all-reduce per MoE block.

## 2026-12-19: the experts follow the conversation

With the VL servers idle: edits 167-168 t/s (117-123 before), long answers 117-119 t/s (101-106), chat 107-111 t/s (102-111),
1M tokens in 11 min (15.5 before the merge). README.md, "The experts follow the conversation".

- `NEMOCHONK_ADAPT=1` and `NEMOCHONK_KV_VRAM=64512` by default, as on the RTX 3090, and 48 instead of 52 experts per block per GPU
  to make room for them. `mem_limit` 92g instead of 80g (9.4 GiB more of experts in RAM).
- Fixed: a crash at the first request with `NEMOCHONK_KV_VRAM` (an int32 overflow in the kernel that writes the K/V rows; shared
  code).
- A new profile of a decode step, and the optimizations that follow from it (TODO.md).

## 2026-12-19: merged with the RTX 3090's changes

With the VL servers idle: chat 107-111 t/s and edits 122 t/s (81.4 and 97-100 before). README.md, "The cold experts before
the mixer".

- The shared code of `../vllm-rtx3090-nemochonk` (changelog.md there): the cold experts start before the block's mixer,
  the kernels of part 3, and prompts whose copies overlap with the mixer. This replaces the shared expert during the wait
  (below) and needs ~225 MiB more VRAM per GPU when idle.
- `NEMOCHONK_DIRECT` is 0 by default again: 3 direct experts per block are now slower (chat 98-101 t/s, edits 115 t/s).
- Fixed by the merge: the garbage without drafts (the recurrence in steps of one token): 44/44 in the retrieval test.
- Not turned on: `NEMOCHONK_ADAPT` and `NEMOCHONK_KV_VRAM` (TODO.md).

## 2026-12-19: the wait for the CPU's experts

With the VL servers idle: chat 81.4 t/s and edits 97.4 t/s (68.5 and 82.8 the day before). README.md, "One CPU pool, the
fast part of the RAM, and work during the wait".

- The two GPUs' CPU servers take jobs from each other (`NEMOCHONK_STEAL`), the experts' arenas in shared memory.
- The CPU kernel's w2 sums 4 pairs in int16 (bit-identical, 1.3-1.7x).
- The shared expert runs during the wait for the CPU's experts (`NEMOCHONK_OVERLAP`).
- The most used cold experts in the fastest places of the RAM (`NEMOCHONK_PLACE`): about half of this machine's RAM
  reads at only ~45 GB/s.
- Each GPU computes up to 3 cold experts per block itself, read from RAM over PCIe (`NEMOCHONK_DIRECT`).
- Images (up to 16 per request), the vision tower streamed from RAM as on the RTX 3090.
- Real scores almost never overflow the top-k's candidates: 1 of ~1.8 million rows in a 300k-token prompt.
- Not adopted: other tiles for the int8 dense layers (already at 335-385 of 448 GB/s), a ranking from more usage.
- Found: garbage without drafts (older than these changes; fixed by the merge above).

## 2026-12-19: ports

- The LLM on port 9931 instead of 9932, the embedding model on 9933 instead of 9934, the reranker on 9934 instead of
  9935 (the scheme of `AGENTS.md`).

## 2026-12-18 (3)

- The CPU threads by CCX: `NEMOCHONK_CPUS=4-7,12-15;20-23,28-31` (one CCX of two CCDs per GPU) instead of `1-8;9-16`:
  each CCD's link reads ~42 GB/s, the socket ~90 GB/s (measured again on the idle machine; the earlier ~55-62 GB/s and
  "threads and CCDs do not matter" came from single samples on the loaded machine and a timing through the prompt
  path's sleeping wait). 482 instead of 550-562 µs per block for both servers in `bench_server.cpp`, served: edits
  76.3-76.7 -> 78.1-80.2 t/s, chat 63.6-64.4 -> 64.1-65.7 t/s.
- The drafter's head balanced between the GPUs in int8 (shared code, TP only): 395 µs per draft before, ~50 instead of
  ~184 MB read per draft now (not profiled); chat
  67.6-67.9 t/s, edits 82.6-83.1 t/s, the same draft acceptance, 98 MiB less VRAM per GPU.
- The indexer's top-k with three reads of the scores instead of five (shared code; identical selections): 1.25-1.6x
  in prompt chunks, 1.35x per decode layer at 1M positions; a 300k-token prompt 1957 -> 1989 t/s. With all of these, a 1040032-token
  prompt in 15.1 min (1146.5 instead of 1081 t/s), generation there 43.2 instead of 35.1 t/s.
- A profile of a decode step with TP 2 (README.md): 25 % waiting for the CPU's experts, 21 % int8 GEMVs at the
  bandwidth, the all-reduce after each MoE block waiting ~41 µs for the slower CPU server.
- `experts/bench_server.cpp` (the CPU server through the doorbell, both GPUs' servers together) and
  `agx_ai.benchmark.vllm.capture_profile`.

## 2026-12-18 (2)

- 1M tokens of context (`max-model-len: 1048576`, `kv-cache-memory-bytes: 1600000000`, KV cache for ~1.1M tokens) with
  52 experts per block per GPU instead of 80: a 1040032-token prompt in 16 min (1081 t/s, generation 35.1 t/s there),
  peak 14868 MiB; chat 63.0 t/s, prompts at 6.4k / 32k 1730 / 2102 t/s, retrieval 88/88 at 9k and 33k, 7/8 lookups
  and 7/12 two-step ones at 300k and 1M tokens (the same answers with the unfused indexer at 300k).
- The indexer of the sparse attention (shared code): prompt chunks scored by a Triton kernel straight from the paged
  int8 keys (no BF16 copy of all keys per chunk and layer; 4.6x as fast at 1M positions; the same selections except one position at the threshold in 1 of 512 rows at 1M,
  from BF16 rounding in another summation order), the
  tokens of a chunk split between the two GPUs (an all-gather of the selections); decode steps scored on the tensor
  cores with the exact numerics of the CUDA kernel (identical selections), the CUDA kernel's shared memory padded (32-way
  bank conflicts), the top-k's bin search in two levels: 18.8 -> 6.7 ms per step at 1M positions, 2.3 -> 1.0 ms at 32k.
- The CPU threads: 8 per GPU (`1-8;9-16`) stay; 6 and 4 per GPU, 8 over two CCDs and 12 per GPU were not faster: the
  decode step's experts are bound by the RAM's read bandwidth (~55-62 GB/s for the socket).
- The CPU kernel's w1 (shared code): two blocks per load with x reordered once per token, 1.37-1.49x per thread in
  isolation, the same speed here (bandwidth). Not adopted: w2 in pairs of neurons (faster per thread, but it reads the
  rows of pairs with one active neuron: 16 % more bytes, slower here).
- `agx_vision.stream_tower` with `language-model-only` (no tower weights): the start failed after the images' merge.

## 2026-12-18

- The configuration: Mistral 5 Nano on both RTX A4000 with tensor parallelism and the image of
  `../vllm-rtx3090-nemochonk`, next to Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B of `../vllm-rtx-a4000-qwen4`.
- Tensor parallelism in the shared code: each GPU owns every second expert of each block's ranking (its hot ones in its
  VRAM, its cold ones in its pinned RAM with its own CPU server; slot -2 in `bridge.cu` for the other GPU's experts),
  the routed outputs summed with an all-reduce; the token embedding in RAM and the drafts from the frequent tokens
  split by vocabulary. No `expandable_segments` (custom all-reduce).
- Experts per block per GPU: 48 (peak 11259 MiB with a 300k-token prompt), 88 (15841 MiB with the VL servers busy),
  80 the default (peak 14897 MiB with the VL servers busy). Chat 70.2 t/s, prompts at 6.4k / 32k 1766 / 2007 t/s,
  retrieval 88/88 at 10k and 34k tokens, KLD against the exact reference at the noise floor.
