# Changelog

## 2026-12-23: more K/V rows in the VRAM, and a fault fixed

Decode steps 6 % shorter at 100k tokens and 5 % at 300k with 129024 rows (the first item of "Measurements" of the TODO.md of 2026-12-22); 96768 are the
default now, in VRAM from buffers that prompt chunks do not need any more.

**`NEMOCHONK_KV_VRAM=129024`** instead of 64512, ms per decode step in 2 + 2 starts in alternating order, up to 600 generated tokens per prompt (100k: two
prompts per start):

| Tokens | Chat | 32k | 100k | 300k | Prompt of 300k | Peak VRAM |
|---|---|---|---|---|---|---|
| 64512 | 12.64 / 12.65 | 13.26 / 12.95 | 14.60, 14.69 / 14.77, 14.70 | 15.26 / 15.40 | 3225 / 3320 t/s | 15347-15353 / 15284 MiB |
| **129024** | 12.98 / 12.51 | 12.87 / 13.01 | 14.17, 13.65 / 13.94, 13.54 (**-6 %**) | 14.76 / 14.51 (**-5 %**) | 3344 / 3341 (+2 %) | 15649 / 15585 |

The default is now 96768: with 129024 and the other changes, a prompt of 1M tokens after four agents of 60k tokens and images on all three servers in the
same start came to 15939 MiB of the ~15986 that a process can get. 96768 rows still have nearly all of a context of 100k tokens. They were
not compared with the others over several starts.

**Buffers released in prompt chunks** (`release()` in `agx_gdp.py`): the projection of the mixer's input after its convolution (147 MiB; the gate, 11 MiB of it, is
copied), the old residual streams after each write (136 MiB) and the normalized inputs. Python's callers still refer to them, so their memory is
given back explicitly. The peak of a prompt is 245 MiB lower (15095 instead of 15340 MiB, 1888 hot experts and 64512 K/V rows), the
prompts are as fast (3846 and 3801 t/s at 32k and 100k).

**The final configuration** (one start with the image built from the repository, the VL servers running and idle; the experiments of (7) to (9) and these):
chat 155 t/s (150 on 2026-12-22), long answers 158 (155), edits 253 (240); 149 / 154 / 160 / 132 t/s at 6.4k / 32k / 100k / 300k (146 / 146 / 149 / 120),
prompts 2894 / 3799 / 3710 / 3329 (2859 / 3654 / 3614 / 3205); 1M tokens at 2304 t/s (2206), generation there 102 t/s (76-83); four agents with 16k tokens each
201 and 201 t/s in total (167-178). Retrieval 132/132 up to 101k tokens, 31/32 and 6/12 at 300k, 7/8 and 9/12 at 1M; `parallel_check` 157 answers, all right. Peak VRAM
15275 / 15210 MiB, in the worst case 15739 / 15702.

**The indexer's scores** (item 7 of the TODO.md): the present tiles are the fastest from 100k positions on (64 queries x 1M positions in 1.8 ms, ~38 TFLOPS), and
rounding with integer operations instead of conversions was slower. Below 131072 positions, two pages per program instead of one: 3-30 %
less time for the scores with the same bits, ~0.4 % of a prompt.

### A fault of the large all-reduces, and how it was found

The final test of the version of (9) found 27 of 32 lookups at 300k tokens, where five earlier runs had 29-32, and three of the wrong answers were the same number. Over three
haystacks (seeds 1-3), the published image had 86 of 96 lookups right and the new one 76. The KLD at 9k and 33k tokens was 0.0012-0.0013, with a noise floor of
0.0009-0.0010 measured on the same day: too little to see it there, and it had been put down to rounding in (8).

- **The cause:** a large all-reduce ended when the GPU had added all of the other one's pieces, but not when its own copies had left. If a GPU started later than the
  other one, its last pieces (up to 4 MB) were still being read when the model used their memory again, and the other GPU got wrong values
  for the last tokens of a chunk. The end now waits for the copies too.
- **Why the check had missed it:** `check_push.py` kept the inputs. It now overwrites them right after the all-reduce, on GPUs that start apart: 6 wrong results in
  4000 calls before, none after the fix. (552000 pieces in calls that keep their inputs were all right.)
- **What found the feature:** the same comparison with fixed experts and without the CPU's share of prompts (`NEMOCHONK_ADAPT=0`, `NEMOCHONK_CPU_PREFILL=0`), in which the KLD at
  33k tokens was 0.0074 instead of 0.0009, with one feature turned off at a time.

With the fix, against the image published on 2026-12-22 (of commit `8dd6af3`):

| | Published image | With the fault | Fixed |
|---|---|---|---|
| KLD as served, 9k / 33k tokens (published: two more starts) | 0.0010-0.0011 / 0.0008 | 0.0011-0.0012 / 0.0014 | 0.0012 / 0.0009 |
| KLD with fixed experts, 9k / 33k tokens | 0.0010 / 0.0009 | 0.0012 / 0.0074 | 0.0010-0.0012 / 0.0009-0.0011 |
| 300k tokens, seeds 1 / 2 / 3: lookups of 32 | 32 / 25 / 29 | 25 / 28 / 23 | 32 / 25 / 30 |
| ... two-step questions of 12 | 9 / 5 / 3 | 6 / 7 / 3 | 5 / 5 / 3 |

The times of the A/B tests of (7) to (9) are not affected.

## 2026-12-22 (9): 1888 hot experts, in VRAM from the recurrence of prompt chunks

Decode steps another 1.4-2.4 % shorter (item 3 of the TODO.md of 2026-12-22). With the changes below, the GPU waited for the CPU's experts again: in the traces
of (8) in about half of the blocks, for 0.8 ms (edits) and 1.3 ms (chat) per step. For a typical three tokens per expert, the CPU
takes about as long as reading the expert from the RAM, so what helps is fewer cold experts, not a faster kernel.

**112 more hot experts per GPU** (1888 instead of 1776, `NEMOCHONK_HOT_BLOCKS`) in the blocks with the longest waits (2, 7, 9, 12, 17 and 20),
ms per decode step, 3 + 3 starts in alternating order:

| Hot experts per GPU | Chat | Edits | 32k, first / second prompt of the start | Peak VRAM |
|---|---|---|---|---|
| 1776 | 13.02 (13.00-13.09) | 13.85 (13.81-13.92) | 13.60 (13.47-13.72) / 13.04 (13.01-13.09) | 15139 / 15074 MiB |
| **1888** | **12.71** (12.52-12.75, -2.4 %) | **13.59** (13.48-13.60, -1.9 %) | **13.41** (13.37-13.46, -1.4 %) / **12.81** (12.80-12.91, -1.8 %) | 15617 / 15556 |

1984 (32 more in the blocks 4, 5 and 18) gave nothing more in another 3 + 3 starts: 12.52 against 12.59, 13.54 against 13.52, 13.32 against 13.16 and
12.82 against 12.83 ms, and the worst case came to 15941 MiB of the ~15986 that a process can get.

**The peak of the VRAM was the Gated DeltaProduct's in prompt chunks**, 1 GiB above the rest of a chunk: FLA's chunked kernels expand the
keys, values and gates to a row per update, and keep them, their normalized copies, the products and the states at once. `prefill()` in `agx_gdp.py`
runs them over 4096 tokens at a time (`NEMOCHONK_GDP_PART`), each part from the FP32 state after the last one. For one request the outputs and the states are
the same bit by bit; for several in a chunk, whose 64-update chunks then start elsewhere, they differ by BF16's rounding. FLA's
kernels cannot have a request without tokens before others in a call (wrong outputs, without an error), so such requests are left out of a part. The
means of 2 starts each, with 1888 hot experts:

| Tokens at a time | Peak VRAM | 32k | 100k |
|---|---|---|---|
| All | 15619 / 15555 MiB | 3878 t/s | 3837 t/s |
| **4096** | 15318 / 15256 | 3850 (-0.7 %) | 3809 (-0.7 %) |
| 2048 | 15278 / 15216 | 3827 (-1.3 %) | 3795 (-1.1 %) |

The activation of the experts in prompt chunks is computed in place now, which did not change the peak.

## 2026-12-22 (8): the small kernels of decode steps, and the experts' sum next to the mixer

Decode steps 3-4.5 % shorter (item 1 of the TODO.md of 2026-12-22). Traces of the version of (7) showed that the GPU's chain of kernels
within the blocks set the pace: the kernel that adds the CPU's experts took ~11 µs, almost without a wait, in 70-85 % of the blocks. In a block
with sparse attention, 140 of the 285 µs were the indexer's.

**The small kernels** (`NEMOCHONK_STEP_KERNELS=1`, on by default; `agx_indexer.py`, `agx_gdp.py`, `../vllm-mistral5/experts/indexer.cu`), µs
without a server in CUDA graphs, 3 rows:

| | Before | Now | |
|---|---|---|---|
| The indexer's top-k, 500 positions (all selected) | 13.5 | 1.1 | one launch instead of 12: the 16 blocks of a row wait for each other between the passes |
| ... 4000 / 33000 / 100000 positions | 45 / 33 / 38 | 15 / 15 / 18 | the same positions in the same order in 567 random cases |
| ... 300000 / 1000000 positions | 44 / 128 | 28 / 110 | with one row at 1M: 47 -> 64 |
| The LayerNorm of the indexer's input | 5.8 | 2.3 | 24-36 -> 13-17 µs in the trace, next to other streams' kernels; 0.17 % of the outputs differ in the last bits |
| The Gated DeltaProduct's output norm | 3.5 | 1.6 | without a copy of the gate; the same bits |

The factor of the indexer's weights and the clearing of the selections have no kernels of their own any more.

**The experts' sum next to the mixer** (`NEMOCHONK_HOT_FINISH=1`, on by default with `NEMOCHONK_HOT_EARLY=1`; `_result()` in `agx_offload.py`):
the wait for the CPU, the sum, its all-reduce, the latent norm and the up-projection (~27 µs) run on the hot experts' stream, instead of
after the mixer and the shared experts. The all-reduce has an inbox of its own, as the main stream has others at the same time.

ms per decode step, 3 + 3 starts in alternating order for each of the two changes, medians (and the range):

| | Chat | Edits | 32k, first / second prompt of the start |
|---|---|---|---|
| The version of (7) | 13.10 (13.05-13.10) | 14.15 (14.12-14.20) | 13.96 (13.81-14.04) / 13.48 (13.33-13.54) |
| The small kernels | 13.08 (12.98-13.23) | 14.09 (13.82-14.14) | 13.73 (13.66-14.05) / 13.32 (13.21-13.35) |
| The same in the second comparison | 12.93 (12.86-13.05) | 13.87 (13.85-13.90) | 13.66 (13.52-13.73) / 13.11 (13.11-13.13) |
| **... and the experts' sum next to the mixer** | **12.69** (12.60-12.70, -1.9 %) | **13.59** (13.54-13.65, -2.0 %) | **13.46** (13.40-13.52, -1.5 %) / **12.86** (12.67-12.91, -1.9 %) |

The small kernels gave less than their time: the blocks with sparse attention became 30 µs shorter, but the CPU finished the experts of the block
after them 10-20 µs later, as it had less time to read them into its caches in advance (`NEMOCHONK_PREDICT`). The RAM limits
those blocks. In the first ~25 steps after a prompt, before the hot experts have followed it, the steps are ~0.5 ms *longer*, so that
the first visible token of the edit test comes ~25 ms (2 %) later: 1688 against 1722 t/s over 10 and 6 starts.

Checks: retrieval 87/88 (88/88 with the published image in the same comparison); the KLD measured then (0.0012) had the fault of (7) in it, see
[2026-12-23](#2026-12-23-more-kv-rows-in-the-vram-and-a-fault-fixed) for that of the final version; `parallel_check` with 4 clients: 161 answers, all right; four agents with 16k tokens each 155 and
197 t/s in total. The peak of the VRAM with four agents of 60k tokens and images on all three servers: 15439 / 15348 MiB.

## 2026-12-22 (7): the all-reduces of prompt chunks through the copy engines

Prompts 2-4.5 % faster, with the same sums bit by bit (item 6 of the TODO.md of 2026-12-22). (The first version, commit `c8fce76`, had a fault,
fixed on 2026-12-23: see [there](#a-fault-of-the-large-all-reduces-and-how-it-was-found).) In the trace of a 32k prompt, NCCL's
all-reduces took 1.3 s (GPU 0) and 1.6 s (GPU 1) of ~9 s. A MoE block has two of 48 MB (the outputs of the mixer and of the shared
experts) and one of 12 MB (the routed experts' latent sum).

- **The copy engine writes the input into the other GPU's memory** in pieces of 2 MB, and a kernel adds each piece that has arrived
  (`Large` in `../vllm-mistral5/experts/push.cu`). All-reduces of 8192 x 3072 BF16 without a server: NCCL 17.3 GB/s (2.9 ms), vLLM's custom
  all-reduce 17.7, the kernel of the decode steps in pieces 18.6, this 23.1 GB/s (2.2 ms). It also takes the sizes between: 64 tokens 27
  instead of 54 µs, 1024 tokens 291 instead of 378.
- **The experts next to the mixer's all-reduce, and the shared experts' next to the experts** (`Deferred` in `agx_push.py`,
  `advance()` in `agx_offload.py`): the copies and the sums run on streams of their own.
- **The projections before the all-reduces in parts of ~1024 tokens** (`reduce_in_parts` in `agx_int8.py`, `NEMOCHONK_PUSH_ROWS`), so that the
  first parts are sent while the others are computed: 2.2-2.3 instead of 2.7 ms for the mixer's projection and its all-reduce, 2.6-3.0
  instead of 3.5 for the shared experts'. cuBLAS gives the same bits for parts of 1024 tokens or more, not for 512.

`NEMOCHONK_PUSH_LARGE=0` turns all of it off. 2 + 2 starts in alternating order, two prompts of each length per start (edits: one):

| | 2.2k (edits) | 6.4k | 32k | 100k |
|---|---|---|---|---|
| Before | 1680 / 1719 t/s | 2914 / 2914 | 3713 / 3712 | 3648 / 3656 |
| The first two | 1703 / 1744 | 2909 / 2959 | 3778 / 3778 | 3772 / 3766 |
| **All three** | 1706 / 1728 (**+1.0 %**) | 2973 / 2982 (**+2.2 %**) | 3830 / 3860 (**+3.6 %**) | 3807 / 3825 (**+4.5 %**) |

("The first two" is from 2 + 2 other starts, with 1688-1710 / 2855-2876 / 3719-3727 / 3663-3669 t/s before.) The peaks of the VRAM: 15109-15111 /
15046 instead of 15099 / 15034 MiB.

It is less than the all-reduces' time, as the wait for the other GPU is a part of that: in a trace with the first two, the GPUs started
the mixer's all-reduce 2.6 ms apart on average (gaps on the host, not an uneven split), and 0.17-0.35 s of a 32k prompt were left without
other work next to it, 0.25-0.31 s next to the shared experts' and 0.14-0.16 s next to the latent sum's. The blocks without MoE have nothing to
overlap with.

## 2026-12-22: the results of that day's configuration

From the README.md, the image of 2026-12-22 (one start, the VL servers running and idle):

- VRAM: 13939 / 13876 MiB idle; peak 15063 / 14998 MiB with text up to 100k, 15269 / 15204 MiB at 1M; 15343 / 15286 MiB with four requests of 60k tokens and images on all three servers
- Generation: chat 150 t/s, long answers 155 t/s; 146 / 146 / 149 t/s at 6.4k / 32k / 100k; edits 240 t/s; 76-83 t/s at 1M; four requests at once 167-178 t/s in total (with 16k tokens each); 300k tokens 120 t/s
- Prompts: 2859 / 3654 / 3614 t/s at 6.4k / 32k / 100k; 1M tokens in 7.9 min (2206 t/s on average); 300k tokens 3205 t/s
- Quality: retrieval 132/132 at 9k, 33k and 101k tokens; the answers' log-probabilities at 9k and 33k tokens against the image
of 2026-12-21: mean KLD 0.0010, median 6e-6, 47 of 3487 top tokens changed (1.3 %), which is the noise floor.
With the image built from the repository: 44/44 at 34k tokens, and at 301k tokens 31/32 lookups and 7/12 two-step questions
in 135 s. The same questions at that depth gave 29-32/32 and 5-7/12 in 222-235 s on 2026-12-18.

## 2026-12-22 (6): the directory renamed

From `vllm-rtx-a4000-nemochonk` to `vllm-rtx-a4000-mistral5`, and so the name of the Compose project too. Before the next start, remove
the containers of the old projects ([commands](../vllm-rtx-a4000-hyperqwen-qwen4/changelog.md#2026-12-22-the-directory-renamed)).
The kernel caches of this configuration are in volumes with the name of the project, so the first start compiles the
kernels again. The labels of the benchmark results before this have the old name.

## 2026-12-22 (5): measurements

The list "Measurements" of the TODO.md of 2026-12-21, with all changes of 2026-12-22, one start each. No setting changed.

**Long prompts next to answers** (`prefill-schedule-interval`): two answers being generated, then two prompts of 60k tokens of other users at
once. A smaller interval gives the prompts more of the time, a larger one the answers:

| Interval | Answers during the prompts, both together (180-216 t/s before) | First tokens of the two prompts after |
|---|---|---|
| 16 | 33-36 t/s | 22-23 / 38-39 s |
| **32** (default) | 53-54 t/s | 25 / 44 s |
| 64 | 80-81 t/s | 30-31 / 55 s |
| 128 (one round) | 116 t/s | 41 / 77 s |

**The latest K/V rows in the VRAM** (`NEMOCHONK_KV_VRAM`), generation (the draft acceptance in brackets) and the peak of the VRAM in this test:

| Tokens | 32k | 100k | 300k | Prompt of 300k | Peak VRAM |
|---|---|---|---|---|---|
| 0 | 129.9 t/s (49 %) | 140.5 (58 %) | 107.1 (40 %) | 3177 t/s | 14745 / 14682 MiB |
| **64512** (default) | 146.7 (49 %) | 153.1 (57 %) | 119.7 (47 %) | 3205 t/s | 15069 / 15008 |
| 129024 | 147.7 (48 %) | 166.1 (59 %) | 124.4 (46 %) | 3195 t/s | 15367 / 15304 |

Twice the default is ~4 % faster at 300k, and at 100k faster than its acceptance explains, but it takes half of the VRAM that is free
in the worst case.

**With both VL servers busy** (`bench_rerank` with texts, 2 questions at once on each, all the time): chat 46 t/s, prompts of 32k and
100k tokens at 1504 and 1458 t/s, generation there 48 and 44 t/s (3623 and 3612, 140 and 151 t/s with the VL servers idle in the same
start). The VL servers' layers are streamed over the same PCIe links and computed on the same GPUs.

## 2026-12-22 (4): the indexer's top-k skips most of the scores

A prompt of 1040032 tokens at 2206 instead of 2038 t/s (+8.3 %, 7.9 min; one start each with `NEMOCHONK_TILES=1`, the default, and
`0`; 2032-2045 t/s in four earlier runs without it). Item 5 of the TODO.md of 2026-12-21.

The kernel that computes the scores of a prompt chunk now also writes the largest score of each tile of 16 positions (from 131072
positions on). The k-th largest of these maxima is at most the k-th largest score, so the top-k's passes over all scores skip the
tiles whose maximum is below it (at 1M positions, all but a few percent). The selections are the same, position for position, in all tests: random, clustered and mostly zero
scores, 131072 to 1040000 positions, also in rows of which a query sees only 0 to 8193 positions. The scores and the top-k of 200 queries (130 at 1M), without a server:

| Positions | Random | Clusters | Mostly zeros |
|---|---|---|---|
| 1040000 | 7.2 -> 5.8 ms | 6.7 -> 5.8 | 11.3 -> 11.2 |
| 500000 | 6.2 -> 5.4 ms | | |
| 131072-200001 | 2.3-2.5 -> 2.1-2.4 ms | | |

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
`../vllm-mistral5`), items 2 and 3 of the TODO.md of 2026-12-21.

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
16.04, 32k 15.02 instead of 15.49; edits 2.7 % shorter in all three comparisons), prompts unchanged. Details below: "The wait for the CPU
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

### The wait for the CPU by block, and the rest of TODO.md (2026-12-21, evening)

The items 1-6 of TODO.md of that morning, with the image of commit `e73c230` (the GPU's changes above, and the RTX 3090's order of the
prefetch). Traces as [below](#the-gpus-work-in-decode-steps-2026-12-21); A/B tests with starts in alternating order, ms per decode
step from the server's counters, the VL servers running and idle.

**1. The wait for the CPU is in the first blocks.** In a trace of the edit test (602 steps; a step is 3 passes of the drafter's block
and the 28 blocks of the model), the GPU waited for the CPU for 1.81 ms per step, of which 1.25 ms in the model's first six blocks
and 0.16 ms in the drafter's first pass:

| Block | Drafter | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9-27 (each) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Wait, µs per block (48 hot experts per GPU in each block) | 159 | 287 | 321 | 205 | 96 | 188 | 149 | 32 | 12 | 44 | 3-30 |
| Cold share of the pairs with the 96 most used experts of each conversation (offline, 96 conversations) | 0.35 | 0.48 | 0.49 | 0.47 | 0.38 | 0.47 | 0.39 | 0.23 | 0.20 | 0.27 | 0.05-0.26 |

The routers of the first blocks spread the tokens over more experts (~400 effective experts of 512 in block 0, ~250-300 later), so
that the same number of hot experts leaves twice as many pairs to the CPU there. **`NEMOCHONK_HOT_BLOCKS`** (`agx_offload.py`)
gives each block its own number of hot experts, with the same total. A list fitted to the offline data (a hinge model: a block
waits ~900 µs x (cold share - 0.17)) moved slots from the late blocks to the first six and the drafter's:

- **hb1** (24-65 per block, 21 different numbers): waits 1.46 instead of 1.81 ms per step in a trace (with the router and the
  down-projection in one launch, below; blocks 0-5: 0.98 instead of 1.25 ms; the later blocks wait a little more); edit steps with
  3 drafts 15.20 instead of 15.48 ms. Served, 2 + 2 starts: chat -1.8 %, edits -2.7 %, 32k -2.2 %. A more extreme list (21-75 per
  block) was not better (-0, -1.5, -0.8 %).
- **The first prompts of a start were slower:** 32k prompts at 3363, 3467 and 3647 t/s in one start (3625-3632 with 48 everywhere),
  100k prompts the same. In the trace of a first 32k prompt, the GPU was idle for 0.5-0.65 s more, in gaps of up to 18 ms before
  Humming's GEMMs, in the first and the last (shorter) chunk, with module loads (`cuModuleLoadData`) among the host's calls.
  Probably the cause: Humming caches its kernels by a configuration that includes the number of experts, so each of the 21 numbers
  needs its own at its first use. The tiles of a common number of experts for all pools (0.53 instead of 0.65 s of gaps) and pinned
  copies of the prompt path's indices (no change of the GPU's idle time) did not remove it; three numbers (below) did.
- **hb3** (the default now, the same total: 64 in blocks 0-5, 8, 18 and the drafter's, 48 or 32 in the others; only 32, 48 and 64,
  as 48 is also the size of the prompts' staging pools), with the router and the down-projection in one launch, 3 + 3 starts:

  | | Chat | Edits | 32k (first / second prompt of the start) | Prompts of 32k (first / second) |
  |---|---|---|---|---|
  | 48 in each block | 14.63-15.39 (median 14.76) | 15.96-16.51 (16.04) | 15.06-16.52 (15.49) / 14.48-15.12 (14.64) | 3569 / 3585 t/s |
  | **hb3** | 14.17-14.60 (**14.59**, -1.2 %) | 15.30-15.75 (**15.61**, -2.7 %) | 14.82-15.20 (**15.02**, -3.0 %) / 14.26-14.69 (14.50, -1.0 %) | 3574 / 3598 t/s |

  One start with 48 was ~5 % slower in every test (the means would say -3 to -4 %). With the two comparisons of hb1: **decode
  steps 2-3 % shorter**, edits the most clearly (-2.7 % in all three comparisons).

  The idle VRAM is 144 MiB higher (13247 / 13182 MiB), and PyTorch reserved more at the peak of a 32k prompt on GPU 1 (13.6-13.7
  instead of 13.1 GB, the same 11.6 GB allocated): the benchmark's peaks were up to 15155 / 15452 MiB (15029 / 14804 with 48). With
  four agents of 60k tokens and images of 1540 x 1540 to Mistral and of 1536 x 1536 to both VL servers at once
  (`concurrent_agents --depth 60000 --agents 4`, with `bench_http --tests image --image-size 1540x1540` and `bench_rerank
  --image-size 1536x1536 --concurrency 4` on both VL servers three times meanwhile): 15057 / 14980 MiB, no errors; in another start,
  after the A/B's tests had brought it to 15149 / 15216 MiB, 15425 / 15224 MiB, no errors (15307 / 15550 MiB with 48 in an earlier
  start; a start with 48 reached 15157 / 15404 MiB with the A/B's tests alone). Quality: retrieval 88/88 (87/88 with 48 in the same comparison), mean KLD 0.00099 against 48
  (the noise floor 0.0009-0.0011; hot and cold experts round differently, so moving an expert changes its output slightly);
  `parallel_check` with 4 clients: 179 answers, all right. Four agents with 16k tokens of context each (`concurrent_agents
  --depth 16000 --agents 4 --max-tokens 400`), where the late blocks' fewer hot experts serve four conversations: 158-181 t/s in
  total (mean 171.0, 5 runs in 3 starts) against 165-183 t/s (172.7) with 48 in each block, the same within the spread.

Not adopted: **the drafter's block predicted from the model's last block** (its router on block 27's input, `NEMOCHONK_PREDICT_MTP`
in a test build): the drafter's first pass waited 153 instead of 106 µs in two otherwise equal traces, and the other blocks too
(1.96 against 1.46 ms per step: two starts differ by as much, as they get other places in the RAM), so no gain was visible. The
offline correction of the router (70 % of the cold experts found instead of 63 %) was not tried: it needs a recorded fit and 42 MB
of weights, and the first blocks, where the time goes, are the ones that the allocation above addresses.

**2. The work between the MoE blocks:** 46.6 µs in the median (trace), always on the critical path: the all-reduce of the experts'
latent sum 6.9 µs, its norm 2.1, the up-projection 8.6, the residual and the next block's reads 4.9, the next router 10.8 (BF16,
FP32 out) and down-projection 9.6, the top-k 3.4. The three products run at 280-300 GB/s; the all-reduce (4.6 KB over PCIe) is
latency.

- **The router and the down-projection in one launch** (`NEMOCHONK_FUSE=1` in `docker-compose.yml`, `_dual_kernel` in
  `agx_int8.py`): both read the same input; the programs of both products in one grid, each with the tiles of its own kernel, so that
  the sums are the same (bit-identical in tests with 1-16 rows, int8 and BF16). 17.7 instead of 19.5 µs in CUDA graphs over 30
  distinct weights (18.7 instead of 20.4 in the trace): ~0.06 ms per step. Other tiles took 16.5 µs, with sums in another order.
- Not adopted: **the latent norm in the up-projection's kernel**: each program computing the norms itself cost as much as the
  norm's own kernel (10.9 against 11.1 µs), and its sum of squares in another order than vLLM's CUDA kernel's changed a few
  outputs by one rounding step in 11 of 200 tests.

**3. The exchange of the logits:** the logits are FP32 (`unemb_logits_in_fp32`) over a vocabulary of 262144, so each GPU sends 2 MB
per step, 146 µs in NCCL's all-gather (~14 GB/s over PCIe). The lm_head in 2 parts, the first part's all-gather on another stream
while the second part is computed: with a stream of normal priority the all-gather waited until the second part had left the SMs
(1245 instead of 1216 µs from the lm_head to the sampler); with a high priority it overlapped, but took 271 instead of 88 µs next
to the lm_head's reads, for 1194 µs in all (-22 µs per step); 4 parts took 1266 µs. **Not adopted.** Sending only the sampler's
candidates is exact only for greedy requests without grammars, penalties or log-probabilities, and was not tried.

**4. The CPU kernel's w1 in a transposed layout:** not tried. The layout of the RAM is shared with the GPUs' conversions (`hot.cu`,
`bridge.cu`) and the Radeon VII's worker of `../vllm-rtx3090-mistral5`, and the estimate of TODO.md was less than 1 % of a step.

**5. Prompts.** A 32k-token prompt (trace, GPU 0, 9.9 s): the GPU computes 84 % of the time; dense GEMMs 1.83 s, the experts'
Humming GEMMs 1.21 s, NCCL's all-reduces 1.13 s, the sparse attention 0.73 s, the conversions of streamed experts 0.57 s. The
idle 1.5 s are mostly gaps of each block, while the host sorts the pairs, splits the cold experts between the CPU and the copies,
and waits for the CPU's share: the host waits 1.9 s in copies of indices to the GPU from pageable memory and 1.8 s in copies back.
Pinned copies of the indices did not change the GPU's idle time (1.60 against 1.50 s), so the copies are not the limit (what fills
the gaps instead, the host's Python per block or its waits for the CPU's share, was not measured further). The all-reduces could
overlap with the next work only by splitting the chunks into two halves in the model's code.
**1M tokens:** in a 15 s window ~5 min into a 1040032-token prompt (~600k positions), the indexer's scores took 3.2 s and its top-k
(`indexer.cu`'s histograms, candidates, gather and emit) 2.9 s of 15.2 s: 40 % of the GPU's time, growing with the depth; the
sparse attention 1.2 s, the dense GEMMs 1.6 s. The whole prompt: 2039 t/s (2045 before), generation there 80 t/s (in a start with
Nsight Systems attached; 84 before), peak VRAM 15005 / 14940 MiB.

**6. The peak of the VRAM** (`NEMOCHONK_MEMORY=s` logs PyTorch's peaks every s seconds): idle 10.54 GB allocated; in a 32k prompt up
to 11.6 GB allocated and 13.1 GB reserved by PyTorch's cache, of which the CUDA graphs' pools are only 150 MiB. After the prompts,
~1.5 GB of the cache is free blocks. Returning them after each step with a prompt chunk (`torch.cuda.empty_cache()`) left 13.3
instead of 14.9 GB in use when idle, but the peaks during prompts were the same (14.97 against 14.91 GB), as the chunk's own
activations and the fragmentation within it make them; and it may have made prompts slower. **Not adopted**, and so no room for
more hot experts in all: the allocation of item 1 moves them between the blocks instead.

## 2026-12-21: the GPU's work in decode steps

Decode steps ~5 % shorter in chat and edits, ~2 % at 32k tokens (chat 14.68 instead of 15.52 ms, edits 15.93 instead of 16.89, in two
comparisons of 8 and 6 starts in alternating order); prompts unchanged. Details below: "The GPU's work in decode steps".

- The GDP's `o_proj` in int8 (with TP 2 it was below the size that `agx_int8.py` converts, and went through cuBLAS in BF16).
- `NEMOCHONK_HOT_EARLY=1`: the hot experts start on another stream with the request to the CPU, next to the block's mixer.
- `NEMOCHONK_INT8_LATENT=1`: the routed experts' latent projections in int8, between the MoE blocks (32 MiB less idle VRAM, the same
  peaks; the 225 MiB more of an earlier test did not reproduce).
- Fixed: the router of the prediction shared the split kernel's counters with the kernels of the main stream, and ran at the same time
  as some of them (the sparse attention's qkv) in the published image; no wrong answers were seen.
- Not adopted: a CUDA-core GEMV for the dense layers (faster only for one token), other tiles of Humming's w1 (3-5 µs per block).

### The GPU's work in decode steps (2026-12-21)

**Where the time goes now.** A trace with the kernels' names (Nsight Systems in the container, as [below](#prompts-without-the-wait-for-the-cpu-2026-12-20)),
the edit test with the published image of 2026-12-20, GPU 0, 610 steps of 16.6 ms under the tracer, ms per step:

| Kernels | ms per step |
|---|---|
| the split GEMV of `agx_int8.py` (the int8 dense layers, the BF16 latent projections and routers) | 7.88 |
| the hot experts: Humming's w1 1.39, `hot.cu`'s w2 0.73, `moe_align_block_size` 0.21 | 2.33 |
| `finish_kernel`: the wait for the CPU's experts, and the sum | 1.65 |
| the all-reduces and all-gathers | 1.21 |
| the GDP's `o_proj` in BF16 through cuBLAS (below `MIN_ELEMENTS` with TP 2) | 0.63 |
| other kernels (norms, the GDP's recurrence, the indexer, the sparse attention, top-k, ...) | 2.80 |
| (`predict_kernel` on its own stream, one program next to the rest) | (2.45) |

Since the [faster CPU kernel](#the-cpu-kernel-part-2-2026-12-20) and the [preloaded experts](#the-next-blocks-experts-in-the-l3-caches-and-several-requests-2026-12-20),
the CPU's experts are usually there first: the GPU computes for 278 µs (median) between a block's request to the CPU and
`finish_kernel`, and waits there for more than 5 µs in only 30 % of the blocks. So the GPU's own kernels set the pace now. A block's
work between `finish_kernel` and the next request (the latent up-projection, the residual, the next router and down-projection; 63 µs in
the median) is always on the critical path; the work before `finish_kernel` only where the CPU is faster.

**The kernels near their limit (not changed):**

- **The dense layers.** `torch.sum` reads 404 GB/s from 400 MB on an RTX A4000 (of 448), 366 GB/s from 28 MB and 268 GB/s from 6 MB; the
  split kernel reads 320-365 GB/s from 3-28 MB and 386 GB/s for the lm_head (403 MB). A CUDA-core GEMV (16 bytes per lane and load, the
  loads of x shared by 1-4 rows per warp, the inputs split between 1-8 warps; 16 variants per shape), in CUDA graphs over distinct
  weights, µs:

  | Weight (per GPU) | 1 token: Triton | CUDA | 3 tokens: Triton | CUDA | 4 tokens: Triton | CUDA |
  |---|---|---|---|---|---|---|
  | GDP in_proj 9216 x 3072 int8 | 84.8 | 73.5 | 77.7 | 76.2 | 77.7 | 79.1 |
  | shared expert w1 2048 x 3072 int8 | 19.4 | 17.9 | 19.5 | 19.9 | 19.5 | 22.0 |
  | shared expert w2 3072 x 2048 int8 | 19.1 | 17.9 | 19.2 | 22.3 | 19.2 | 23.9 |
  | router 512 x 3072 BF16 (FP32 out) | 7.1 | 5.8 | 7.1 | 7.0 | 7.1 | 7.5 |
  | latent down-projection 768 x 3072 BF16 | 14.5 | 13.5 | 14.5 | 13.7 | 14.5 | 14.0 |

  Faster only for one token; decode steps verify 3-4 (the drafts), where the arithmetic of the CUDA cores costs more than the tensor
  cores' `tl.dot`. **Not adopted.**
- **Humming's w1 of the hot experts**: ~30 µs + ~5 µs per expert for 4 tokens (~280 GB/s). Of 75 tile variants, the best
  (`block_shape` 8 x 128 x 64, 4 CTAs per SM) took 3-5 µs less per call (45.1 instead of 48.1 µs for 8 experts). **Not adopted**: ~0.1 ms
  per step, another order of the sums, and the change below hides most of this kernel.

**The changes** ([`agx_int8.py`](../agx_ai/vllm/nemochonk/agx_int8.py), [`agx_offload.py`](../agx_ai/vllm/nemochonk/agx_offload.py)):

1. **The GDP's `o_proj` in int8** (`NEMOCHONK_INT8_OPROJ`, on by default): 3072 x 768 per GPU with TP 2, below `MIN_ELEMENTS`, so it
   stayed in BF16 and went through cuBLAS (21 µs in the trace). In int8 with the split kernel 8.9 µs, 30 times per step. With one GPU
   (`../vllm-rtx3090-mistral5`, 3072 x 1536) it was converted already.
2. **The hot experts next to the mixer** (`NEMOCHONK_HOT_EARLY=1` in [`docker-compose.yml`](docker-compose.yml); off in the code, as
   the RTX 3090's configuration has not been tested with it): Humming's w1 and `hot.cu`'s w2 start on another stream right after the
   request to the CPU, as they need only the block's input and the experts' slots, and `finish_kernel` waits for that stream. They read
   ~15 MB per block while the mixer runs its small kernels and all-reduces, which leave the VRAM's bandwidth idle.
3. **The latent projections in int8** (`NEMOCHONK_INT8_LATENT=1` in `docker-compose.yml`, off in the code): the routed experts'
   down- and up-projections (768 x 3072 and 3072 x 768, on both GPUs), which lie between the MoE blocks: ~9 instead of ~14 µs each.
   [Tested before](#prompts-without-the-wait-for-the-cpu-2026-12-20) together with `NEMOCHONK_DIRECT=3`, with 225 MiB more VRAM; this did not
   reproduce: alone, the idle VRAM is 32 MiB less, and the peaks are the same.
4. **A fix:** the next block's router on the prediction's stream used the same counters of the split kernel's parts as the kernels of
   the main stream, so that two kernels at the same time could add up each other's parts. It now has its own. This could happen before:
   in the trace of the published image, the router ran at the same time as split kernels with parts 7205 times in 610 steps (5213 times
   the sparse attention's qkv, 3 parts). No wrong answers were seen in the tests before or after (retrieval, `parallel_check`), so whether
   it ever hit is not known.

**Served** (starts in alternating order, as two starts differ by up to 6 %; ms per decode step from the metrics; the VL servers running and
idle):

| | Chat | Edits | 32k of context | Prompts of 32k | VRAM idle |
|---|---|---|---|---|---|
| Before (4 starts; the published image with the fix of item 4 and the switches off) | 15.35-15.87 (15.52) | 16.79-17.15 (16.89) | 16.02-16.45 (16.15) | 3574 t/s | 13055 / 12992 MiB |
| **1 and 2** (4 starts) | 14.79-15.35 (**15.05**, -3.0 %) | 16.03-16.66 (**16.31**, -3.5 %) | 15.46-15.99 (**15.76**, -2.4 %) | 3573 t/s | 13135 / 13072 MiB |
| 1 and 2 (3 more starts) | 14.82-15.16 (14.98) | 16.14-16.38 (16.23) | 15.41-15.60 (15.53) | | |
| **1, 2 and 3** (3 starts, alternating with the line above) | 14.57-14.76 (**14.68**, -2.0 %) | 15.84-16.12 (**15.93**, -1.8 %) | 15.39-15.70 (15.56, +0.2 %) | | 13103 / 13040 MiB |

Together about 5 % shorter steps in chat and edits (the products of the two comparisons), and ~2 % at 32k, where the CPU limits more often. The CPU answered in 242 µs on
average (per request) in the starts before and 251-255 µs in the others, so the gain is not a faster CPU. The peaks of the VRAM in these tests
were 14.8-15.2 GB per GPU in all variants.

**Quality:** retrieval 88/88 at 9k and 33k tokens before and with each change; the mean KLD of the answers against those before was 0.0011
with 1 and 2, and 0.0010 with 1, 2 and 3 (the noise floor between two runs of the same image: 0.0009-0.0011). `parallel_check` with 4
clients: 138 answers, all right.

**What changed in the step** (the trace with 1 and 2): the GPU computes for 248 instead of 278 µs between the request to the CPU and
`finish_kernel` (median), and now waits for the CPU in 48 % of the blocks instead of 30 %. The kernels beside each other take longer
each (Humming's w1 1.95 instead of 1.39 ms per step), but less of them is on the critical path. So in half of the blocks the CPU is the
limit again; the work between the blocks (63 µs in the median, item 3) is not.

**The whole** (the published image with the two changed modules mounted, i.e. the files that the next build copies; the VL servers
running and idle; one start): chat 126 t/s, long answers 134, edits 201; 137 / 125 / 133 t/s at 6.4k / 32k / 100k, prompts there
2778 / 3569 / 3568 t/s (single starts vary with the drafts; the tables above compare the steps); retrieval 131/132 at 9k, 33k and 101k tokens
(130-132 before); `parallel_check` with 4 clients: 175 answers, all right; peak VRAM 15295 / 15222 MiB (15403 / 15198 before). In another
start, a prompt of 1040032 tokens: 2045 t/s (2033 before), generation there 84 t/s (77), peak VRAM 14795 / 14732 MiB.

## 2026-12-21: the order of the prefetch (not run here yet)

From `../vllm-rtx3090-mistral5` (its README.md, "The CPU's experts in the L3 caches"), in the shared image:

- The prefetch reads w1 of all predicted experts first, then their w2. Offline on the 3970X with two servers on this machine's
  layout of cores: 344-345 instead of 353-354 µs per request at 260 µs of idle time, 317 instead of 321-323 at 400 µs.
- The boards have 8 lists instead of 4 (for one GPU on the 3970X's 8 CCXs); with tensor parallelism, the servers use as many as
  before.

## 2026-12-20: a faster CPU kernel

Decode steps 1.5-2.2 % shorter (chat 15.66 instead of 15.89 ms, edits 17.13 instead of 17.41), prompts of 32k tokens 2 % faster, both
kernels alternating in one start. Details below: "The CPU kernel, part 2".

- The CPU kernel of the experts: 20-35 % less time per expert in the L3 cache, bit-identical, the same layout in the RAM. Experts that
  come from the RAM are limited by its bandwidth as before.

### The CPU kernel, part 2 (2026-12-20)

Since the next block's experts are read into the L3 caches in advance, a part of them no longer waits for the RAM, and there the
kernel's arithmetic counts. [`expert_kernel.h`](../vllm-mistral5/experts/expert_kernel.h) again, with the weights' layout in the
RAM and all results unchanged: bit-identical to the kernel before in 420 comparisons of whole experts (1-12 tokens, random and
extreme weights and inputs). Only blocks of inputs that are all below 2^-64 now count as zeros, so that the added exponents cannot
wrap around.

**Where the limit is**, µs per expert. One thread with the weights in its L3 cache, and all 16 threads with them in the RAM:

| Tokens per expert | 1 thread, L3: before | after | reading the same bytes | 16 threads, RAM: before | after | reading |
|---|---|---|---|---|---|---|
| 1 | 210 | **138** | 28 | 48.9 | 47.7 | 47.1 |
| 2 | 324 | **250** | 34 | 54.6 | 53.7 | 51.3 |
| 3 | 451 | **358** | 37 | 58.6 | 56.8 | 53.0 |

So a faster kernel can gain almost nothing for experts that come from the RAM, and up to a third for those in the caches. The changes:

- **w1** (122 -> 82 µs for one token): the weights are decoded once with their signs, and x's sign is applied to them (before: their
  magnitudes and their signed values, i.e. two lookups each); the scales, powers of two, are added to the exponents of x's scales instead
  of being multiplied; two rows at a time, as each row's sum is a chain of dependent additions. Four rows were 11 % faster in the caches,
  but 1.5 times as slow from the RAM; without the software prefetch, w1 took about twice as long from the RAM.
- **w2** (83 -> 52 µs for one token, 219 -> 154 for three): the active neurons from a bit mask instead of a loop over all; one function
  compiled for each number of active pairs (1-16), chosen once per block of neurons, as loops of varying lengths cost more in
  mispredicted branches than the arithmetic; two int16 sums at a time are widened to int32, and they go to the output without
  an array in between; each token reads only its own neurons' rows, not those of the other tokens.
- **The server** prepares x once per request instead of once per job (up to 16 jobs per expert), and puts the outputs in order once.

`bench_server.cpp`, both servers, µs for the slower one (4 runs each, alternating, the same within ~1 %; `POOL_GB=6 PLACE=fast`, as otherwise
each run gets another part of the RAM, and the same kernel took 271-302 µs):

| Experts per server x tokens per expert | With the prediction: before | after | Without it: before | after |
|---|---|---|---|---|
| 5 x 1 | 265 | **234** (-12 %) | 332 | 318 (-4 %) |
| 5 x 2 | 353 | **294** (-17 %) | 418 | 371 (-11 %) |
| 6 x 4 | 642 | **521** (-19 %) | 682 | 580 (-15 %) |

**The served model**, with both kernels in one library for this test and switched between the requests of one start, as two starts differ by more
than the gain (4 rounds in alternating order; the same kernel twice: 15.72 and 15.74 ms):

| | Chat | Long answers | Edits | 32k of context | Prompts of 32k |
|---|---|---|---|---|---|
| Before, ms per step | 15.86-15.93 (15.89) | 15.51-15.63 (15.57) | 17.33-17.50 (17.41) | 16.09-16.90 (16.51) | 3509-3537 t/s |
| **After** | 15.55-15.72 (**15.66**) | 15.30-15.40 (**15.34**) | 17.07-17.20 (**17.13**) | 15.61-16.63 (**16.16**) | **3578-3602 t/s** |
| | -1.5 % | -1.5 % | -1.6 % | -2.2 % | +2 % |

The CPU answers a request in 212-250 instead of 232-274 µs, but in most blocks the GPU has other work meanwhile. With 1 / 2 / 4
agents (16k tokens of context each, 4 runs of each kernel) the mean total rose from 96 / 132 / 158 to 99 / 140 / 163 t/s; single runs overlap.

**The whole** (the built image before that check for tiny inputs, which costs no measurable time; one start): chat 123, long answers 129, edits 195 t/s; 132 / 119 / 136 t/s at 6.4k / 32k / 100k, prompts there 2772 / 3581 /
3561 t/s (the tokens per second of single starts vary with the drafts; the table above is the fair comparison); retrieval 130/132 (130-132 before);
`parallel_check` with 4 clients: 177 answers, all right; peak VRAM 15403 / 15198 MiB. 1M tokens were not measured again.

**Not done:** a transposed layout of w1 (32 neurons at a time, so that the scales are applied once per 32 inputs). By the count of the
instructions it would save another ~15-30 % of w1, i.e. less than 1 % of a step, but the kernels of the GPUs and of the Radeon VII read
the same layout.

## 2026-12-20: the next block's experts in the L3 caches, several requests

Decode steps 3-8 % shorter (chat 16.1 instead of 17.0 ms, edits 17.6 instead of 18.3, 32k of context 17.0 instead of 18.5; 6 and 5
starts). Details below: "The next block's experts in the L3 caches, and several requests".

- `NEMOCHONK_PREDICT=1`: while they wait, the CPU threads read the cold experts that the next block probably needs, predicted by its
  router from this block's input.
- Up to 4 requests at once (`max-num-seqs: 4`, `prefill-schedule-interval: 32`): four agents 157-165 t/s in total; one after another, they got what a single one gets (92-108).
- The shared code's changes of the day (`../vllm-rtx3090-mistral5/changelog.md`) tested here: the fixed copy of the K/V costs nothing.

### The next block's experts in the L3 caches, and several requests (2026-12-20)

**The idea** was the first one of TODO.md: the decode steps wait for the CPU, whose speed the RAM's bandwidth limits, but the RAM is
idle between two blocks. The residual changes slowly from block to block, so the router of block b + 1, applied to the input
of block b, predicts which experts block b + 1 will use. With `NEMOCHONK_PREDICT=1`, a GPU kernel posts those of
them that are cold ([`predict.cu`](../vllm-mistral5/experts/predict.cu)), and the 16 expert threads read their weights into their
L3 caches (4 x 16 MB) until the next request comes ([`server.cpp`](../vllm-mistral5/experts/server.cpp), `prefetch`). This needs no VRAM
and no copies over PCIe, and a wrong or late prediction changes nothing in the output. An L3 cache belongs to 4 cores, so each half of an
expert's neurons now has its own list of jobs, which the cores that have read it take first.

**How good is the prediction?** Offline, on the router inputs of 15000 tokens of real answers (45 topics, steps of 3 tokens, 96 hot experts):

| Predictor | Cold experts found | Predicted ones that are used |
|---|---|---|
| the experts of the step before in the same block | 15 % | 15 % |
| **the next block's router, its top 10** (adopted) | 63 % | 57 % |
| the same with a correction fitted to recorded inputs (42 MB of weights) | 70 % | 69 % |

In the served model: 56 % found, 47 % used. A linear map fitted to code and documentation looked as good on
text of the same kind (62 % / 64 %), but found 42-46 % with only 16-19 % used in the served chats: test such a fit on the model's own answers.

**Decode steps**, ms per step from the server's counters (the time of the decode steps / their number, so without the luck of the drafts;
the VL servers running and idle, starts in alternating order; range and mean):

| | Chat | Long answers | Edits | 32k of context |
|---|---|---|---|---|
| Without (5 starts) | 16.6-17.7 (17.0) | 15.9-16.8 (16.2) | 18.1-18.9 (18.3) | 18.2-19.1 (18.5) |
| **With** (6 starts) | 15.9-16.2 (**16.1**) | 15.5-15.8 (**15.6**) | 17.4-17.8 (**17.6**) | 16.8-17.3 (**17.0**) |
| | -5 % | -3 % | -4 % | -8 % |

- The CPU answers a request in ~280 instead of ~350 µs (4.8 experts). Only a part of it shortens the step, as in most blocks the GPU has
  other work for ~260 µs. Only 20-35 % of the preloads are complete when the next request comes.
- With the two kernels of the prediction on the GPU's main stream, the gain was nearly lost (chat 16.7, edits 18.4 ms): they
  now run next to the block's mixer, and nothing waits for them.
- `bench_server.cpp` with `NEMOCHONK_PREDICT=1` shows the CPU's part without the GPUs (`RECALL`, `PRECISION`).

**Up to 4 requests at once** (`max-num-seqs: 4`, from the RTX 3090's configuration, now also with tensor parallelism). Agents with 16k tokens of
cached context each (`concurrent_agents --depth 16000 --max-tokens 400`), tokens per second in total, including the time to the first token:

| Agents | Without the prediction (3 runs; 2 agents: 2) | With it (4 runs) |
|---|---|---|
| 1 (also the total of several with `max-num-seqs: 1`, as they take turns) | 92-100 | 95-108 |
| 2 | 127-128 | 124-138 |
| 4 | 151-156 | **157-165** |

A single request is as fast as before (chat 16.1, edits 17.5-17.7 ms per step with both). `parallel_check` (4 clients, prompts of random lengths):
207 answers with the prediction and 199 without it, all right. It costs 200-300 MiB of VRAM per GPU. With four requests of 60k tokens
next to images of 1540 x 1540 to Mistral and of 1536 x 1536 to both VL servers, the peak was 14953 / 15166 MiB (~800 MiB below the
limit), without errors. An image then took 21-35 s instead of 3.8 s alone, as the copies from the RAM share the PCIe links.

**The published image against the one before** (`60354d7` with the fixed copy of the K/V in the VRAM against `0f26bf7`): edits 193-195
against 196 t/s, chat 117-122 against 117, so the fix costs nothing measurable. Retrieval 130/132 (132 and 130 before).

**The whole** (this section's default): retrieval 131/132 at 9k, 33k and 101k tokens; 1040032 tokens in 8.5 min (2033 t/s, as before),
generation there 77 t/s, peak VRAM 15235 / 14992 MiB (after the other tests in the same start). The KLD was not measured: the
prediction only changes which thread computes what, i.e. the order of sums.

**Not worth it:** the experts' sums of prompt chunks in BF16 instead of FP32 in the all-reduce (half of the bytes): 3481-3510 against 3456-3495 t/s at
32k, within the spread. Kept, as decode steps did so already.

## 2026-12-20: prompts without the wait for the CPU

Prompts of 32k tokens at 3476-3493 t/s (3012-3030 before, alternating), 100k at 3521 t/s (3114-3179); short prompts and generation
unchanged. Details below: "Prompts without the wait for the CPU".

- The CPU gets only the tokens of a prompt chunk that its experts need, and its share of the experts follows measured costs of
  the CPU and the GPU (`agx_share.py`).
- Not adopted: cold experts on the GPUs in heavy blocks, both hardware threads per core, the experts' projections in int8.

### Prompts without the wait for the CPU (2026-12-20)

A trace with the kernels' names (Nsight Systems in the container, `nsys launch --trace=cuda --cuda-graph-trace=node` around `vllm
serve`; edits at 183-185 t/s, so hardly slower than without it) showed what the counters [below](#where-the-time-goes-without-a-tracing-profiler-2026-12-20)
could not: in a 32k prompt, nothing ran on GPU 0 for 20 % of the time, mostly in gaps of ~18 ms in nearly every MoE block and
chunk. The GPUs waited for the CPU, which computes the least used of a chunk's cold experts. Two causes:

1. **A cost that did not depend on the CPU's share.** Each of the 8 threads cleared and added up an output for all 8192 tokens of the
   chunk (25 MB per thread), although the experts of the CPU had only ~1400 of them. It now gets only the tokens that it needs.
   A better split alone did not help before this (1.8 s of waiting per 32k prompt before and after).
2. **The split** ([`agx_share.py`](../agx_ai/vllm/nemochonk/agx_share.py)) left out the GPU's other work on the block. Measured on 552
   blocks each, with random splits and chunks of 96 to 7744 tokens: the GPU 2.0 ms + 0.097 per copied expert + 0.0043 per token
   of the chunk (median error 8 %), the CPU 0.11 ms + 0.041 per expert + 0.016 per pair (15 %; ~17 % more while the GPU copies). Both
   are corrected by the measured times. A first version learned one factor for each block from the large chunks, which made prompts of 2200 tokens 26 %
   slower.
   (Since 2026-12-20 the time of the CPU is measured itself, instead of only how long the GPU waited for it; not run here yet.)

Two starts each in alternating order (`bench_http.py --tests chat depth edit`, the VL servers running and idle):

| | 2200 tokens | 32k | 100k | Chat, ms per step | Long answers | Edit |
|---|---|---|---|---|---|---|
| Before | 1495 / 1506 t/s | 3012 / 3030 t/s | 3114 / 3179 t/s | 16.0 / 16.8 | 15.6 / 15.7 | 17.7 / 18.1 |
| **After** | 1568 / 1415 t/s | **3476 / 3493 t/s** | **3522 / 3521 t/s** | 16.3 / 16.5 | 15.7 / 15.7 | 17.7 / 18.1 |

The whole: retrieval 131/132 at 9k, 33k and 101k tokens (the image before: 132 and 130 in two runs), mean KLD 0.0011 against 0.0009
between those two. 1040032 tokens in 8.5 min (2032 t/s, 2012 before): most of that time is other work. Peak VRAM
there 14503 / 14440 MiB (text only).

**The decode steps: three changes tested, none adopted.** The trace of an edit (430 steps of 16.9 ms, 4 tokens each): the int8 dense
layers 7.0 ms, the wait in `finish_kernel` 3.4, the hot experts 2.3 (w1 1.3, w2 0.7, their order 0.2), the all-reduces 0.8, the BF16 and FP32
projections of the experts and the router ~1.2. The CPU answers after 314 µs in the median and 387 on average, while the GPU has other work
for ~260; the slowest tenth takes more than 637 µs and the slowest hundredth more than 900. ms per step, means over the starts:

| Variant (starts) | Chat | Long answers | Edit | 32k (and 100k) |
|---|---|---|---|---|
| Default (8; range) | 16.0-16.9 | 15.3-16.2 | 17.4-18.6 | 17.4-19.2 |
| The GPUs compute cold experts only in blocks with 6 or more (`NEMOCHONK_DIRECT=3`, `_OFFSET=1.6`) (4) | 16.0 | 15.5 | 17.6 | 18.0 |
| Both hardware threads of the CPU servers' cores (2) | 16.7 | 15.9 | 18.0 | 17.8, prompts 15-20 % slower |
| The experts' projections in int8, with the line above the last one (2) | 15.8 | 15.4 | 17.4 | 18.1 |

- The first looked 3-5 % faster in its first two starts and not in the next two: the starts differ by as much, as they get
  other places in the RAM.
- int8 projections: 9 instead of 14 µs each in isolation, KLD at the noise floor (0.0024 against 0.0023), ~1 % faster steps, but 225 MiB more VRAM
  per GPU for a reason that was not found. Not worth the smaller margin. (Adopted on 2026-12-21, alone and with the VRAM unchanged:
  [The GPU's work in decode steps](#the-gpus-work-in-decode-steps-2026-12-21).)

### Where the time goes, without a tracing profiler (2026-12-20)

The GPUs' hardware counters, sampled every 10 µs by Nsight Systems from outside the container, so that the server runs at its
normal speed: `nsys profile --trace=none --sample=none --cpuctxsw=none --gpu-metrics-devices=all
--gpu-metrics-frequency=100000 sleep 25` during `bench_http.py`. A step is the time between two lm_heads (~1 ms at 97 % of
the memory's bandwidth). GPU 0, ms per step; GPU 1 is within 0.15 ms. **With the image of commit `882d378`, which always drafts 3 tokens** (the
published image had not been rebuilt when the server started), so the chat steps are longer than with the present default:

| What the GPU does | Edit (597 steps) | Chat (909) | 32k of context (147) |
|---|---|---|---|
| **waits, mostly for the CPU's experts**: cores nearly idle, no memory reads, for 40 µs or longer | **4.9** | **5.3** | **5.4** |
| the same for less than 40 µs (also all-reduces and the starts of kernels) | 0.9 | 0.8 | 0.8 |
| the lm_head | 1.0 | 1.0 | 1.0 |
| other kernels at 80 % or more of the memory's bandwidth | 5.1 | 5.0 | 4.9 |
| kernels at 40-80 % of it | 3.3 | 3.3 | 3.6 |
| kernels below 40 % of it | 3.5 | 3.2 | 4.1 |
| cores nearly idle with PCIe traffic (one place per step, after the lm_head: probably the exchange of the logits) | 0.2 | 0.3 | 0.4 |
| nothing in flight on the GPU | 0.1 | 0.1 | 0.1 |
| **Step** | **19.0** | **18.9** | **20.2** |

- The steps explain the whole time per token: 3.51 tokens per 19.03 ms are 184 t/s, as measured by the client.
- **The wait is 26-28 % of a step.** 76 % of it is in waits of more than 200 µs (median 170, the longest tenth above
  490 µs). Both GPUs wait at the same time (27 % of the time, against 4 % for each alone), so it is the shared CPU pool and not
  an imbalance. Across the steps, 1 ms less wait goes with a 0.85 ms shorter step in edits (a correlation, not an experiment);
  without any wait it would be ~14.9 ms.
- **The kernels:** a step reads 3.8 GB on each GPU, 8.7 ms at 97 % of the bandwidth, but the GPU is busy for ~14 ms. Which
  kernels they are: [above](#prompts-without-the-wait-for-the-cpu-2026-12-20).
- **vLLM's own work costs nothing here:** the 1.5 ms of idle time in the [earlier profile](#the-experts-follow-the-conversation-2026-12-19)
  came from the torch profiler.
- **Prompts** (7.5 s of a 32k prompt): the cores compute without a copy for 47-50 % of the time, and during a copy of experts for 14-15 %; they
  are nearly idle during a copy for 5 %, and nearly idle without a fast copy for 31-34 %, which the trace [above](#prompts-without-the-wait-for-the-cpu-2026-12-20)
  explained: mostly the wait for the CPU. The links are used at 29 % on average, so the copies of the
  experts are not the main limit, as was assumed below.

## 2026-12-19: drafts by acceptance, larger prompt chunks

With the VL servers idle: edits 190-195 t/s (182 before, on the same day), 1M tokens in 8.6 min (11), prompts of 100k tokens at
2971-3054 t/s (2725-2899); chat unchanged (117-120). Details below: "Drafts by acceptance and larger prompt chunks".

- `NEMOCHONK_DRAFTS=2,3`: a third drafted token while nearly all are accepted.
- `max-num-batched-tokens` 8192 instead of 4096.
- Fixed: replacements of experts in the VRAM could be put in place in the wrong order, which overwrote other data and broke
  all later answers (rare with the default settings; shared code).
- Not adopted: other constants of the experts' scores, int4 to 6-bit dense layers, one all-reduce per MoE block.

### Drafts by acceptance and larger prompt chunks (2026-12-19)

The optimizations of TODO.md that could be tested without other hardware. Generation in t/s, in brackets the ms per decode
step; `bench_http.py --tests chat depth edit --depth 6400 32000 --repeat 2 --long-requests 1 --chat-n-predict 256`, then
`--tests chat --repeat 1 --chat-n-predict 1500`, with the VL servers idle; means of three starts each in mixed order, all with
the fix below:

| Variant | Chat | Long answers | 6.4k | 32k | Edit | Cold experts per block and GPU |
|---|---|---|---|---|---|---|
| Before (2 drafts) | 122 (15.3) | 127 (15.1) | 124 (15.5) | 129 (15.4) | 182 (15.3) | 4.2 |
| Other constants of the experts' scores | 124 (15.2) | 128 (15.1) | 125 (15.5) | 126 (15.6) | 180 (15.4) | 3.5 |
| The same constants, 2 or 3 drafts by the acceptance | 123 | 127 | 128 | 128 | **193** | 3.8 |

The speeds of the first row are ~10 % above those of the same settings earlier the same day (chat 109, edits 167 t/s,
[below](#the-experts-follow-the-conversation-2026-12-19)); the cause is not known, so compare only within this table. (All three had
the ranking's share in the scores halved per GPU, which changed the cold experts by less than 0.5 % in the replay and
was reverted.)

- **The number of drafts follows the acceptance (adopted, `NEMOCHONK_DRAFTS=2,3`):** edits +6 %, the rest within the spread.
  Always 3 drafts (one start): edits 190, the code contexts 137, but chat 119 and long answers 123 t/s, as a step takes ~16 %
  longer. The scheduler now averages over the last ~16 steps how often the drafts were accepted, and asks for a third one while
  its expected acceptance is worth the longer step ([`agx_draft_count.py`](../agx_ai/vllm/nemochonk/agx_draft_count.py)).
  Changing the number within an answer does not change the output beyond the noise: in six greedy edits of Python files
  (1000-6200 tokens each, two runs), the KLD against always 3 drafts was 0.0007-0.0011 over the ~16300 tokens that the answers
  have in common, against 0.0005-0.0007 between two runs with 3 drafts, without growing along the text. All files were complete.
- **Prompt chunks of 8192 tokens (adopted):** the copies of the experts over PCIe are a part of the time, and a chunk uses
  nearly all experts whatever its size. 4096 / 6144 / 8192 tokens: 2924 / 3057 / 3081 t/s at 32k and 2899 / 3082 / 3149 t/s at
  100k (one start each, two prompts), the same at 6.4k. 1040032 tokens took 8.6 min, against 11 min
  earlier the same day (not alternated; 5-9 % is what the comparison above shows), without more VRAM.
- **The experts' scores (not adopted):** a replay of the usage of 64 conversations, 6 long answers, edits and code
  contexts chose a half-life of 150 steps, smaller weights for the old scores, the ranking and the prompt, and new choices
  every 2 steps. There were 17 % fewer cold experts in the served model too, but the steps took as long as before: there
  are also more copies. The constants can be set now (`NEMOCHONK_ADAPT_HALF_LIFE`, `_CARRY`, `_PRIOR`, `_PROMPT`,
  `_FACTOR`, `_MARGIN` and `_INTERVAL`).
- **Fewer bits for the dense layers (not adopted):** the KLD against int8 (the log-probabilities of 5 texts of 1500 tokens,
  `quality_http.py --tests prompts`, 256-token chunks without drafts; means of the texts), with weights rounded to fewer levels:

  | Weights | Mean KLD | Perplexity (of the 5 texts) |
  |---|---|---|
  | int8 again (the noise floor) | 0.0017 | -0.5 to +0.1 % |
  | int4 with a scale per 32 values: the recurrence's inputs (`wqkv_gate`) | 0.0059 | -0.5 to +0.4 % |
  | 5 bits with a scale per 32 values: the recurrence's inputs | 0.0029 | -0.2 to +0.2 % |
  | int4: the shared experts and the dense blocks | 0.021 | -1.1 to +2.1 % |
  | 6 bits with a scale per 128 values: all layers | 0.0056 | -0.7 to +0.5 % |
  | 5 bits with a scale per 32 values: all layers | 0.0094 | +0.5 to +1.1 % |

  The limit set before was 0.003, which only 5 bits for `wqkv_gate` met. But fewer bits are slower already at 6: a Triton kernel with the same tiles took 99.5 instead of 77.4 µs
  for `wqkv_gate` (9216 x 3072), 25 instead of 19 µs for the shared experts' layers and 1339 instead of 1154 µs for the
  lm_head, as unpacking costs more than the smaller reads save.
- **One all-reduce for the routed and the shared experts of a block instead of two (not adopted):** 15.0 / 15.2 / 15.6 / 15.4 ms
  per step in chat, at 6.4k, at 32k and in edits, against 15.0 / 15.3 / 15.6 / 15.3 (two starts each).
- **The lm_head has nothing to gain:** TODO.md had half of its size.

**A race fixed on the way:** in one start with other constants, every answer after some minutes was broken (no draft was accepted
any more) until the server was restarted. New experts are copied in two buffers, and the replacements were put in place in the
order of the buffers, not of the copies. A later batch can replace an expert that an earlier one is still bringing in:
then this expert had no slot yet, and the weights were written in front of the first slot, over other data in the VRAM. With
frequent replacements, a build that stops at such a write did so within the first answers. With the default constants it did
not happen in 54 answers and 9 edits, so it was rare, but possible since `NEMOCHONK_ADAPT` exists (also on the RTX 3090). Now the
batches are put in place in the order of the copies, and a batch that does not fit stops the server
([`placement.cu`](../vllm-mistral5/experts/placement.cu)): no errors in 72 answers of up to 1500 tokens with ~15
replacements per step.

**Quality:** retrieval 88/88 at 9k and 33k and 42/44 at 101k tokens, the same 132 answers as before, mean KLD 0.0011 and 0.0015
(the noise floor is 0.0010).

## 2026-12-19: the experts follow the conversation

With the VL servers idle: edits 167-168 t/s (117-123 before), long answers 117-119 t/s (101-106), chat 107-111 t/s (102-111),
1M tokens in 11 min (15.5 before the merge). Details below: "The experts follow the conversation".

- `NEMOCHONK_ADAPT=1` and `NEMOCHONK_KV_VRAM=64512` by default, as on the RTX 3090, and 48 instead of 52 experts per block per GPU
  to make room for them. `mem_limit` 92g instead of 80g (9.4 GiB more of experts in RAM).
- Fixed: a crash at the first request with `NEMOCHONK_KV_VRAM` (an int32 overflow in the kernel that writes the K/V rows; shared
  code).
- A new profile of a decode step, and the optimizations that follow from it (TODO.md).

### The experts follow the conversation (2026-12-19)

Two features of the RTX 3090's configuration ([`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md)), now on here
too: `NEMOCHONK_ADAPT=1` exchanges the experts in the VRAM while the model generates, so that the ones that the
conversation uses are there, and `NEMOCHONK_KV_VRAM=64512` keeps the latest 64k tokens' K/V rows in the VRAM as well. With TP,
each GPU exchanges only its own experts, on its own. `bench_http.py --tests chat depth edit --depth 6400 32000 100000
--repeat 2 --long-requests 1 --chat-n-predict 256`, then `--tests chat --repeat 1 --chat-n-predict 1500` (the long answers);
with the VL servers idle. Generation in t/s, in brackets the ms per decode step (from the speed and the draft acceptance, so
without the luck of the drafts); means of two or three starts, in mixed order:

| `ADAPT` | `KV_VRAM` | `HOT` | Chat | Long answers | 6.4k | 32k | 100k | Edit | Cold experts per block and GPU | Peak VRAM in this test |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 52 | 107 (17.6) | 103 (18.6) | 100 (20.0) | 107 (19.2) | 108 (21.3) | 120 (22.7) | 6.0 | 14841 / 14958 MiB |
| 0 | 64512 | 52 | 103 (18.0) | 102 (19.0) | 108 (18.8) | 108 (18.2) | 113 (21.4) | 124 (22.5) | 6.1 | 15147 / 15262 MiB (one start) |
| 1 | 0 | 52 | 113 (16.7) | 116 (16.5) | 109 (18.1) | 115 (18.0) | 123 (19.3) | 157 (17.7) | 4.0 | 15129 / 15442 MiB |
| 1 | 64512 | 52 | 111 (17.1) | 118 (16.3) | 116 (17.2) | 120 (16.6) | 128 (18.7) | 171 (16.2) | 4.0 | 15441 / 15840 MiB |
| **1** | **64512** | **48** | **109 (17.3)** | **118 (16.5)** | **108 (17.2)** | **116 (16.8)** | **128 (19.0)** | **167 (16.5)** | 4.3 | 14963 / 15436 MiB |
| 1 | 64512 | 44 | 106 (17.8) | 113 (17.0) | 110 (17.6) | 117 (17.3) | 121 (19.3) | 163 (16.9) | 4.6 | 14941 / 15390 MiB |

- **The experts** are the large gain: 22 % less time per step in edits, 11 % in long answers, little in short answers on
  changing topics (the chat test). The prompts' speed did not change by more than the spread between starts.
- **The K/V** shorten the steps by another 3-9 % beyond 2048 tokens of context, where the sparse attention selects its rows.
- **48 instead of 52 experts per block**: 1-2 % slower and 392 MiB less when idle. CUDA can use ~15985 MiB, and one start with 52
  peaked at 15840 MiB, without any images. With 48 and images on all servers at once (1540 x 1540 to Mistral, 1536 x 1536 to
  both VL servers, `bench_rerank.py --image-size`), the peak was 15307 / 15550 MiB, without errors. In another
  start, with 4 reranker and 16 embedding requests with images at once: 14773 / 15308 MiB. The margin is thus at least ~430 MiB.
- **1040032 tokens:** 11 min (1574.8 t/s), generation 75.2 t/s there, peak 14967 / 15302 MiB (after the other tests in the same
  start). Before the merge: 15.5 min and 44.8 t/s; which of the day's changes gave how much was not measured.
- **RAM:** all experts are in the RAM (2 x 23.1 instead of 2 x 18.4 GiB), as the ones in the VRAM can become cold: 70-75 GiB in
  the container, up to 85 GiB at the start (with `NEMOCHONK_PLACE_EXTRA`), so `mem_limit` is 92g instead of 80g.
- **Quality:** retrieval 88/88 at 9k and 33k tokens with the same answers as the configuration before, mean KLD 0.0011 (3796
  positions; noise floor 0.0010). At 101k tokens, where the K/V rows in the VRAM wrap around, 42/44 with both features and
  without them, the same 44 answers (mean KLD 0.0014).

**A crash fixed on the way:** with `NEMOCHONK_KV_VRAM` on, the first request ended in an illegal memory access. The kernel that
writes the K/V rows multiplied the distance between the copies by 16, and Triton passes a Python integer that fits as an int32:
if the buffers are 2-32 GiB apart, as all 18 were here, the product overflows. Now in 64 bits (`nemochonk.patch`). The RTX 3090's
configuration has the same code; whether it can crash depends on the addresses that it gets.

**A new profile of a decode step** (as [below](#a-decode-steps-profile), 400 tokens after a short prompt, GPU 0; with the
profiler 19.2 ms per step, 17.7 of them busy):

| Part | ms per step | Share |
|---|---|---|
| the int8 dense layers (`_split_kernel`), incl. 1.0 for the lm_head (403 MB, so ~400 GB/s) | 7.0 | 38 % |
| `finish_kernel`: the wait for the CPU's experts and the sum | 2.9 | 16 % |
| the all-reduces | 1.5 | 8 % |
| the hot experts (`humming` w1 1.3, `hot_kernel` w2 0.6) | 1.9 | 10 % |
| the copies of experts and K/V from the RAM (on other streams) | 1.1 | 6 % |
| the GPU idle | 1.5 | |

The wait is short in most blocks (median 12 µs) and long in a few (a tenth above 298 µs), evenly spread over the 29 blocks: it
depends on how many of a step's experts are cold. It was 225 µs per block before, and is 98 now.

## 2026-12-19: merged with the RTX 3090's changes

On 2026-12-19, before the merge, with the whole default, the VL servers running and idle, `bench_http.py --tests chat depth edit
--depth 6400 32000 --repeat 2 --long-requests 1 --chat-n-predict 256`, and `--tests depth --depth 1040000 --repeat 1
--long-requests 1 --timeout 3600` (one round; the speed depends on which part of the RAM a start gets,
[below](#one-cpu-pool-the-fast-part-of-the-ram-and-work-during-the-wait-2026-12-19)); images: 16 of 16 numbers in 16
images of one request read in order (26352 tokens in 33 s).

With the VL servers idle: chat 107-111 t/s and edits 122 t/s (81.4 and 97-100 before). Details below: "The cold experts before
the mixer".

- The shared code of `../vllm-rtx3090-mistral5` (changelog.md there): the cold experts start before the block's mixer,
  the kernels of part 3, and prompts whose copies overlap with the mixer. This replaces the shared expert during the wait
  (below) and needs ~225 MiB more VRAM per GPU when idle.
- `NEMOCHONK_DIRECT` is 0 by default again: 3 direct experts per block are now slower (chat 98-101 t/s, edits 115 t/s).
- Fixed by the merge: the garbage without drafts (the recurrence in steps of one token): 44/44 in the retrieval test.
- Not turned on: `NEMOCHONK_ADAPT` and `NEMOCHONK_KV_VRAM` (TODO.md).

### The cold experts before the mixer (2026-12-19)

The changes above were developed at the same time as those for the RTX 3090
([`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md), "Kernels, part 3"), and then merged. There, the cold
experts start before the block's mixer, as they read the block's input; the CPU computes them during the mixer, the shared
and the hot experts. With TP, the servers still share their jobs: a GPU's next request comes only after the all-reduce
that has got every server's answer. vLLM's threads stay off the expert threads' cores of both GPUs. With the VL servers
idle, `bench_http.py --tests chat depth edit --depth 6400 32000 --repeat 2 --long-requests 1 --chat-n-predict 256`, each
row a new start, in this order:

| Variant | Chat | Prompt 6.4k / 32k | Generation 6.4k / 32k | Edit |
|---|---|---|---|---|
| before the merge (the day's earlier default) | 81.4 t/s | 1735 / 2141 t/s | 80.9 / 79.4 t/s | 97.4 t/s |
| merged, `NEMOCHONK_DIRECT=3` | 97.8 t/s | 1640 / 2693 t/s | 91.5 / 93.2 t/s | 114.8 t/s |
| merged, `NEMOCHONK_DIRECT=0` | 111.1 t/s | 2044 / 2752 t/s | 107.2 / 101.8 t/s | 122.1 t/s |
| merged, `NEMOCHONK_DIRECT=3` | 100.5 t/s | 2168 / 2828 t/s | 97.1 / 90.4 t/s | 115.1 t/s |
| **merged, `NEMOCHONK_DIRECT=0`** (default) | **107.3 t/s** | 2006 / 2550 t/s | 97.1 / 105.4 t/s | **121.6 t/s** |

The direct experts filled a wait that is now mostly gone, and they take RAM bandwidth from the CPU and compute from the
mixer. Quality: retrieval 88/88 with the same answers as the image before that day, mean KLD 0.0010 (3892 positions, with
drafts) at the noise floor of 0.0010. Without drafts, which gave garbage before the merge (the recurrence in steps of one
token), 44/44 at 9k tokens.

## 2026-12-19: the wait for the CPU's experts

With the VL servers idle: chat 81.4 t/s and edits 97.4 t/s (68.5 and 82.8 the day before). Details below: "One CPU pool, the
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

### One CPU pool, the fast part of the RAM, and work during the wait (2026-12-19)

The decode step waits for the CPU's experts in every MoE block. What made that shorter, each behind its own switch:

1. **The CPU servers take work from each other** (`NEMOCHONK_STEAL`, on by default with TP). Each server computed only
   its own GPU's cold experts, and the all-reduce after the block waited for the slower one. Now the arenas of both
   GPUs' processes are in shared memory (`memfd`, nothing in `/dev/shm`), each server publishes its jobs on a board
   there, and a thread without work claims jobs of the other server by a compare-and-swap. As the all-reduce adds both
   answers, it does not matter in whose answer a job ends up; each job is claimed exactly once, and nothing has to be
   decided identically on both GPUs. `bench_server.cpp` with the experts drawn at random for each server (6 on average):
   the slower server 537 -> 452 µs (the slowest tenth 715 -> 461 µs).
2. **The CPU kernel's w2** sums 4 pairs of neurons in int16 before widening and loads 64 outputs at a time: bit-identical,
   1.30 / 1.64 / 1.72 times as fast for experts of 1 / 2 / 3 tokens from the L3 cache; both servers with 2 tokens per
   expert 619 -> 507 µs.
3. **The shared expert during the wait** (replaced by the [cold experts before the mixer](#the-cold-experts-before-the-mixer-2026-12-19),
   which includes it): it ran after the routed experts had come
   back, though it does not need them. Now it runs while the GPU would wait (and during the copies in prompts). The same
   operations, ~5 % less time per block.
4. **The places of the experts in RAM** (`NEMOCHONK_PLACE=1`). The RAM of this machine is not equally fast everywhere:
   with 16 cores reading, about half of the 2 MiB pieces of a 48 GB allocation gave a constant 45-50 GB/s, the others up
   to 110-140 GB/s. The likely reason is the two sizes of DIMMs (4 x 32 GB and 4 x 16 GB), as the memory beyond the size
   that all channels have can only be interleaved over some of them; the physical addresses were not checked. Which
   part an allocation gets depends on what is free, which also explains why earlier measurements of the RAM's bandwidth
   and of the same configuration differed between starts. The loader now measures each expert's place (~6 s) and gives
   the fastest ones to the most used cold experts; with `NEMOCHONK_PLACE_EXTRA=8`, each process allocates 8 GiB more for
   this and gives the slowest places back. `bench_server.cpp`, 6 experts per server: 392 µs in the fastest places, 476-491
   in the first ones, 640-671 in the slowest.
5. **The GPUs compute some cold experts too** (`NEMOCHONK_DIRECT=3`; off by default since the
   [cold experts start before the mixer](#the-cold-experts-before-the-mixer-2026-12-19)): a CUDA kernel (`direct_kernel` in `bridge.cu`) reads
   an expert straight from the pinned RAM over PCIe (~100 µs + ~105 µs per expert of 3 tokens; at most 2e-4 from an FP32
   reference), on a second stream next to the hot and the shared experts. The submit kernel keeps
   round(0.35 x cold experts - 0.5), up to 3, for the GPU, those with the most tokens first, as each more token costs
   the CPU ~40 % of an expert. The limit is the RAM: while both GPUs read, the CPU's experts take ~1.5 times as long, so
   that 4 of them (a share of 0.45) were slower than none.

Served (`bench_http.py` as above, without the VL servers, each group alternating in two rounds):

| Group | Variant | Chat | Prompt 6.4k / 32k | Edit | CPU + GPU per block |
|---|---|---|---|---|---|
| 1 | before | 68.3 / 68.1 t/s | 1674 / 2068, 1730 / 2080 t/s | 82.1 / 82.7 t/s | ~1150 µs |
| 1 | 1 + 2 | 69.2 / 72.0 t/s | 1761 / 2202, 1722 / 2059 t/s | 83.1 / 84.6 t/s | |
| 1 | 1 + 2 + 4 (no extra places) | 70.1 / 71.7 t/s | 1773 / 2148, 1819 / 2235 t/s | 84.4 / 85.6 t/s | |
| 2 | 1 + 2 + 4 (no extra places) | 72.1 / 72.9 t/s | 1811 / 2250, 1815 / 2248 t/s | 86.9 / 88.2 t/s | 1059 µs |
| 2 | 1-4 (no extra places) | 77.6 / 77.0 t/s | 1875 / 2385, 1921 / 2373 t/s | 91.8 / 88.6 t/s | 992-1028 µs |
| 2 | 1-4 | 74.4 / 77.1 t/s | 1893 / 2342, 1866 / 2331 t/s | 91.8 / 91.8 t/s | 988-996 µs |
| 3 | 1-4 | 75.0 / 74.2 t/s | 1865 / 2330, 1877 / 2297 t/s | 89.3 / 88.3 t/s | 1003-1009 µs |
| 3 | 1-5, up to 4 experts, share 0.45 | 71.7 / 73.6 t/s | 1783 / 2248, 1836 / 2273 t/s | 87.3 / 88.2 t/s | 1028-1033 µs |
| 3 | **1-5, up to 3, share 0.35** (the default then) | **76.3 / 77.5 t/s** | 1890 / 2366, 1809 / 2235 t/s | **92.0 / 92.9 t/s** | **967-972 µs** |

The same variant differs by 2-4 % between the groups (the free memory was faster in group 2), so compare within a group.
The extra places made no difference while the free memory was fast (median of the places 72-78 GB/s without them); in
an earlier start with slower memory they raised the medians from 55 / 64 to 66 / 79 GB/s. They are kept for such starts.

**Not adopted:**

- **Other tiles for the int8 dense layers.** The guess that the layers with few programs run below the bandwidth was
  wrong: with their shapes known (logged by `linear`), the kernel reads 335-385 GB/s of the GPU's 448 for all of them
  (19 µs for 2048 x 3072 to 77 µs for 9216 x 3072). 3 pipeline stages instead of 5 were 1-2 % faster, 16-output tiles and
  split-K not faster (40 variants per shape, 1 and 3 tokens, in CUDA graphs over distinct weights).
- **A ranking of the experts from more usage.** 96 more conversations, recorded one by one
  (`agx_ai.benchmark.vllm.expert_usage`, counts in `../vllm-mistral5/usage`). On conversations that a ranking was
  not made from, 49.9 % of the uses are cold with the image's ranking, 53.3 % with one from the new conversations only,
  and 48.0-48.3 % with both, the old counts weighted 3-5 times (in-sample 42.3 %). Served, with a weight of 4: chat 75.3 /
  76.7 against 76.3 / 76.3 t/s, edits 89.6 / 90.3 against 89.7 / 91.2 t/s: no gain.
- **Huge pages for the experts**: one thread was 3 % faster, but all 16 together 18 % slower in one comparison, probably
  because of the places that the huge pages got.
- **More CPU threads** (after 1 and 2): 10 per GPU 408 / 467 µs (1 / 2 tokens per expert) against 426 / 507 with 8, both
  hardware threads of the 8 cores 406 / 476 µs. Left to other users of the server.

### Memory of the containers (2026-12-18 and 2026-12-19)

(cgroup) at rest after a start, the default (1M tokens, 52 per block per GPU):

| | anon | shmem | Notes |
|---|---|---|---|
| Mistral 5 Nano (2026-12-19, after images) | 23.6 GiB | 40.9 GiB | the cold experts in shared memory now (`memfd`, 2 x 18.4 GiB), the vision tower in pinned RAM; the rest as below |
| Mistral 5 Nano (2026-12-18) | 55.5 GiB | 0.05 GiB | the cold experts 2 x 18.4 GiB pinned, the K/V of each GPU's process (~5 GB each for the 1105606 tokens of KV cache), the token embedding (2 x 0.75 GiB, pinned in exactly its size since the images' merge), four serving processes; the checkpoint's shards are memory-mapped only while loading (page cache); with 327680 tokens and 80 per block it was 42.9 GiB of anon and 2.0 GiB of shmem |
| Qwen3-VL-Embedding-2B | 8.0 GiB (anon + shmem; 11.3 GiB with the page cache) | | as in `../vllm-rtx-a4000-hyperqwen-qwen4` |
| Qwen3-VL-Reranker-2B | 8.0 GiB (anon + shmem) | | |

~72 GiB in all on 2026-12-18, ~81 GiB on 2026-12-19 (~61 GiB with 327680 tokens), against ~34 GiB of the default Qwen4 configuration with its n-gram table
on the SSD. Each expert per block more on each GPU would save 2 x 89 MiB of RAM; the VRAM limits that. The
limit of the container is 80 GB (`mem_limit`; the page cache of the checkpoint while loading counts in it too, and is
reclaimed).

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
- A profile of a decode step with TP 2 (below): 25 % waiting for the CPU's experts, 21 % int8 GEMVs at the
  bandwidth, the all-reduce after each MoE block waiting ~41 µs for the slower CPU server.
- `../vllm-mistral5/experts/bench_server.cpp` (the CPU server through the doorbell, both GPUs' servers together) and
  `agx_ai.benchmark.vllm.capture_profile`.

### The indexer

The sparse attention's indexer scores every earlier position for each token and selects the top 2048 (`agx_indexer.py`,
`experts/indexer.cu` of `../vllm-mistral5`). Its share grows with the depth:

- **Prompt chunks: a fused Triton kernel** (`NEMOCHONK_FUSED_INDEXER=1`, the default). Before, each chunk and layer
  copied all of the request's keys into BF16 (0.5 GiB at 1M tokens) and computed each head's scores with a matrix
  product and FP32 temporaries. The kernel reads the paged int8 keys in place and sums the 4 heads in registers, with the
  same rounding (keys and dot products rounded to BF16): 64 tokens x 1M positions in 3.6 instead of 11.7 ms (plus the
  key copy), 512 tokens 0.044 instead of 0.201 s. The selections were the same up to 300k positions; at 1M, 1 of 512 rows had
  one position at the threshold swapped (14.64 vs 14.61 against a threshold of 14.63: both round each dot product to
  BF16, summed in another order). The 300k-token retrieval test gave the same 20 answers word for word with both
  paths ([below](#deep-retrieval)). Each GPU
  scores every second token of a chunk (q and the keys are the same on both: the indexer is not split by TP), and an
  all-gather joins the selections.
- **Decode steps: the same kernel in an exact mode** (int8 values times q in FP32, the scale after, as in the CUDA
  kernel): the tensor cores instead of scalar FP32. The CUDA kernel itself had a 32-way bank conflict (each thread
  reads its own row of 32 ints in shared memory; padded to 33 now, for the cases that still use it).
- **The top-k's bin search** (three passes of a radix selection) walked 2048 bins on one thread: now 256 partial sums
  first, then the bins of one part. The same result (checked against `torch.topk` with ties).

The decode step's indexer of 9 layers (3 tokens, in a CUDA graph, RTX A4000), with identical selections:

| Positions | Before | Padded CUDA kernel | Tensor cores, the old top-k | **Tensor cores and the new top-k** |
|---|---|---|---|---|
| 5000 | | | 2.21 ms | **0.84 ms** |
| 32768 | 2.74 ms | 2.55 ms | 2.19 ms | **1.02 ms** |
| 262144 | 6.0 ms | | 3.1 ms | **2.06 ms** |
| 1048576 | 18.8 ms | 13.6 ms | 7.39 ms | **6.65 ms** |

Later the same day, **the top-k with fewer reads**: the radix selection read the FP32 scores five times (three
histogram passes of 11, 11 and 10 bits, a count and the output). Now, in rows of at least 131072 positions, the second
read keeps the positions in the first pass's threshold bin (up to 32768 per row; usually a small fraction), so that the
second and third histograms and the counts read only those: three reads of all scores. A row with more candidates
reads all scores in those passes, as before. The output is the same position for position (36 cases against the old
kernel: normal, ReLU-like with many zeros, fewer than 2048 positive scores, integers with many ties, all in one bin,
heavy tails; 131072 to 1105664 positions, 3 to 64 rows), in a CUDA graph on an RTX A4000:

| Scores | Old | New |
|---|---|---|
| 1048576 x 64 rows (a prompt chunk's tile), normal / ReLU-like | 3.54 / 3.46 ms | 2.32 / 2.16 ms (1.52 / 1.60x) |
| 1048576 x 64, all in one quarter-octave (falls back) | 3.46 ms | 4.95 ms (0.70x) |
| 262144 x 256 / 131072 x 512 | 3.47 / 3.54 ms | 2.76 / 2.83 ms (1.26 / 1.25x) |
| 1105664 x 3 (a decode step, per layer) | 0.246 ms | 0.182 ms (1.35x) |
| 32768 x 3 (below 131072: unchanged) | 0.047 ms | 0.046 ms |

Served (all else the same): a 300032-token prompt at 1989 instead of 1957 t/s (+1.6 %; the top-k is a small part of a
chunk at that depth), the 300k retrieval test in 223 instead of 235 s with 38/44 and 34/44 right (5 answers differed
between the two runs, in both directions, although the test decodes greedily and the selections are identical:
a repeat with the new kernel differed from its first run in 3 answers, 37/44; the runs are not bit-for-bit repeatable).
A 1040032-token prompt: 1146.5 instead of 1081 t/s (15.1 instead of 16 min), generation there 43.2 instead of 35.1
t/s, with the other changes of the day (the CPU threads, the drafter's head below).

### The CPU threads and the RAM's bandwidth

A decode step sends each GPU's cold experts of each MoE block to its CPU server: ~7-8 experts and ~9-11 (token,
expert) pairs per block and GPU in these tests, ~500-630 µs, against ~600 µs of the GPU's own work between two blocks.
First tests, `bench_http.py` as above, `NEMOCHONK_STATS=500`, 52 per block per GPU, 1M tokens:

| `NEMOCHONK_CPUS` | CPU kernel | Chat | Prompt 6.4k / 32k | Generation 6.4k / 32k | CPU per block (µs per expert) |
|---|---|---|---|---|---|
| `1-8;9-16` (8 per GPU, mostly one CCD each; the default then) | before | 63.4 t/s | 1681 / 2093 t/s | 62.4 / 63.5 t/s | 409-434 µs (75) |
| `4-7,16-19;8-11,24-27` (8 per GPU over two CCDs) | before | 60.8 t/s | 1681 / 2084 t/s | 58.2 / 59.4 t/s | 391-530 µs (80) |
| `2-7,16-21;10-15,24-29` (12 per GPU over two CCDs) | before | 63.3 t/s | 1692 / 2064 t/s | 59.5 / 63.5 t/s | 446-544 µs (83) |
| `1-8;9-16` (the default then) | new w1 | 62.6 t/s | 1746 / 2114 t/s | 60.8 / 66.2 t/s | 473-512 µs (79) |
| `1-6;9-14` (6 per GPU) | new w1 | 61.0 t/s | 1643 / 2041 t/s | 58.3 / 57.0 t/s | 459-521 µs (82) |
| `1-4;9-12` (4 per GPU) | new w1 | 56.4 t/s | 1565 / 1851 t/s | 55.0 / 56.2 t/s | 531-675 µs (92) |

One run each (chat and generation vary by ±5-10 % with the draft acceptance); the rows with the same kernel ran back
to back.

That first conclusion ("neither more threads nor other CCDs help: the socket's bandwidth is ~55-62 GB/s") was
wrong. Its read tests were single samples on the loaded machine, the CPU timings went through the prompt path's
sleeping wait, and the 4-CCD row above (`4-7,16-19;...`) included cores 16-19, where another user's single-threaded
job was seen (on cores 16, 17 and 49 at different times; possibly the reason, not verified). Measured again on the idle machine (98 % idle) with the read test of
[`bench_server.cpp`](../vllm-mistral5/experts/bench_server.cpp) (64 MiB per thread, best of three):

| Cores | 0 | 0-3 (one CCX) | 0-7 (one CCD) | 0-15 (two CCDs) | 0-1,8-9,16-17,24-25 | 0-3,8-11,16-19,24-27 | 0-31 |
|---|---|---|---|---|---|---|---|
| Read bandwidth | 22.5 GB/s | 41.8 GB/s | 42.3 GB/s | 76.1 GB/s | 84.3 GB/s | 90.6 GB/s | 89.3 GB/s |

The limit is each CCD's link to the I/O die (~42 GB/s, reached by the 4 cores of one CCX already), and ~90 GB/s for
the socket. The DIMMs (`dmidecode`: 4 x 32 GB and 4 x 16 GB dual-rank RDIMMs at 3200 MT/s) are not what limits a
CCD; whether the mixed sizes cap the socket's ~90 GB/s (8 channels of DDR4-3200 would give ~205 GB/s in theory) is
not known, and it does not matter here: the two servers together reach ~83 GB/s. The old default `1-8;9-16` puts both
servers mostly on CCDs 0 and 1, i.e. on two links.

`bench_server.cpp` with both servers in one process, rung together as the GPUs reach a block together and timed by the
slower one (6 experts of 3 tokens per server and request, 600 µs of GPU work between requests, two rounds):

| `NEMOCHONK_CPUS` | 1 token per expert | 2 tokens per expert |
|---|---|---|
| `1-8;9-16` (old default: CCDs 0-1, 0-2) | 550-562 µs (73 GB/s of weights) | 698-702 µs |
| `0-7;8-15` (one CCD each) | 552-554 µs | |
| `4-7,16-19;8-11,24-27` | 530-532 µs | |
| `0-3,20-23;8-11,24-27`, `0-3,8-11;20-23,24-27` | 483 µs | |
| **`4-7,12-15;20-23,28-31`** (one CCX of two CCDs per GPU, all four CCDs) | **482 µs (83 GB/s)** | **639 µs** |

Experts shared by tokens are slower (the kernel's compute grows with the tokens): the CPU's share is not only
bandwidth. The served model, `bench_http.py --tests chat depth edit --depth 6400 32000 --repeat 2 --long-requests 1
--chat-n-predict 256`, alternating (A1, P1, A2, P2):

| `NEMOCHONK_CPUS` | Chat | Prompt 6.4k / 32k | Generation 6.4k / 32k | Edit | CPU per request (µs per expert) |
|---|---|---|---|---|---|
| `1-8;9-16` | 63.6 / 64.4 t/s | 1774 / 2132, 1685 / 2087 t/s | 62.0 / 66.7, 61.0 / 65.5 t/s | 76.7 / 76.3 t/s | 523-631 µs (~77) |
| **`4-7,12-15;20-23,28-31`** (default) | **64.1 / 65.7 t/s** | 1750 / 2141, 1725 / 2130 t/s | 65.2 / 73.1, 65.3 / 67.5 t/s | **78.1 / 80.2 t/s** | 501-635 µs (~74.5) |

The edit test repeats within ±0.5 %: +3.6 %. The served gain is smaller than in the benchmark, as the step also waits
for the slower GPU's server (below). The first CCX of each CCD (cores 0, 8, 16, 24 and their neighbours) stays free
for the serving processes, the VL servers and other users.

### A decode step's profile

The torch profiler on both GPUs (`agx_ai.benchmark.vllm.capture_profile`, 80 steps of a 200-token answer, the CPU
threads `4-7,12-15;20-23,28-31`), summed by `profile_kernels.py` per MoE block (29 per step: 28 and the drafter's),
GPU 0 (GPU 1 alike):

| Kernel | µs per block | Share | What |
|---|---|---|---|
| `wait_add_kernel` | 225 | 25 % | waiting for the CPU's experts (beyond the hot experts' GPU time) |
| `_w8_kernel` | 187 | 21 % | the int8 dense layers (TP-halved; the largest call, 288 programs, 83 µs) |
| `cross_device_reduce_1stage` | 83 | 9 % | the all-reduces: ~5 µs each, but ~41 µs for the one after the MoE, which waits for the other GPU's slower CPU server |
| `humming` | 78 | 9 % | the hot experts (MXFP4) |
| `cutlass`, BF16 and FP32 GEMMs | 103 | 11 % | the small BF16 layers, the FP32 router |
| `gemv2T_kernel_val` | 27 (395 per call) | 3 % | the drafter's head (below) |
| `score_kernel` and the top-k | 30 | 3 % | the indexer (at ~37 tokens of context) |
| Memcpy HtoD | 36 | 4 % | the K/V rows from RAM |

Under the profiler kernels run a bit slower. What is left: the CPU (its wait, and the imbalance between the two servers
that the all-reduce after each MoE block absorbs, ~1.2 ms per step), and the int8 GEMVs (they are
at 335-385 of 448 GB/s). Both are the subject of the next section.

### The drafter's head

The MTP drafter computes the logits of the 32768 most frequent tokens (`agx_draft.py`). With TP 2 each GPU computed
those in its half of the lm_head, padded to the larger count: the frequent tokens have low ids, so both GPUs computed
~30000 rows of 3072 in BF16 (~184 MB) in a cuBLAS GEMV: 395 µs per draft, ~0.8 ms per step. Now the GPUs exchange
their drafted rows once (from the int8 lm_head, `agx_int8.py`) and each keeps every second one in int8: 16384 x 3072
int8 per GPU through the int8 kernel (~50 MB instead of ~184 MB per draft; its time was not profiled), and the
all-gather as before. The same served A/B (N1, N2 against P1, P2 above,
all with `4-7,12-15;20-23,28-31`):

| Drafter's head | Chat | Prompt 6.4k / 32k | Generation 6.4k / 32k | Edit (draft acceptance) | Peak VRAM |
|---|---|---|---|---|---|
| BF16, split by the lm_head's halves | 64.1 / 65.7 t/s | 1750 / 2141, 1725 / 2130 t/s | 65.2 / 73.1, 65.3 / 67.5 t/s | 78.1 / 80.2 t/s (85-88 %) | 13204 / 13359 MiB |
| **int8, balanced** (default) | **67.6 / 67.9 t/s** | 1742 / 2146, 1780 / 2148 t/s | 71.1 / 72.2, 66.0 / 70.7 t/s | **83.1 / 82.6 t/s** (87-88 %) | 13106 / 13261 MiB |

The same draft acceptance (the drafted logits differ only in the rounding of the BF16 rows' products), +4.5 % in the
edit test, 98 MiB less VRAM per GPU. With one GPU (`../vllm-rtx3090-mistral5`) the head is unchanged.

## 2026-12-18 (2)

The README's notes of 2026-12-19 and 2026-12-18. The day before (2026-12-18, late), with `bench_http.py --tests chat depth edit --depth 6400 32000 --repeat 2 --long-requests
1 --chat-n-predict 256` (two runs: the ranges), `--tests depth --depth 300000` and `--tests depth --depth 1040000
--repeat 1 --long-requests 1 --timeout 3600`, without the VL servers (the earlier VRAM numbers are with them). The
whole default with the VL servers running and idle, after the build: chat 68.5 t/s and edits 82.8 t/s (one round),
peak 14161 / 14160 MiB in that test, retrieval 88/88 at 9k and 33k tokens. The configuration before 1M tokens (327680 tokens, 80 experts per block per GPU) had chat 70.2 t/s and prompts of
1766 / 2007 t/s at 6.4k / 32k ([below](#experts-per-block-in-the-vram)).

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

### 1M tokens of context (2026-12-18)

The model's whole context: `max-model-len: 1048576` with a KV cache of 1105606 tokens (`kv-cache-memory-bytes:
1600000000`; ~1.45 KB per token on each GPU for the indexer's keys and the Gated DeltaProduct states). The sparse
attention's K/V rows stay in pinned RAM (each GPU's process has all of them, ~5 GB each), and the prefill workspace grows
to one request's context. Against 327680 tokens, a GPU needs ~1 GiB more, i.e. ~28 fewer experts per block per GPU:

| Experts per block per GPU | KV cache | Idle (incl. the VL servers) | Peak | Result |
|---|---|---|---|---|
| 56 | 1.9 GB (1312988 tokens) | 13117 / 13056 MiB | 15255 / 15366 MiB (the first request's working set; the 1M prompt stayed below) | 1040032 tokens: 1069.8 t/s, generation 34.2 t/s (before the decode kernels below) |
| **52** (default) | 1.6 GB (1105606 tokens) | 12461 / 12394 MiB | 14683 / 14868 MiB during the 1040032-token prompt | 1080.7 t/s (16 min), generation 35.1 t/s; chat 63.0 t/s, 6.4k / 32k 1730 / 2102 t/s |

52 keep the peak below that of the 327680-token configuration with the VL servers busy (14897 MiB), which leaves
~1.5 GiB for the VL servers' images. The RTX 3090 needed 31 min for the same prompt (563 t/s). The draft acceptance
deep in the context varies (45 % and 35 % in the two runs), so the decode step is the better comparison there:
derived from the speed and the acceptance (1 + 2 x acceptance tokens per step), ~55.6 ms before and ~48.5 ms after the
indexer's decode kernels below.

#### Deep retrieval

`quality_http.py --tests retrieval --depth 300000 1030000 --lookups 8 --answer-tokens 400` (the default of 1M tokens):

| Context | Single lookup | Two-step lookup | Time |
|---|---|---|---|
| 300686 tokens | 7/8 | 7/12 | 178 s |
| 1030692 tokens | 7/8 | 7/12 | 992 s |

The same test at 300k with the indexer's unfused path (`NEMOCHONK_FUSED_INDEXER=0`) gave the same 20 answers word for
word in 298 s: the misses (a region of another service in the two-step questions, a lookup answered with the question's
last sentence or a continuation of the code) are the model's at that depth, not the kernels'. At 9k and 33k tokens
retrieval is 88/88.

### The CPU kernel

(Both matrices have newer versions: [part 2](#the-cpu-kernel-part-2-2026-12-20).)

In isolation (one thread, random weights with 46 % of the neurons active), an expert for one token took 476 µs: w1
193 µs, w2 278 µs, i.e. ~5 GB/s, compute-bound. Two changes, in `experts/expert_kernel.h` of `../vllm-mistral5`:

- **w1: two blocks of 32 inputs per 32-byte load** (the low nibbles are their even inputs, the high ones the odd), with
  x reordered once per token to match, and both blocks' scales in one vector: 193 -> 130 µs per expert and token. The
  integer sums are the same; the float sums of the blocks are in another order, so a few 8-bit activations round
  differently (3e-4 of the largest output; the kernel's own error against exact arithmetic is ~6e-3).
- **w2 in pairs of neurons** (one byte: output j of neurons 2m and 2m + 1, as in the checkpoint; a 32-byte load feeds
  `maddubs` for 32 outputs of both, the sums in int16 for 4 pairs): 278 -> 209 µs, bit-exact, but it reads the row of a
  pair if either neuron is active (71 % of the rows against 46 %), 16 % more bytes per expert. **Not adopted.**

Through the doorbell, as the GPU sends them (8 threads, 6 experts of 3 tokens): 451 µs before, 433 µs with the new w1,
403 µs with both. On the served model, with both GPUs' servers reading at the same time (two runs each, alternating):

| Kernel | Chat | Prompt 6.4k / 32k | Generation 6.4k / 32k | µs per expert |
|---|---|---|---|---|
| Before | 60.5 / 60.4 t/s | 1612 / 1668, 1950 / 2053 t/s | 66.5 / 57.4, 60.0 / 59.6 t/s | ~82 |
| **New w1** (adopted) | 61.8 / 60.1 t/s | 1629 / 1696, 1981 / 2075 t/s | 58.1 / 59.1, 58.9 / 64.2 t/s | ~85 |
| New w1, w2 in pairs | 54.6 / 60.6 t/s | 1699 / 1642, 2123 / 2020 t/s | 52.9 / 56.4, 57.8 / 56.3 t/s | ~94 |

The new w1 is as fast here (bandwidth-bound) and faster where the CPU computes (the RTX 3090's machine, fewer threads);
w2 in pairs is slower here, as it reads more.

## 2026-12-18

- The configuration: Mistral 5 Nano on both RTX A4000 with tensor parallelism and the image of
  `../vllm-rtx3090-mistral5`, next to Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B of `../vllm-rtx-a4000-hyperqwen-qwen4`.
- Tensor parallelism in the shared code: each GPU owns every second expert of each block's ranking (its hot ones in its
  VRAM, its cold ones in its pinned RAM with its own CPU server; slot -2 in `bridge.cu` for the other GPU's experts),
  the routed outputs summed with an all-reduce; the token embedding in RAM and the drafts from the frequent tokens
  split by vocabulary. No `expandable_segments` (custom all-reduce).
- Experts per block per GPU: 48 (peak 11259 MiB with a 300k-token prompt), 88 (15841 MiB with the VL servers busy),
  80 the default (peak 14897 MiB with the VL servers busy). Chat 70.2 t/s, prompts at 6.4k / 32k 1766 / 2007 t/s,
  retrieval 88/88 at 10k and 34k tokens, KLD against the exact reference at the noise floor.

### Experts per block in the VRAM

With 327680 tokens of context (before 1M tokens).

Each extra expert per block takes 89 MiB of a GPU's VRAM (28 blocks of 3.19 MiB) and frees as much RAM. A 300032-token
code prompt (`bench_http.py --tests depth --depth 300000`):

| Experts per block per GPU (in all) | Idle VRAM (incl. the VL servers) | Peak VRAM | Experts in RAM | Prompt / generation at 300k |
|---|---|---|---|---|
| 48 (96) | 10675 / 10612 MiB | 11259 / 11102 MiB, the VL servers idle | 2 x 18.8 GiB | 1040 / 45.0 t/s |
| 88 (176) | | 15841 / 15586 MiB, while both VL servers were busy with texts (the peak at the first request's kernel compilation) | 2 x 15.2 GiB | (disturbed: 499 / 16.3 t/s, the VL servers' streamed layers share the PCIe links) |
| **80 (160)** (default) | 13669 / 13564 MiB | 14873 / 14500 MiB in the benchmark (6.4k and 32k tokens); 14897 / 14632 MiB with a 300k-token prompt while both VL servers were busy with texts | 2 x 15.9 GiB | |

88 left ~0.5 GiB for the images of the VL servers, so the default was 80 with 327680 tokens of context (52 with 1M
tokens now, [above](#1m-tokens-of-context-2026-12-18)).
