# Mistral 5 Nano (NemoChonk 95B-A7B) on the RTX 3090 and the Radeon VII of agx-z2e

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B parameters, 6.7B
active, MXFP4 routed experts, 1M tokens of context) with [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview),
which supports only Hopper and Blackwell GPUs and keeps all routed experts (44.6 GiB) in the GPU's memory. This
configuration ports it to the RTX 3090 (Ampere) and splits the experts between the RTX 3090, the Radeon VII, the CPU and
the RAM. The same port (9931) and API key as the other configurations of the RTX 3090; the model name is
`mistralai/NemoChonk-Nano-95B-A7B-Preview`.

| Configuration | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| **Default** ([`docker-compose.yml`](docker-compose.yml)): the checkpoint's MXFP4 routed experts, 92 per block on the RTX 3090 and 132 on the Radeon VII, which [follow the conversation](#experts-that-follow-the-conversation-2026-12-19), next to the embedding model and the reranker of [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md#weights-in-ram-next-to-mistral-5-nano-2026-12-18) (their weights in RAM), all of them in pinned RAM (the rest: CPU in decode; CPU and streamed to the RTX 3090 in prompts); the dense layers in int8, the small ones in BF16; int8 KV cache with the sparse attention's K/V in RAM and the latest 64k tokens of them in VRAM too; MTP with 2 drafted tokens (3 while nearly all are accepted) from the 32768 most frequent tokens; text and images (the vision tower streamed from RAM) | 1048576 per request, 1420501 for all together | RTX 3090: 23461 MiB in the benchmark and 23462 MiB during a 1.04M-token prompt, with a desktop of ~2.5 GiB; the server's processes 20946 MiB at most; Radeon VII: 11.9 GiB (15.3 GiB with the embedding pair) | ~68 GiB (46.2 GiB of pinned experts, 4.75 GiB of K/V at 1M tokens, 3.3 GiB of the vision tower, 1.5 GiB of token embedding) | chat 136-141 t/s (13.5 ms per step); 140-156 / 173-184 / 151-162 t/s at 6.4k / 32k / 100k; edits 232-249 t/s (13.6 ms per step); [2 and 4 requests at once](#parallel-requests-2026-12-20): 2 x 106 and 4 x 71 t/s | 3369-3464 / 4645-4759 / 4582-4601 t/s at 6.4k / 32k / 100k; an image of 1280 x 960 pixels (1667 tokens) 1.4 s (the first one after a start 5-10 s); 1.03M tokens in 450 s (~2280 t/s on average) | up to 4 requests at once; retrieval 88/88 at 9k and 33k tokens, three facts in 1.03M tokens right; the first request after a start compiles kernels for ~1 min; no llama.cpp support for the model |

`bench_http.py --tests chat depth edit image --depth 6400 32000 100000 --long-requests 1 --chat-n-predict 256`, two runs
on 2026-12-21 (the first after a start, and a warm one) with `NEMOCHONK_PREDICT=1`, the chat and edits also from 3 starts
without it ([across starts](#across-starts)), with the embedding pair idle (the generation at depth is one answer per run and varies
with its draft acceptance; the RAM as before, 68 GB/s for the CPU's 16 threads); the prompts of 6.4k and 32k tokens warm, from
4 starts ([across starts](#across-starts); the first prompt of 6.4k tokens after a start took 2761 t/s); the 1.03M-token prompt and the VRAM's peak from 2026-12-20, with the Radeon VII computing in prompts
too ([below](#prompts-on-the-radeon-vii-2026-12-20)), which took 22 MiB more of the RTX 3090's VRAM in the benchmark (21921 MiB
on 2026-12-21 with a smaller desktop). The whole Radeon VII
(`NEMOCHONK_RVII_PER_BLOCK=`, the embedding pair stopped) was 6-8 % faster on 2026-12-18; not measured since.

The same image and code run Mistral 5 Nano with tensor parallelism on the two RTX A4000 of the big machine
([`../vllm-rtx-a4000-nemochonk`](../vllm-rtx-a4000-nemochonk/README.md)): with one GPU, as here, they behave as before.

## Hardware

| | |
|---|---|
| Computer | agx-z2e |
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-48-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-3466 in 4 channels (8 x 16 GB unbuffered ECC DIMMs), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop; PCIe 4.0 x16, power limit 350 W |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |
| Second GPU | AMD Radeon VII (Vega 20, gfx906), 16 GB HBM2, for the experts' worker |

See [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware) for the details.

## The model

Hybrid: 32 Gated DeltaProduct layers (linear attention with 3 Householder products), 8 layers of sparse MQA (DSA: an
indexer selects 2048 earlier tokens per token, one KV head of 256), 28 latent MoE blocks (512 experts, 10 per token, a
shared expert; the experts work on a 768-dim latent, 4096 neurons, `relu(16 tanh(x / 16))^2`, not gated), 3 wide residual
streams, an MTP head with one MoE layer, a Pixtral vision tower. Routed experts in MXFP4 (E2M1 values with an E8M0 scale
per 32), 3.19 MiB each, 44.6 GiB for the 28 blocks and 1.6 GiB for the MTP head's.

The routed experts of a block read the block's *input* (a "shortcut"), not the output of its mixer (attention or
recurrence), so they can be computed at the same time as the mixer and the shared experts
([below](#kernels-part-3-2026-12-19), where the time goes per decode step now).

## Image

[`Dockerfile`](Dockerfile) (built by [`../.github/workflows/deploy-docker-vllm-rtx3090-nemochonk.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-nemochonk.yml)):

- Base: vLLM's nightly image of the commit that the fork is based on (`5443de9`, 2026-12-15, pinned by digest). The fork
  (pinned commit `16916ca`, by NickLucche of Mistral; the model card on Hugging Face links to the repository) differs
  from it only in Python, `mistral_common` (2.0.0rc1) and the FlashMLA version (new kernels for Blackwell only), so its
  Python package replaces the image's and the compiled extensions stay.
- [`nemochonk.patch`](nemochonk.patch) (the fork's files):
  - the MoE blocks' routed experts by `agx_experts.py` instead of vLLM's fused MoE (no expert weights are loaded to the
    GPU), no side stream for them;
  - Ampere: sparse MQA on capability 8 (the Triton kernels), the MXFP4 config's minimum capability 80, int8 instead of
    FP8 in the KV cache writer and reader and in the indexer's key cache (Triton has no E4M3 on Ampere), the indexer of
    `agx_indexer.py` instead of DeepGEMM's, no DeepGEMM schedule on Ampere;
  - the token embedding registered for `agx_ampere.py`, which moves it to pinned RAM (1.5 GiB less VRAM);
  - the vision tower registered for `agx_vision.py`, which keeps the weights of its layers in pinned RAM;
  - the models registered for `agx_int8.py` (`logits_processor.py`: the int8 lm_head's FP32 logits), the MTP head's
    logits through `agx_draft.py`, the decode steps' recurrence through `agx_gdp.py`.
- [`../agx_ai/vllm/nemochonk`](../agx_ai/vllm/nemochonk) (copied next to the fork's model):
  - `agx_experts.py`: the experts' module, the loading from the checkpoint's shards (memory-mapped), and a reference in
    PyTorch (`NEMOCHONK_REFERENCE=1`: slow, exact);
  - `agx_offload.py`: the fast path ([below](#the-experts));
  - `agx_indexer.py`, `agx_ampere.py`: the indexer and the int8 stand-in for FP8;
  - `agx_int8.py`, `agx_draft.py`, `agx_gdp.py`: the int8 dense layers, the draft vocabulary and the recurrence of
    decode steps ([below](#kernels-2026-12-18));
  - `agx_vision.py`: the vision tower streamed from RAM ([below](#images-2026-12-18)).
- [`experts/`](experts) (compiled into `/opt/nemochonk/libexperts.so` at the build): the CPU kernel
  ([`expert_kernel.h`](experts/expert_kernel.h)), the CPU server ([`server.cpp`](experts/server.cpp)), the CUDA bridge
  ([`bridge.cu`](experts/bridge.cu)), the indexer's kernels ([`indexer.cu`](experts/indexer.cu)), the expert ranking
  ([`rankings.json`](experts/rankings.json), from [`usage/`](usage)), and a benchmark of the CPU server through the
  decode steps' doorbell ([`bench_server.cpp`](experts/bench_server.cpp), copied into the image but not compiled: its header has the build
  command; one server per GPU with `;` as in `NEMOCHONK_CPUS`).

## The experts

- **RTX 3090**: `NEMOCHONK_HOT` (92) experts of each block, w1 in Humming's MXFP4 layout (its indexed MoE GEMMs, which
  run on Ampere), w2 with one row per neuron.
- **Radeon VII** ([`rvii_experts/`](rvii_experts/README.md)): the next 132 per block in its VRAM.
- **RAM**: all experts in pinned RAM in the CPU kernel's layout (w2 with one row per neuron, so that the rows of the
  neurons that the squared ReLU zeroes, 83 % of them, are not read).
- **Which ones**: those that the current conversation uses most, from the ranking below at the start
  ([Experts that follow the conversation](#experts-that-follow-the-conversation-2026-12-19)).
- **Decode steps** (up to 16 tokens): before the block's mixer, a CUDA kernel writes the cold experts' requests to pinned
  memory. The CPU server's 16 threads (AVX2, the MXFP4 values as integers and 8-bit activations per 32 values, ~6e-3
  relative error) and the Radeon VII compute them, split by their measured times, while the RTX 3090 computes the mixer,
  the shared experts and the hot experts. A CUDA kernel then waits for the result and adds it. All of it is GPU work for
  vLLM, so it is captured in the CUDA graphs.
- **Prompt chunks**: the cold experts that the chunk uses are copied to the RTX 3090 in groups of 48, also before and
  during the mixer, into two staging pools (one is filled while the other one is used; the conversions to Humming's
  layout run on a stream of their own), while the CPU computes the least used of them and the Radeon VII those that it has
  ([Prompts on the Radeon VII](#prompts-on-the-radeon-vii-2026-12-20)).
- **Quality**: against the exact PyTorch reference (BF16 activations), the log-probabilities of 7000 tokens of code, prose,
  Finnish and LaTeX: mean KLD 0.0004-0.001, top token changed for 0.7-2.5 % of the tokens.

### Expert ranking (2026-12-18)

The share of the experts' (token, expert) pairs of decode steps that the n most used experts of each block cover, over 40
conversations (code in six languages, mathematics, science, stories, Finnish, German, translation, summaries; the
counts in [`usage/corpus-2026-12-18.npz`](usage)):

| Experts per block | 32 | 64 | 96 | 128 | 160 | 200 | 256 |
|---|---|---|---|---|---|---|---|
| Ranked by these decode steps (in-sample) | 26 % | 40 % | 50 % | 59 % | 67 % | 74 % | 83 % |
| Ranked by the first 5 prompts (prefill) | 9 % | 17 % | 24 % | 31 % | 37 % | 45 % | 56 % |

Decode uses the experts much more evenly than prompt chunks do. With the first ranking the CPU computed 75 % of the
pairs (1.1 ms per block); with this one 57 % (0.73 ms): chat 27-38 -> 38-43 t/s (64 experts per block on the RTX 3090).

## The Radeon VII (2026-12-18)

The worker ([`rvii_experts/`](rvii_experts/README.md)) on the free part of the Radeon VII next to
[`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md) (4.6 GiB: 45 experts per block) and on the whole
card (172 per block), 64 experts per block on the RTX 3090, 32768 tokens of context, chat requests (300 tokens each):

| Radeon VII | Experts of a decode step on the Radeon VII | CPU per block | Chat (t/s) |
|---|---|---|---|
| none | 0 of 16-17 | 728-777 µs | 38.4 / 39.6 / 42.6 |
| shared with the embedding model and the reranker | 3.6-3.8 of 15-17 | 652-725 µs | 37.4 / 44.2 / 46.6 |
| **whole card** | 9.8-10.3 of 15-16 | 378-385 µs | **51.3 / 56.4 / 55.2** |

The whole card is 20-30 % faster than the shared part, so `uv run agx-ai start vllm-rtx3090-nemochonk` stopped the
embedding model and the reranker until they got their variant with the weights in RAM ([below](#next-to-the-embedding-pair-with-its-weights-in-ram-2026-12-18)).

### Next to the embedding pair with its weights in RAM (2026-12-18)

With Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B in their variant with the weights in pinned RAM
([`../vllm-radeon-vii-embedding/docker-compose.ram.yml`](../vllm-radeon-vii-embedding/README.md#weights-in-ram-next-to-mistral-5-nano-2026-12-18)),
the pair takes 2.8 GiB of the Radeon VII instead of ~11.5 GiB, and the worker 136 experts per block instead of 45. Same
session, alternating, 104 experts per block on the RTX 3090, MTP 2, the pair idle (`--long-requests 1`, so one request
per depth):

| Radeon VII | Chat | Generation 6.4k / 32k | Prompts 6.4k / 32k |
|---|---|---|---|
| whole card, 172 per block (the pair stopped) | 99.2 / 99.6 t/s | 89.8, 94.3 / 103.4, 105.2 t/s | 1587, 1653 / 2115, 2215 t/s |
| shared, 136 per block | 92.0 / 94.5 / 88.6 t/s | 84.7, 67.9, 85.3 / 100.2, 96.6, 93.1 t/s | 1559, 1348, 1478 / 2114, 2131, 2124 t/s |

The whole card is 6-8 % faster (20-30 % next to the pair with its weights in VRAM), so the default shares it:
`uv run agx-ai start vllm-rtx3090-nemochonk` starts the pair first, then this configuration with 132 experts per block
(`NEMOCHONK_RVII_PER_BLOCK`): with 136, the Radeon VII peaked at 16234 of 16368 MiB while both servers worked without
a pause; with 132 at 15752 MiB under four image streams. While both servers work without a pause, their long kernels
delay the worker's: chat 41-44 t/s, 76 t/s with the pair on 40 of the 60 compute units (`HSA_CU_MASK`; the pair is
then 21-27 % slower, table in its README). Since then, the pair gets 40 compute units only while Mistral generates, and
the experts are split by measured times ([below](#split-by-measured-times-and-compute-units-by-load-2026-12-18)). For
the whole card: stop the pair and start this one with `NEMOCHONK_RVII_PER_BLOCK=` (empty).

### Split by measured times and compute units by load (2026-12-18)

Two changes for the time when both work:

- **The split between the CPU and the Radeon VII by measured times** (`experts/server.cpp`, `NEMOCHONK_SPLIT`): the
  CPU expert server gave the Radeon VII as many of its experts in a decode step as it computes in the time that the CPU
  needs for the rest, by fixed costs (50 µs per expert on the CPU, 45 µs + 10 µs per job of up to 4 tokens on the
  Radeon VII). Now it fits both as straight lines to the last ~100 requests: the CPU's time of its part of each request,
  and the Radeon VII's time from the request to its answer (the worker writes the time of its answer, `done_ns` in
  `rvii.h`, protocol version 2, as the CPU's own wait would only bound it). The fixed costs are the prior of the fits,
  and a request without work for the Radeon VII lets its fit return to them, so that it gets work again after a busy
  phase. With the pair idle, the fits are close to the old costs (CPU 24-36 + 41-44 µs per expert, Radeon VII 53-59 +
  11-12 µs per job); while the pair computes, the Radeon VII's fixed part rises to 150-210 µs and its part per job to
  18-19 µs (its own kernels run longer: [below](#the-workers-wait-under-load-2026-12-18)), and the CPU takes ~1 more of
  the ~10 experts per request.
  `NEMOCHONK_SPLIT=fixed`: the old split; `NEMOCHONK_STATS=n` logs the fitted lines every n requests.
- **The pair's compute units by Mistral's load** ([`../vllm-radeon-vii/cu_switch.c`](../vllm-radeon-vii/cu_switch.c),
  preloaded in the pair's containers): the CPU expert server counts its requests in `/dev/shm/nemochonk-busy`, and the
  library sets the compute-unit mask of the pair's queues at run time (`hsa_amd_queue_cu_set_mask`, ~0.1-0.3 ms per
  switch) to 40 units while the counter changed in the last 300 ms, and to all 60 otherwise. A probe kernel ran 4.81 ms
  on all units and 6.93 ms on 40, switching back and forth with the counter.

Same session, each variant started anew, the pair under load as [before](#next-to-the-embedding-pair-with-its-weights-in-ram-2026-12-18)
(2 threads of embeddings, 2 of reranking, 1 of images, without a pause), chat test with 6 requests each (±10 %):

| Split | Pair's compute units | Mistral, pair idle | Mistral, pair under load | Pair alone: embeddings, 64 x 500 tokens / rerank 20 chunks |
|---|---|---|---|---|
| fixed (before) | 40 always (`HSA_CU_MASK`) | 94.1 / 94.4 t/s | 79.0 / 78.6 t/s | 4356 / 4371 t/s, 2.09-2.13 s |
| measured | 40 always | 92.2 / 90.7 t/s | 84.3 / 84.5 t/s | (the same) |
| fixed | 40 while Mistral generates | 93.0 t/s | 82.5 t/s | 5526-5574 t/s, 1.66-1.72 s |
| **measured** (default) | **40 while Mistral generates** | 95.4 / 96.7 t/s | 82.1 / 77.3 t/s (one request at 56 t/s) | 5526-5574 t/s, 1.66-1.72 s |

The measured split gave 6-7 % more under load with the fixed mask, and nothing measurable with the pair idle. The
switch gives the pair its full speed back whenever Mistral is idle (27 % more embeddings, reranking 2.1 -> 1.7 s). Under
load it may cost Mistral ~3 %, within the noise of a single run: in two more alternating rounds with the measured split
(chat under load only), the fixed mask gave 82.3 / 78.5 t/s, the switch 82.7 / 77.9 t/s, and the switch kept narrow
after the first request (`CU_SWITCH_HOLD_MS` of a day) 83.4 / 80.8 t/s; over all runs, 82.4 t/s on average with the
fixed mask and 80.0 t/s with the switch. As the narrow switch is as fast as the fixed mask, the library reaches all of
the pair's queues; the difference probably comes from the starts of requests after a phase on all units. Against the
old default (fixed split and mask, 79 t/s under load), the new one is as fast under load and lets the pair run at full
speed otherwise. With it, the retrieval test gave 44/44 at 9151 tokens, as before, and the pair's embeddings and
rerank scores were identical with Mistral idle and while it generated (the mask switching 30 times in the test). To keep
the pair at 40 units always (e.g. if Mistral is used at the same time as heavy embedding jobs), set `HSA_CU_MASK=0:0-39`
and `CU_SWITCH_SHM=` (empty) for both services of the pair in an override file.

### The worker's wait under load (2026-12-18)

Superseded by the [next section](#one-kernel-per-request-on-the-radeon-vii-2026-12-20): the worker did also wait in front of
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

### One kernel per request on the Radeon VII (2026-12-20)

The worker computes a request with one kernel instead of three and launches it without the HIP runtime
([`rvii_experts/README.md`](rvii_experts/README.md#the-kernel-2026-12-20)): 45 instead of 96 µs for the requests of one
answer, 115 instead of 328 µs for those of four agents, and 70 µs instead of 3.6 ms next to the working embedding pair,
whose kernels it waited for on two of the GPU's four compute pipes.

In the served model, the worker's containers swapped under one running server, warmed up after each swap; milliseconds per
step as the mean of four answers of 500 tokens (chat, code, an edit, LaTeX), and 4 agents with 16k tokens of context:

| Embedding pair | Worker | One request | 4 agents in total |
|---|---|---|---|
| idle | before | 13.0-13.8 ms per step (5 runs) | 185-221 t/s |
| idle | one kernel | 13.2-13.5 ms per step (6 runs) | 187-228 t/s |
| working without a pause | before | 19.4 / 18.8 ms per step | 118-131 t/s |
| **working without a pause** | **one kernel** | **13.8 / 14.0 ms per step** | **184-209 t/s** |

Three of the 14 runs with the pair idle (14.4-15.2 ms) were left out: the Radeon VII's fitted times were higher in them, so
something else used it. So with the pair idle, nothing changes yet, as **the CPU is the longer side**: of the ~9 cold experts of a
block, it computes the ~4 that the Radeon VII does not have, ~215 µs, while the Radeon VII needs ~60 instead of ~110 µs for
its 5 (with four agents ~550 against ~140 µs). It has 132 of the 420 cold experts per block, so faster kernels cannot take
more work from the CPU, only more experts in its VRAM could. Delays added to the worker's answers show the margin: +50 µs
cost one request 0-3 %, +100 µs 3-4 % and +200 µs ~10 %. Even the old kernels would be the longer side only if the CPU and the RAM
were about twice as fast, so overclocking them changes little here; the gain is next to the working pair, and the room for
more experts in the Radeon VII's VRAM.

Checks with the default configuration: retrieval 88/88 at 9k and 33k tokens; `parallel_check` with 4 clients 68 answers with
the pair idle and 65 with it working, all right; chat 138.0 t/s, edits 232 t/s, prompts 2284 / 3061 t/s at 6.4k / 32k, as
before. The Radeon VII peaked at 15732 MiB with the pair working (15752 MiB before).

## Context: the K/V in RAM (2026-12-18)

The sparse attention reads only 2048 rows of K/V per token and layer, so with `NEMOCHONK_KV_RAM=1` those rows (528 bytes
per token and layer: 4.75 GiB at 1M tokens for the 8 layers and the MTP layer) are in pinned RAM, read over PCIe by the
attention kernels and written there by the cache writer (`agx_ampere.host_kv`: a CUDA tensor over the host memory, with
the same row numbers), while the VRAM pages of those layers shrink to a 16-byte stub. The indexer's keys (which it
scans in full every step) and the Gated DeltaProduct states stay in VRAM: ~1.6 KB per token, 1.42M tokens in 2.3 GB.
A random read of 73728 rows (a decode step's worst case) takes 2.6 ms over PCIe; in practice the 4 tokens of a step
share most of their rows. The prefill workspace of the sparse attention is one request's context (`max-model-len` rows,
1 KiB each) instead of 5 times that (1.3 GiB less at 262144 tokens).

The setups back to back (same day, the same tests, the Radeon VII whole):

| Setup | Experts per block on the RTX 3090 | Prompt, 32k | Chat | Generation at 6.4k / 32k / 100k | Peak VRAM |
|---|---|---|---|---|---|
| 262144 tokens, K/V in VRAM | 80 | 2463 t/s | 58.9 t/s | 59.3 / 66.9 / 61.9 t/s | 21989 MiB |
| 262144 tokens, K/V in RAM | 80 | 2438 t/s | 56.7 t/s | 68.3 / 59.9 / 60.1 t/s | 22043 MiB |
| 1048576 tokens, K/V in RAM | 80 | 2431 t/s | 58.7 t/s | 53.0 / 61.0 / 68.5 t/s | 23167 MiB |
| 1048576 tokens, K/V in VRAM (7 GB) | 22 | 2361 t/s | 51.5 t/s | 61.3 / 62.5 / 57.8 t/s | 22299 MiB |
| **Default**: 1048576 tokens, K/V in RAM | 64 | 2411 t/s | 57.1 t/s | 59.5 / 58.0 / 65.7 t/s | 21713 MiB |

The K/V in RAM costs nothing measurable (within the ±10 % of generation that the draft acceptance causes), and 1M tokens
in VRAM would leave room for only 22 experts per block (chat -12 %). The default keeps 64 instead of 80 experts per block
on the RTX 3090 (1-3 % slower), so that a desktop of ~2 GiB still fits next to a 1M-token prompt (the peak was 23852 MiB
with 80 and a desktop of 0.6 GiB).

Long contexts (needles in repeated code, fresh or partly from the prefix cache): the right answer at 23k, 90k, 151k, 301k,
411k, 731k, 774k, 819k and 1037380 tokens. Two prompts whose text was cut off at an arbitrary place (654k and 1045018
tokens) got no reasoning and a continuation of the document instead of an answer; the same depths with other cuts were
right, so it is the prompt, not the context length. Prompt speed falls with the depth (the indexer scores every earlier
position): ~1700-2400 t/s up to 100k, ~1000 t/s at 200-400k, ~425 t/s from 400k to 1M; generation ~60 t/s up to 100k,
42 t/s at 400k, 40 t/s at 1M.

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
  [`draft_vocab.txt`](draft_vocab.txt) from the model's own answers with
  [`agx_ai.vllm.draft_vocab`](../agx_ai/vllm/draft_vocab.py), `NEMOCHONK_DRAFT_VOCAB=file:n`, empty for the whole
  vocabulary): the drafter needs only the argmax, and the target verifies every token, so the output is the same.
- **88 experts per block on the RTX 3090** (`NEMOCHONK_HOT`, `RVII_HOT`) in the VRAM that int8 freed.
- **The Radeon VII's kernels** with FP16 dot products: 20-25 % less time per request
  ([`rvii_experts/README.md`](rvii_experts/README.md)).
- **The CPU's experts in 2-16 parts** ([`experts/server.cpp`](experts/server.cpp)): an expert was 2 jobs of half its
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
| The hot experts' activation and w2 ([`hot.cu`](experts/hot.cu)): only the rows of the nonzero neurons | ~47 µs per block | ~27 µs |
| The indexer's scores of a step: the pages read once for its tokens, and only those in use (200 / 32k / 1M positions) | 32 / 57 / 892 µs per layer | 5 / 14 / 334 µs |
| The top-k's walks and sums in groups (3000 / 1M positions) | 47 / 111 µs | 33 / 89 µs |
| The K/V of the latest 64k tokens in the VRAM too (`NEMOCHONK_KV_VRAM`, 306 MB, a write-through copy by blocks), beyond 2048 tokens of context | ~216 µs per layer | 13-24 µs |
| Prompts: the cold experts copied during the mixer too, two staging pools, conversions on their own stream | 2146 t/s at 32k | 2651-2798 t/s |
| vLLM's threads off the expert threads' cores and their SMT siblings (the main thread mostly ran on a sibling) | 19.2 ms per step | 17.4 ms per step (with a fixed placement) |

Everything together, with the placement of the [next section](#experts-that-follow-the-conversation-2026-12-19)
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

## Experts that follow the conversation (2026-12-19)

The experts that an answer uses depend on its topic. The share of the (token, expert) pairs of 37 answers (500 tokens
each: edits, code, agent output, chat, Finnish, mathematics, LaTeX) that the experts of the RTX 3090 (104 per block) and
of both GPUs (236) cover, by how they are chosen:

| Chosen by | 104 per block | 236 per block |
|---|---|---|
| The fixed ranking (24-60 % and 52-86 % of an answer) | 46 % | 74 % |
| The prompt's own usage | 51 % | 76 % |
| The ranking and the prompt | 55 % | 79 % |
| The previous request on the same topic, the ranking and the prompt | 64 % | 86 % |
| The answer itself (the best possible) | 83 % | 96 % |

A ranking from more conversations hardly helps: made without the topic in question, it covers about as much as the
present one. So
the experts are exchanged while the model generates ([`placement.cu`](experts/placement.cu),
[`placement.h`](experts/placement.h), `NEMOCHONK_ADAPT=1`). Each expert has a score: the pairs of the decode steps, which
the GPU counts, halved every 300 steps. A new prompt shrinks the old scores and adds the ranking and the prompt's own
usage, once its answer starts. A thread of its own chooses the replacements and copies them from the RAM to the RTX 3090 (2 x 12 experts at
a time) and the Radeon VII (16); between two steps, one kernel converts those that have arrived and changes the slot table.
Nothing waits for the copies. Over long answers (1500 tokens; chat, code, an edit, LaTeX), against a fixed placement with
the same code:

| | Time per step | Cold pairs per block (of 30) |
|---|---|---|
| Fixed ranking | 18.7 ms | 14-20 |
| **Following the usage** | **13.7 ms** | 4-11, falling during the answer |

Short answers on changing topics (the chat test) gain little.

- All experts are in the RAM now (46.2 GiB instead of 36.8), as the ones in the VRAM can become cold. The vLLM process
  shares this memory with the Radeon VII's worker (a file descriptor passed over a socket in `/dev/shm`,
  [`layout.h`](experts/layout.h)). With the worker reading its new experts from the disk instead (up to 3.5 GB/s), vLLM's
  main thread became slower.
- The first version chose the experts in Python, in vLLM's main thread: the GPU then waited ~3.5 ms per step for the
  next launches.

## Parallel requests (2026-12-20)

Up to 4 requests at once (`max-num-seqs: 4`), which share the context of 1420501 tokens. Agents with a cached context of
16k tokens each, all asking at once (`agx_ai.benchmark.vllm.concurrent_agents --depth 16000`, 400 tokens per answer; the
total includes the time to the first token):

| Agents | One request at a time (before): per agent, in total | Up to 4 at once (two runs): per agent, in total |
|---|---|---|
| 1 | 138 t/s, 97 t/s | 151-152 t/s, 107-108 t/s |
| 2 | 141 t/s, 102 t/s (the second one waits 5 s) | 106 t/s, 142-146 t/s |
| 4 | 141 t/s, 102 t/s (the last one waits 13 s) | 71-72 t/s, 182-186 t/s |

- **The limit is the RAM's bandwidth.** The requests share few experts: a block needs ~27 cold experts with 4 requests
  and 8-10 with one, of which the CPU computes ~10 and ~4. 16, 24 and 31 threads all take ~43 µs per expert, as they
  read at the 65 GB/s that the RAM gives (`experts/bench_server.cpp`).
- **One request is as fast as with `max-num-seqs: 1`** (alternating, two starts each: chat 143.1 and 142.9 against 142.8
  and 141.2 t/s). One start was ~10 % slower than the others with the same settings, with a longer wait for the CPU's experts
  (perhaps from the places of the experts in the RAM), so compare several starts.
- **A prompt next to answers** gets a chunk only every 32nd step (`prefill-schedule-interval`, an option of vLLM), as a
  step with a chunk takes 1.5-2.5 s. The prompt of ~90k tokens came while another request generated:

  | Chunk, interval | The answer meanwhile | The prompt's first token after |
  |---|---|---|
  | 4096 tokens, every step | 4.5 t/s | 36.1 s |
  | 4096 tokens, every 16th step | 22 t/s | 41.8 s |
  | 4096 tokens, every 32nd step | 41 t/s | 44.2 s |
  | **8192 tokens, every 32nd step** (default) | **26 t/s** | **34.4 s** |

- **The indexer** scores a step's tokens by request, each request's pages read once: exactly the CUDA kernel's scores up
  to 1e-5 of ~80, and the same positions. Decode steps of 1-4 requests have CUDA graphs.
- **The prompts' workspace** stays at one context (1 GiB). vLLM computes prompts that do not fit together one after
  another.
- **Quality**: 32 prompts of 800-6500 tokens, alone and 4 at once, at temperature 0: all answers right, the
  log-probabilities up to the first different token 0.015-0.016 apart on average, against 0.014-0.015 between two runs
  alone (the experts move between the GPUs and the CPU, so even identical runs differ). Retrieval 88/88 at 9151 and
  33144 tokens. Two prompts of 537k tokens at once, more than the workspace holds, and one of 1.04M: the fact in each
  was found. Images of three requests at once, next to a text: 12 of 12 answers right.

- **VRAM**: the peaks of several requests do not add up to more than that of the longest prompt (23462 MiB): 23122 MiB with
  four requests of 4 images of 1540 x 1540 pixels each, 22848 MiB with images and text next to a 537k-token prompt, and
  23413 MiB with three 537k-token prompts, which do not fit the cache together (all answers right, 631 s).

Two bugs found on the way, both in our own code:

- **Mixed rows in the VRAM's copy of the K/V** (since 2026-12-19, also with one request): if two blocks of one prompt
  chunk had the same frame, or a block went on while a new one took its frame, rows of both ended up in it, and the
  attention read wrong K/V from there. Now the blocks claim their frames before any row is written. This may have caused
  the answer without visible text of 2026-12-20 ([`TODO.md`](TODO.md)), which is not proven.
- **Tokens taken for another request's** in chunks with several prompts (it needs several requests, so it was never in
  use): the indexer took `token_to_seq` of vLLM's metadata as the request of each token, but it is the one of each
  context position. The top-k then wrote outside its workspace: an illegal memory access, or a damaged server that
  answered everything with "appe appe". A test with long prompts did not show it, as each of them filled its chunks
  alone; [`parallel_check`](../agx_ai/benchmark/vllm/parallel_check.py) does within seconds.

[`check_kernels.py`](../agx_ai/vllm/nemochonk/check_kernels.py) checks the copy of the K/V and the indexer's scores in the
image, without the model.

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

## Prompts on the Radeon VII (2026-12-20)

Of a prompt chunk of 8192 tokens, each block uses ~460 of the 512 experts, ~370 of them not in the RTX 3090's VRAM. The
CPU computed ~190, and ~180 were copied to the RTX 3090, also those that the Radeon VII has. Now it computes them: a batched
kernel of its own ([`rvii_experts/`](rvii_experts/README.md#prompt-chunks-2026-12-20)), ~1.1 µs per (token, expert) pair
with the copies of the inputs and outputs, against ~4 µs of the kernel for decode steps.

Before and after with the standard benchmark (`--tests chat depth edit --long-requests 2`, the embedding pair idle, one server
start each, the same code otherwise):

| Prompt tokens | Without | With the Radeon VII | |
|---|---|---|---|
| 2032 | 1098 t/s | 1273 t/s | +16 % |
| 2202 (the edit test) | 1252 t/s | 1643 t/s | +31 % |
| 6432 | 2662 t/s | 3298 t/s | +24 % |
| 32031 | 3839 t/s | 4575 t/s | +19 % |
| 100032 | 3947 t/s | 4489 t/s | +14 % |

Chat (137.2 and 139.4 t/s) and edits (234 and 232 t/s) as before. The numbers without it are higher than the earlier ones
of this README, as the CPU's share of the experts had been changed on the RTX A4000s meanwhile
([`agx_share.py`](../agx_ai/vllm/nemochonk/agx_share.py), +21-25 % at 32k-100k here).

Prompts of the same texts in turn on one server, the medians per block (the 8192-token chunks of 32k prompts):

| Tokens of the chunk | Experts copied | Time per block | Prompts next to the working embedding pair |
|---|---|---|---|
| ~500 | 78 -> 44 | 18.3 -> 11.9 ms | |
| ~1500 | 120 -> 70 | 25.0 -> 16.8 ms | 949 -> 1190 t/s |
| ~4000 | 166 -> 92 | 42.9 -> 33.5 ms | 2002 -> 2486 t/s |
| 8192 | 175 -> 96 | 57.4 -> 46.9 ms | 3607 -> 3928 t/s (32k tokens) |

- **The split** follows the measured times of all three ([`agx_share.py`](../agx_ai/vllm/nemochonk/agx_share.py)): the Radeon
  VII gets all its experts of the chunk as long as it is ready before the RTX 3090 (27 of 35 ms with 8192 tokens), else the
  least used of them. Next to the working embedding pair it is ~2.5 times as slow and gets 100 instead of 125 experts per
  block. The CPU's time is measured now too, instead of only whether it was late. Margins of 0.85, 0.95 and 1.0 were
  equally fast.
- **The pair** is slowed down meanwhile: in 66 s of prompts without a pause, 5 and 8 rounds of embeddings and reranking
  instead of 7 and 10 (too few to be exact). A prompt of 1M tokens takes 7.5 minutes.
- **Exactness:** the Radeon VII's sums of 2631 blocks against the same experts computed by the RTX 3090, with experts being
  replaced between the prompts and the worker killed during three of them: 0.3 % apart, at most 0.5 %, which is the
  rounding of the RTX 3090's BF16 outputs.
- **Answers:** retrieval 88/88 at 9151 and 33144 tokens; `parallel_check` 63 answers with the embedding pair idle and 50 with
  it working, all right; three facts in 1025849 tokens of whole files right, the first token after 450 s. A prompt of 1.05M
  tokens cut off at an arbitrary place was continued instead of answered, also without the Radeon VII (as
  [above](#context-the-kv-in-ram-2026-12-18)).
- **VRAM** of the Radeon VII: 103 MB more, at most 15774 of 16368 MiB with the pair working.
- **If the worker fails** during a chunk, the RTX 3090 computes its experts after all; a worker of an older version serves
  only the decode steps. `NEMOCHONK_RVII_PREFILL=0` (vLLM) turns it off.
- **Found on the way:** after a restart of the worker, the CPU server went on with the old table of its experts, also in
  decode steps, so the answers could be wrong until vLLM was restarted too. It told a new worker by its PID, which is always 1
  in a container. Now each start has a number of its own. The fix is in the worker's image.
- **What is left:** copying more experts to the Radeon VII over its own PCIe link while it has time. Without 40 of the copied
  experts at all, blocks of 8192 tokens took only 1 % less time, ~1500-4000 tokens 11-15 %, so it would gain less than that.

## The CPU's experts in the L3 caches (2026-12-21)

The CPU kernel of [`experts/expert_kernel.h`](experts/expert_kernel.h) is shared with the RTX A4000s, where it became faster
on 2026-12-20 ([part 2](../vllm-rtx-a4000-nemochonk/README.md#the-cpu-kernel-part-2-2026-12-20), bit-identical), and their
prediction of the next block's experts ([there](../vllm-rtx-a4000-nemochonk/README.md#the-next-blocks-experts-in-the-l3-caches-and-several-requests-2026-12-20))
ran only with tensor parallelism. Both on the Threadripper 3970X here, the RAM at 68 GB/s for the 16 threads (65 GB/s on
2026-12-20; `agx-ai info` shows the DIMMs' 2666 MT/s from the firmware's tables).

**In short:** the new kernel is in the image (edits 13.56 instead of 13.74 ms per step over 3 and 4 starts, but in two batches of
starts one after another, not alternated; chat 13.48 against 13.42 ms, no gain), about 1 % on edits at most;
the prediction works with one GPU too and makes the CPU's part shorter, but costs the GPU about as much, so it is off
(`NEMOCHONK_PREDICT=0`, [below](#across-starts)).

**The kernel** (`experts/bench_server.cpp`, the experts from the RAM, `POOL_GB=6 PLACE=fast`, two alternating runs each, the same
within 1 %), µs:

| | One thread, 1 token | One thread, 3 tokens | 16 threads: 4 experts x 3 tokens | 4 experts, 2 tokens each | 10 experts x 12 tokens |
|---|---|---|---|---|---|
| Before (the image of `0758b4b`) | 320 | 633 | 215 | 249 | 564 |
| **Part 2** | **266** | **513** | **203-204** | **234-235** | **514-517** |

A decode step's request reads its experts at 64-66 of the 68 GB/s that plain loads get on these 16 cores: arithmetic
can gain nothing more for experts that come from the RAM. The RAM is idle while the GPU works between two blocks, though.

**The prediction with one GPU** (`NEMOCHONK_PREDICT=1`, not the default): the next block's router, applied to this block's
input on a second CUDA stream ([`experts/predict.cu`](experts/predict.cu)), names its probable cold experts; while it waits, each of
the CPU server's threads reads its part of them into the L3 cache of its CCX, and the request's jobs of those neurons go to the threads
of that CCX (the "board" of tensor parallelism, here the server's own, with 8 lists for the 8 CCXs; `BOARD_LISTS` was 4). The
Radeon VII's experts, which the GPU sends to the CPU server too, are left out. Offline, with the RTX A4000s' hit rates and 400 µs of
idle time:

| µs per request | 4 experts x 3 tokens | 6 experts, 2 tokens each | 10 experts x 12 tokens |
|---|---|---|---|
| One list (before) | 204 | 332 | 514-516 |
| Lists per CCX, no prefetch | 209-210 | 330-331 | 511-512 |
| **Lists per CCX, prefetch** | **139** | **220** | **334** |

In the served model, the GPU's work between two requests is only ~240-430 µs, and only 26-30 % of the prefetches were complete
when the next request came. So the prefetch now reads **w1 (and s1) of all predicted experts first, then their w2**: the kernel
reads all of w1, but of w2 only the rows of the active neurons (~46 %), so w1 saves more per byte read. Offline, with the hit rate
measured here (`PRECISION=0.57`), µs per request:

| Idle time | 5 experts x 3 tokens: expert by expert | w1 first | 10 experts x 12 tokens: expert by expert | w1 first |
|---|---|---|---|---|
| 150 µs | 184-186 | **174-175** | 400-417 | **372-378** |
| 250 µs | 172-177 | **169-174** | 370-373 | **348-351** |
| 400 µs | 168-170 | 167 | 331-332 | 331-332 |

With two servers as on the RTX A4000s (`4-7,12-15;20-23,28-31`, here): 344-345 instead of 353-354 µs at 260 µs, 317 instead of 321-323
at 400 µs, so it is used there too.

**The served model**, the prefetch switched between the tests of one start (`NEMOCHONK_PREDICT_SWITCH=1` and
`/dev/shm/nemochonk-predict`, 4 rounds in alternating order, the embedding pair running and idle), ms per decode step from vLLM's
counters (the decode time / the steps, so without the luck of the drafts); range and mean:

| | Chat | Edits | 32k of context |
|---|---|---|---|
| Without | 13.62-14.08 (13.85) | 13.88-14.11 (14.02) | 14.51-15.08 (14.86) |
| **With** | 13.21-13.45 (**13.32**) | 13.70-14.08 (**13.87**) | 13.56-15.53 (**14.43**) |
| | -3.8 % | -1.1 % | -2.9 % |
| Expert by expert (another start): without / with | 13.88 / 13.48 (-2.9 %) | 14.31 / 13.89 (-2.9 %) | 15.45 / 14.82 (-4.1 %) |

- `NEMOCHONK_STATS`: the CPU answers in 147-156 µs, ~290 µs before the next request; the Radeon VII takes 6.2-6.4 of the ~9.5 cold
  experts per request (4.8 of 9.4 in the start before: the split follows the measured times). The prediction finds 47-48 % of the CPU's
  experts, 33-34 % of the prefetched ones are used, and 57 % of the prefetches are complete.
- **Four agents** (`concurrent_agents --depth 16000 --agents 4 --max-tokens 400`, alternating): 198, 217 and 224 t/s in total with the
  prefetch, 210-211 without; the first run of each start is slower, while the experts in the VRAM follow the new topic.
- **Prompts** of 32k tokens: 4696-4759 against 4714-4780 t/s (4 runs each, alternating), within the spread. Prompt chunks have no
  prediction.
- **Quality**: the prefetch only changes which thread adds what, i.e. the order of sums. Retrieval 88/88 with and without it at 9k and
  33k tokens (`--answer-tokens 400`, MTP on), all answers identical, mean KLD 0.0004 (99 % 0.0054), 22 top-token flips in 4176
  positions.
- **Not adopted:** 3 threads per CCX (24) instead of 2: the same within 1-3 % offline, also with the prefetch.

### Across starts

The switch above leaves the GPU's part of the prediction (the next block's router and the choice of the experts, on a second
stream in the CUDA graphs) in both arms. Against the image before (that of `0758b4b`) and the new one without the prediction,
in alternating starts of the production compose file (each: a warm-up round, then the measured one; ms per decode step,
the mean of a start's two rounds; t/s of the measured rounds):

| | Starts | Chat, ms per step | Edits, ms per step | Chat, t/s | Edits, t/s |
|---|---|---|---|---|---|
| The image before | 4 | 13.27-13.53 (13.42) | 13.68-13.89 (13.74) | 140-144 | 240-248 |
| **New, `NEMOCHONK_PREDICT=0`** (the default) | 3 | 13.46-13.50 (13.48) | 13.54-13.59 (**13.56**) | 136-140 | 247-249 |
| New, `NEMOCHONK_PREDICT=1` (alternated with both) | 7 | 13.02-14.06 (13.41) | 13.68-14.21 (13.83) | 134-145 | 231-246 |

- With the prediction, edits were 2 % slower than without it, and chat was the same within the spread: the GPU's part costs about
  as much as the CPU saves. Here the decode step waits for the cold experts only ~1.1 ms of ~13 (profile of 2026-12-19), against ~3.4 of ~17 ms on
  the RTX A4000s, where the prediction gained 3-8 %.
- The new kernel (no prediction against the image before): edits 1.3 % faster, chat no faster (13.48 against 13.42 ms). These two
  ran in different batches (starts 1-8 and 9-14), not alternated with each other, so take this as at most ~1 %.
- Prompts (starts of the image before and of the new one with the prediction, which prompt chunks do not use): warm 6.4k
  3223-3446 against 3369-3464 t/s, 32k 4666-4702 against 4645-4759 t/s. The peak VRAM of the server's processes: 20516 and
  20530 MiB.
- One start of the new image was ~4 % slower in everything (chat 14.06, edits 14.21 ms), as seen before
  ([parallel requests](#parallel-requests-2026-12-20)): compare several starts.

## Images (2026-12-18)

The model takes text and images (no video or audio): a Pixtral tower of 30 layers (3.3 GB in BF16), up to 1540 x 1540
pixels in patches of 14 x 14, merged 2 x 2 into up to 3080 tokens. The RTX 3090 has ~1.6 GiB left at the peak of a 1M-token
prompt, so the tower's layers stay in pinned RAM and are copied to two buffers of one layer each while vLLM's own tower
computes ([`agx_vision.py`](../agx_ai/vllm/nemochonk/agx_vision.py), `NEMOCHONK_VISION_STREAM=1` by default); the patch
embedding, the norms, the patch merger and the adapter (68 MB) stay on the GPU. `config.yaml` allows 16 images per
request (`limit-mm-per-prompt`) and does not run the tower at startup.

- **Answers:** test cards with text, a number and a shape (640 x 480 to 1540 x 1540 pixels) were read right every time:
  the text, the number of each card, "red rectangle" or "red square".
- **Speed:** a 1540 x 1540 image (3116 prompt tokens) 2.9-3.0 s to the first token, a text prompt of 2516-4261 tokens
  2.2-2.5 s, so ~0.6 s for the tower; a 640 x 480 image (468 tokens) 2.0 s for the whole answer. The first image after
  a start compiles kernels (~10 s).
- **VRAM:** 21544 MiB at rest (21510 MiB text only), 22764 MiB at the peak of three 1540 x 1540 images, below the
  22957 MiB of a 1M-token prompt (the tower's buffers are freed before the prompt's chunks); also 22764 MiB for a
  1540 x 1540 image after 203118 tokens of text and 22756 MiB for 8 images in one request (4 of 1540 x 1540 pixels,
  14082 tokens), all read right. A 1540 x 1540 image after 1041000 tokens of text was read right too: 1043105 tokens
  in 27 min, peak 23475 MiB (from 21774 MiB idle with a larger desktop), at ~26 min in the prompt's deep chunks, not
  at the image; at least 38 GB of RAM stayed available.
- **RAM:** the tower's 3.3 GB pinned with exactly its size (`agx_ampere.empty_pinned`; PyTorch's `pin_memory` rounds
  each buffer up to the next power of two), as is now the token embedding (1.5 GiB, which took 2 GiB).

## Indexer on Ampere

DeepGEMM's FP8 MQA-logits kernels need Hopper. [`agx_indexer.py`](../agx_ai/vllm/nemochonk/agx_indexer.py) scores
decode steps with a kernel that reads the int8 key pages in place (0.4 ms for 4 tokens over 262144 positions) and prompt
chunks with BF16 matrix products, and selects the exact top 2048 with a radix select over the float bits (3 passes of
11/11/10 bits, ties by position; 0.3 ms for 16 rows of 262144, 0.5 ms for 64 rows). All kernel sizes are independent of
the data, so the decode steps run in CUDA graphs.

Since the work on the RTX A4000 ([`../vllm-rtx-a4000-nemochonk`](../vllm-rtx-a4000-nemochonk/README.md#the-indexer),
2026-12-18), prompt chunks and the decode steps of one request are scored by a Triton kernel on the tensor cores that
reads the key pages in place (`NEMOCHONK_FUSED_INDEXER=1`; prompt chunks with the rounding of the matrix products,
decode steps exactly as the CUDA kernel: the same selections in the decode tests, and in prompts but for one position
at the threshold in 1 of 512 rows at 1M), the CUDA kernel's shared memory is padded
(it had 32-way bank conflicts), and the top-k's bin search walks 256 partial sums instead of 2048 bins. On the RTX A4000:
a prompt chunk's indexer 3.6-4.6x as fast at 1M positions, the decode step's 18.8 -> 6.7 ms at 1M and 2.7 -> 1.0 ms at
32k positions (9 layers). On the RTX 3090, see [below](#kernels-part-3-2026-12-19). The CPU kernel's w1 loads two blocks at once (1.37x per
thread in isolation, as fast on the A4000's machine, whose RAM bandwidth limits it).

## Commands

```sh
# The embedding pair with its weights in RAM first, then Mistral 5 Nano with 132 experts per block on the Radeon VII.
# Both images have to be of the same version (2026-12-19 or later, protocol version 3 of experts/rvii.h): until the
# workflows have published them, build them locally (below) and add --no-pull.
uv run agx-ai start vllm-rtx3090-nemochonk
# The whole Radeon VII instead (no embedding model and reranker; 6-8 % faster with the version of 2026-12-18)
docker compose -f ../vllm-radeon-vii-embedding/docker-compose.yml stop
NEMOCHONK_RVII_PER_BLOCK= docker compose up -d --force-recreate
docker build -f vllm-rtx3090-nemochonk/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-nemochonk .
docker build -f vllm-rtx3090-nemochonk/rvii_experts/Dockerfile -t ghcr.io/agenttix/agx-ai/nemochonk-rvii-experts .
```

The weights (63 GB) are downloaded once into the Hugging Face cache:
`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6`.

Requests take `reasoning_effort` (`low`, `high` or `max`). Without it, the prompt gets `high`: the default of
`model_settings_builder` in the checkpoint's `tekken.json`, which mistral_common renders as
`[MODEL_SETTINGS]{"reasoning_effort": "high"}` (checked with `/tokenize`). The benchmarks send `low` where they
turn thinking off (`enable_thinking: false`, e.g. the edit and retrieval tests, `bench_http.mistral_payload`) and
nothing, so `high`, otherwise. The model card recommends `temperature=1.0`,
`top_p=1.0` and `min_p=0.005`. The model reasons briefly even with `low`, so the retrieval test needs room for it:
`uv run -m agx_ai.benchmark.quality_http --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env --tests retrieval
--depth 8000 --answer-tokens 400` (with the default 24 tokens, 1/44 answers, all of them cut off while reasoning).

Environment of the vLLM container: `NEMOCHONK_HOT` (experts per block on the RTX 3090), `NEMOCHONK_CPUS` (the CPU
threads), `NEMOCHONK_STATS=n` (the CPU server's times every n requests), `NEMOCHONK_USAGE=file` (expert counts),
`NEMOCHONK_EMBED_RAM=0` (the embedding on the GPU), `NEMOCHONK_KV_RAM` (the K/V in RAM, 1 in the compose file), `NEMOCHONK_CPU_PREFILL=0` (prompts stream all cold experts), `NEMOCHONK_RVII_PREFILL=0` (the
Radeon VII computes nothing of prompts),
`NEMOCHONK_REFERENCE=1` (the PyTorch reference), `NEMOCHONK_INT8=0` (the dense layers in BF16),
`NEMOCHONK_DRAFT_VOCAB=file:n` (empty: the whole vocabulary for drafts), `NEMOCHONK_GDP=0` (FLA's recurrence in decode
steps), `NEMOCHONK_THP=1` (huge pages for the host buffers), `NEMOCHONK_SPLIT=fixed` (the split between the CPU and the
Radeon VII by fixed costs instead of measured times), `NEMOCHONK_CPU_US` / `NEMOCHONK_RVII_US` /
`NEMOCHONK_RVII_FIXED_US` (those costs, and the prior of the measured split), `NEMOCHONK_VISION_STREAM=0` (the vision tower in VRAM, 3.3 GB),
`NEMOCHONK_VISION_PATCHES` (patches encoded at once, 16384), `NEMOCHONK_OVERLAP=0` (the cold experts after the mixer),
`NEMOCHONK_ADAPT=0` (the fixed ranking, 9.4 GiB less RAM), `NEMOCHONK_ADAPT_HALF_LIFE` (steps, 300) and the other
constants of the scores (`placement.cu`), `NEMOCHONK_DRAFTS` and `NEMOCHONK_DRAFT_COST` (the number of drafts by the acceptance, `agx_draft_count.py`), `NEMOCHONK_KV_VRAM`
(tokens whose K/V are in the VRAM too, 64512; 0: none), `NEMOCHONK_PREDICT=1` (the next block's predicted experts read into the CPU's
L3 caches; 0 in the compose file), `NEMOCHONK_PREDICT_SWITCH=1` (tests: `/dev/shm/nemochonk-predict` switches that between requests,
its first 8 bytes 0 or 1). Of the compose file: `NEMOCHONK_RVII_PER_BLOCK` (experts per
block on the Radeon VII, 132; empty: as many as fit).
