# Mistral 5 Nano (NemoChonk 95B-A7B) on the two RTX A4000 of the big machine

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95.2B parameters, 6.7B
active, MXFP4 routed experts) on both RTX A4000 with tensor parallelism (TP 2), next to Qwen3-VL-Embedding-2B and
Qwen3-VL-Reranker-2B as in the default Qwen4 configuration ([`../vllm-rtx-a4000-qwen4`](../vllm-rtx-a4000-qwen4/README.md)).
The image, the Ampere port of Mistral's vLLM fork and the experts outside the VRAM are those of
[`../vllm-rtx3090-nemochonk`](../vllm-rtx3090-nemochonk/README.md); this configuration adds tensor parallelism to them.
The same ports and API key as `../vllm-rtx-a4000-qwen4` (the LLM on 9931, the embedding model on 9933, the reranker on
9934); the model name is `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

| Configuration | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| **Default** ([`docker-compose.yml`](docker-compose.yml)): TP 2; each GPU owns every second expert of each block's ranking, its 52 most used in its VRAM and the rest in its pinned RAM (CPU in decode, 8 threads per GPU on one CCX of two CCDs each; streamed to the GPU in prompts); the dense layers in int8 (split between the GPUs), the rest in BF16; int8 KV cache with the sparse attention's K/V in RAM; the indexer's scores on the tensor cores; MTP with 2 drafted tokens from the 32768 most frequent tokens (their int8 rows split evenly between the GPUs); text only; Qwen3-VL-Embedding-2B (GPU 1) and Qwen3-VL-Reranker-2B (GPU 0) with their weights in RAM | 1048576 (KV cache 1105606 tokens); the VL models 4096 | 12461 / 12394 MiB idle with the VL servers; 14683 / 14868 MiB during a 1040032-token prompt (the VL servers idle; 13768 / 13757 MiB without them after the drafter's head of the same day) | Mistral 55.5 GiB at rest (2 x 18.4 GiB of pinned experts, 2 x ~5 GB of K/V) + ~8 GiB for each VL server: ~72 GiB in all | chat 67.6-67.9 t/s; 66.0-71.1 / 70.7-72.2 t/s at 6.4k / 32k; edits 82.6-83.1 t/s; 43.2 t/s at 1M | 1742-1780 / 2146-2148 t/s at 6.4k / 32k; 1989 t/s at 300k; 1M tokens in 15.1 min (1146.5 t/s on average) | one request at a time; retrieval 88/88 at 10k and 34k tokens, at 300k and 1M tokens 7/8 lookups and 7/12 two-step ones ([deep retrieval](#deep-retrieval)), in the newer 44-question test at 300k 29-32/32 lookups and 5-7/12 two-step ones (runs vary by 3-5 answers); KLD against the exact reference at the noise floor ([below](#quality), measured with 80 per block and 327680 tokens); the first request after a start compiles kernels for ~1 min |

Measured on 2026-12-18 (late) with `bench_http.py --tests chat depth edit --depth 6400 32000 --repeat 2 --long-requests
1 --chat-n-predict 256` (two runs: the ranges), `--tests depth --depth 300000` and `--tests depth --depth 1040000
--repeat 1 --long-requests 1 --timeout 3600`, without the VL servers (the earlier VRAM numbers are with them). The
whole default with the VL servers running and idle, after the build: chat 68.5 t/s and edits 82.8 t/s (one round),
peak 14161 / 14160 MiB in that test, retrieval 88/88 at 9k and 33k tokens. The configuration before 1M tokens (327680 tokens, 80 experts per block per GPU) had chat 70.2 t/s and prompts of
1766 / 2007 t/s at 6.4k / 32k ([below](#experts-per-block-in-the-vram)).

## Hardware

Ubuntu 24.04.5 LTS (kernel 7.0.0-44-generic), AMD Ryzen Threadripper PRO 3975WX (Zen 2, 32 cores, 64 threads), 192 GB
of DDR4-3200 ECC in 8 channels (4 x 32 GB and 4 x 16 GB, 188.5 GiB visible to the OS, shared with other users), 2x
NVIDIA RTX A4000 (Ampere GA104, sm_86, 16 GB GDDR6 each, 448 GB/s, PCIe 4.0 x16, no NVLink, peer-to-peer copies between
them), no NPU. See [`../vllm-rtx-a4000/README.md`](../vllm-rtx-a4000/README.md#hardware) for the details.

## 1M tokens of context (2026-12-18)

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

### Deep retrieval

`quality_http.py --tests retrieval --depth 300000 1030000 --lookups 8 --answer-tokens 400` (the default of 1M tokens):

| Context | Single lookup | Two-step lookup | Time |
|---|---|---|---|
| 300686 tokens | 7/8 | 7/12 | 178 s |
| 1030692 tokens | 7/8 | 7/12 | 992 s |

The same test at 300k with the indexer's unfused path (`NEMOCHONK_FUSED_INDEXER=0`) gave the same 20 answers word for
word in 298 s: the misses (a region of another service in the two-step questions, a lookup answered with the question's
last sentence or a continuation of the code) are the model's at that depth, not the kernels'. At 9k and 33k tokens
retrieval is 88/88.

## Kernels and CPU threads (2026-12-18)

### The indexer

The sparse attention's indexer scores every earlier position for each token and selects the top 2048 (`agx_indexer.py`,
`experts/indexer.cu` of `../vllm-rtx3090-nemochonk`). Its share grows with the depth:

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
[`bench_server.cpp`](../vllm-rtx3090-nemochonk/experts/bench_server.cpp) (64 MiB per thread, best of three):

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

### The CPU kernel

In isolation (one thread, random weights with 46 % of the neurons active), an expert for one token took 476 µs: w1
193 µs, w2 278 µs, i.e. ~5 GB/s, compute-bound. Two changes, in `expert_kernel.h` of `../vllm-rtx3090-nemochonk`:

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
that the all-reduce after each MoE block absorbs, ~1.2 ms per step), and the int8 GEMVs (whether they are at the
bandwidth needs their shapes: the profile recorded no shapes).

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
edit test, 98 MiB less VRAM per GPU. With one GPU (`../vllm-rtx3090-nemochonk`) the head is unchanged.

## Tensor parallelism (2026-12-18)

The port of [`../vllm-rtx3090-nemochonk`](../vllm-rtx3090-nemochonk/README.md) ran on one CUDA GPU. With
`tensor-parallel-size: 2`, vLLM splits the attention heads, the Gated DeltaProduct heads, the shared experts and the
lm_head between the GPUs, keeps the routers, the latent projections of the MoE blocks and the indexer on both, and expects
each MoE block's routed output to be summed over the GPUs (the fork's `FusedMoE` does an all-reduce). The changes, in the
shared code (the RTX 3090's single GPU behaves as before):

- **The experts** ([`agx_offload.py`](../agx_ai/vllm/nemochonk/agx_offload.py)): GPU r owns the experts at positions r,
  r + 2, ... of each block's ranking, so that both get equally used ones. Its first `NEMOCHONK_HOT` are in its VRAM, the
  rest in its own pinned RAM with its own CPU server (`NEMOCHONK_CPUS=4-7,12-15;20-23,28-31`: one list per GPU). In decode steps, the
  experts of the other GPU are neither computed nor sent to the CPU (the slot -2 of
  [`bridge.cu`](../vllm-rtx3090-nemochonk/experts/bridge.cu)); in prompt chunks, each GPU streams only its own cold
  experts, so the PCIe copies are split between the two links. Each GPU adds its own experts' outputs (prompt chunks in
  FP32), and an all-reduce sums them. Nothing is computed twice, and the RAM holds each cold expert once.
- **The token embedding in RAM** ([`agx_ampere.py`](../agx_ai/vllm/nemochonk/agx_ampere.py)): each GPU keeps the rows of
  its half of the vocabulary (0.75 GiB), and an all-reduce sums the halves, as in vLLM's `VocabParallelEmbedding`.
- **The drafts from the most frequent tokens** ([`agx_draft.py`](../agx_ai/vllm/nemochonk/agx_draft.py)): the lm_head is
  split by vocabulary, so each GPU computes the logits of the drafted tokens in its half (padded to the same number), and
  an all-gather joins them.
- **No `expandable_segments`**: vLLM's custom all-reduce cannot share such buffers (`'invalid argument'` at the capture of
  the CUDA graphs), as in [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md).

The int8 conversion converts the same 113 layers as on one GPU (1.74 GiB less VRAM per GPU).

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

### Quality

Prompt log-probabilities (the top 20 of each of 1641 tokens of Python code, Markdown, Finnish and LaTeX, 256-token prompt
chunks so that the whole vocabulary's logits fit) against the exact reference with TP 2 (`NEMOCHONK_REFERENCE=1`: BF16
dense layers, the token embedding on the GPU, the experts dequantized on the GPU in FP32, eager mode):

| Variant | Code | Markdown | Finnish | LaTeX |
|---|---|---|---|---|
| **Default** (80 per block, int8) | KLD 0.0047, top token 3.0 % changed | 0.0045, 3.5 % | 0.0007, 0.0 % | 0.0005, 0.0 % |
| BF16 dense layers (`NEMOCHONK_INT8=0`, 48 per block) | 0.0042, 1.8 % | 0.0050, 2.7 % | 0.0010, 0.9 % | 0.0006, 1.1 % |
| Prompts without the CPU's share (`NEMOCHONK_CPU_PREFILL=0`, 80 per block) | 0.0048, 3.2 % | 0.0047, 3.6 % | 0.0006, 1.4 % | 0.0008, 0.5 % |
| The default against the one above (the noise floor) | 0.0034, 3.3 % | 0.0039, 2.9 % | 0.0015, 1.4 % | 0.0006, 0.5 % |

All variants are as far from the reference as two variants that differ only in rounding are from each other, so this is
the noise of BF16 at the uncertain positions of these texts, not an error of the split (an expert missing or counted
twice would change every position). The median position has a KLD of 0.0006; the 10 largest positions make up 22-35 %
of the mean. The RTX 3090's measurement (other texts, the whole vocabulary) was 0.0006-0.0017 with 1.1-3.0 % of the top
tokens changed.

## Memory

The memory of the containers (cgroup) at rest after a start, the default (1M tokens, 52 per block per GPU):

| | anon | shmem | Notes |
|---|---|---|---|
| Mistral 5 Nano | 55.5 GiB | 0.05 GiB | the cold experts 2 x 18.4 GiB pinned, the K/V of each GPU's process (~5 GB each for the 1105606 tokens of KV cache), the token embedding (2 x 0.75 GiB, pinned in exactly its size since the images' merge), four serving processes; the checkpoint's shards are memory-mapped only while loading (page cache); with 327680 tokens and 80 per block it was 42.9 GiB of anon and 2.0 GiB of shmem |
| Qwen3-VL-Embedding-2B | 8.0 GiB (anon + shmem) | | as in `../vllm-rtx-a4000-qwen4` |
| Qwen3-VL-Reranker-2B | 8.0 GiB (anon + shmem) | | |

~72 GiB in all (~61 GiB with 327680 tokens), against ~34 GiB of the default Qwen4 configuration with its n-gram table
on the SSD. Each expert per block more on each GPU would save 2 x 89 MiB of RAM; the VRAM limits that (above). The
limit of the container is 72 GiB (`mem_limit`; the page cache of the checkpoint while loading counts in it too, and is
reclaimed).

## Commands

```sh
uv run agx-ai start vllm-rtx-a4000-nemochonk
docker build -f vllm-rtx3090-nemochonk/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-nemochonk .
```

The weights (59 GiB) are downloaded once into the Hugging Face cache:
`hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6`.
The loading reads them from the ZFS dataset of the home directory (~30 s for the experts with a warm ARC, 80-95 s cold).

Requests take `reasoning_effort` (`low`, the default, `high` or `max`); the model card recommends `temperature=1.0`,
`top_p=1.0` and `min_p=0.005`. `.env` selects the VL servers (`COMPOSE_PROFILES=embedding`); `NEMOCHONK_HOT` (experts
per block per GPU) and `NEMOCHONK_ARGS` (extra arguments of `vllm serve`) can be set in the environment of
`docker compose`. The other environment variables are those of
[`../vllm-rtx3090-nemochonk`](../vllm-rtx3090-nemochonk/README.md#commands).
