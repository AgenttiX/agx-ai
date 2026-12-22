# The Radeon VII's expert worker of Mistral 5 Nano

The worker ([`worker.hip`](worker.hip)) keeps the next experts of each MoE block after the RTX 3090's
(`RVII_HOT`, the same as `NEMOCHONK_HOT`) in the Radeon VII's VRAM, by the same ranking
([`../../vllm-mistral5/experts/rankings.json`](../../vllm-mistral5/experts/rankings.json)), as many as fit (`RVII_PER_BLOCK`, default: the free VRAM minus
500 MiB; 171 per block on the whole card, 15.4 GiB). [`rvii_prepare.py`](../../agx_ai/vllm/nemochonk/rvii_prepare.py)
writes where they are in the checkpoint, and the worker copies them from the memory-mapped shards (no copy on disk;
3 s for 3828 experts from the page cache). Later, the vLLM container replaces them by those that the conversation uses
([`../README.md`](../README.md#experts-that-follow-the-conversation-2026-12-19)): the worker connects to the vLLM
process, which shares the memory of its experts, and a thread copies the new ones from there (16 in ~10 ms) while the worker
serves.

The CPU expert server of vLLM ([`../../vllm-mistral5/experts/server.cpp`](../../vllm-mistral5/experts/server.cpp)) sends it, for each decode step, the jobs
of the experts that it has (up to 4 tokens each) over the segment of [`../../vllm-mistral5/experts/rvii.h`](../../vllm-mistral5/experts/rvii.h)
(`/dev/shm/nemochonk-rvii`, `ipc: host`), as many as it computes while the CPU computes the others, and computes them
itself if the worker does not answer within 50 ms or its heartbeat stops. The worker writes the time of each answer
(`done_ns`), from which the server measures its latency for the split (protocol version 3: the worker and the vLLM
image have to be from the same version, or the server does not use the worker).

## The kernel (2026-12-20)

One launch of one kernel per request ([`kernels.hip`](kernels.hip)), from the worker's own HSA queues instead of the HIP
runtime. A workgroup computes 128 (below 8 (token, expert) pairs) or 256 of the 4096 neurons of one pair: its rows of w1,
the activation, and the rows of w2 of its nonzero neurons. Only 14 % of the neurons are nonzero with one request, 25 % with
four. It adds its part of y to 64-bit fixed-point sums (gfx906 has no float atomics in global memory), and the last
workgroup writes y and a flag, which the CPU polls, to the host's memory. Largest error 2.5e-4 against a float64 reference
(2.8e-4 before), 3.3e-4 against the old kernels.

500 requests each, recorded from the served model and replayed on the worker with the same experts
([`rvii_replay.py`](../../agx_ai/vllm/nemochonk/rvii_replay.py)), mean time from the request to the answer, two starts:

| Requests recorded from | Pair of embedding model and reranker | Three kernels (2026-12-19) | One kernel |
|---|---|---|---|
| one request (5.0 jobs) | idle | 96 µs (49 + 9.4 µs per job) | **45 µs** (25 + 4.0 µs per job) |
| four agents (21.2 jobs) | idle | 328 µs (87 + 11.4 µs per job) | **115 µs** (40 + 3.6 µs per job) |
| one request | working without a pause | 3560-3580 µs | **69-70 µs** |
| four agents | working without a pause | 4010-4170 µs | **223-247 µs** |

While the pair works, the old worker's time depended on the pipes (below) that its queues got at the start: 3.6 ms in every
start on this day, 0.4-1.0 ms on 2026-12-18. The new one was right in all of 62000 answers, half of them while the pair
worked, and changed its queue 2-65 times in them.

Steps on the way (same recordings, pair idle, one request / four agents, µs):

| Step | Mean |
|---|---|
| w1, w2 and the sum as three kernels, copies of x and y by the HIP runtime | 97 / 331 |
| One kernel, the request written into the VRAM by the CPU, one AQL packet, y and a flag written by the kernel | 56 / 159 |
| w2 with FP16 dot products of two neurons at a time | 54 / 152 |
| A thread has whole blocks of 32 inputs (16 bytes, one scale) instead of 3 single words; 192 threads | 52 / 139 |
| Sums over lanes with DPP instead of shuffles, w2's loads by a list of the nonzero neurons, the table read instead of computed | 47 / 123 |
| Half of w1's weights decoded with bit operations instead of the table in LDS, whose banks collide | 46 / 118 |

- **An empty kernel takes 11 µs** from writing the request to the flag, 13 µs with y; a plain read of w1 1.8-3.8 µs per
  expert, depending on the pattern (worst with strides of 4 KiB). So at most ~2 times as fast is left, mostly the chain of
  waits within a workgroup (~17 µs for a single job).
- **The packet needs the system's acquire scope** (~1 µs): the L2 cache sees neither the CPU's writes to the VRAM nor the
  copies of new experts. With the agent's scope, the kernel computed old requests. 400 swaps of experts, each directly
  before a request for the new one: all right.
- **The 4 compute pipes.** Each pipe launches from one of its queues at a time. With the pair working, queues on two of the
  pipes answered in 73 µs and on the other two in ~380 µs, also with the highest queue priority, and which pipe a queue gets
  depends on the order of their creation. The worker has one queue per pipe and leaves one whose requests wait
  (`choose_queue` in [`worker.hip`](worker.hip)). 16 queues instead of 4 gave rare waits of milliseconds.
- **Above 4G decoding** (or resizable BAR) has to be on in the firmware, so that the CPU sees the whole VRAM. Without it, the
  requests stay in the RAM (67 and 182 instead of 45 and 115 µs; `RVII_HOST_REQUESTS=1` tests that), and the log says so.
- Not faster: workgroups of 64 or 512 neurons, 2, 6 or 8 rows of w1 in flight, all weights by bit operations, the outputs
  added without first summing the two groups of threads. A job of several tokens is computed as several jobs of one
  (12 % more of them with one request, 24 % with four): a kernel for up to 2 tokens, used for all jobs, was slower.

With random inputs, half of the neurons are nonzero, so [`rvii_bench.py`](../../agx_ai/vllm/nemochonk/rvii_bench.py) tests
the exactness but is no measure of the speed. To compare kernels:

```sh
uv run python -m agx_ai.vllm.nemochonk.rvii_replay --help            # record, index, replay
docker exec nemochonk-rvii-experts python /opt/nemochonk-rvii/rvii_bench.py --checkpoint <snapshot>  # vLLM stopped
```

The replay needs write access to the worker's segment, so it runs in a container (docstring of the script). `RVII_STATS=n` logs the mean time every n requests.

## Prompt chunks (2026-12-20)

In prompts, the worker computes its experts of each block for up to 8192 tokens at once, over a segment of its own
([`../../vllm-mistral5/experts/rvii_prompt.h`](../../vllm-mistral5/experts/rvii_prompt.h)): the vLLM process writes the (token, expert) pairs in batches of one
expert and 16 tokens, the RTX 3090 copies the inputs there as FP16, and the worker writes the sums of the outputs. The
experts are not replaced meanwhile. The kernels are in [`prompt.h`](prompt.h), launched by the HIP runtime, as a block takes
5-27 ms.

Hundreds of tokens share an expert, so its weights are decoded once per 16 tokens and stay in the vector registers, while
the tokens' inputs, the same for all 64 threads of a wave, come from scalar registers: 73-77 % of the inner loops'
instructions are dot products, without LDS and barriers. The zero activations are not skipped, as nearly every neuron is
nonzero for one of 16 tokens.

1184 batches (a block of 8192 tokens, ~18000 pairs), random weights, best of 10:

| Step | Time |
|---|---|
| The inputs to the VRAM / next to each other by batches | 0.9 / 0.3 ms |
| w1 and the activation | 8.3 ms (13.5 ms with the batches in random order: those of an expert share its weights in the L2 cache) |
| w2 and the sums | 7.5 ms (9.3 ms if each of the 16 values in scalar registers is waited for alone, instead of 4 at a time) |
| The outputs to the host's memory | 2.8 ms |

Largest relative error of a token's output against float64: 2.2e-4. Right after experts were replaced, one block each: 1600 of 1600
right, half of them next to the working embedding pair. 103 MB of VRAM. `RVII_PROMPT=0` turns it off. `RVII_STATS`
logs the mean time per block every 100 blocks.

## Before (2026-12-18 and 2026-12-19)

Three kernels: `k_w1`, `k_w2` and `k_sum`, 57 + 8.4 µs per job with other recorded requests. What was learned then: FP16 dot
products (`v_dot2_f32_f16`) with a table of the 256 bytes as FP16 pairs in LDS were 20-25 % faster than FP32 FMAs, if a word
is decoded once for all tokens. 64 or 128 rows of w1 per workgroup were slower with those kernels. The layout of the RAM,
with w2 transposed, costs the kernels nothing to convert when experts are replaced.
