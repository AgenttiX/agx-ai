# The Radeon VII's expert worker of Mistral 5 Nano

The worker ([`worker.hip`](worker.hip)) keeps the next experts of each MoE block after the RTX 3090's
(`RVII_HOT`, the same as `NEMOCHONK_HOT`) in the Radeon VII's VRAM, by the same ranking
([`../experts/rankings.json`](../experts/rankings.json)), as many as fit (`RVII_PER_BLOCK`, default: the free VRAM minus
400 MiB; 172 per block on the whole card, 15.5 GiB). [`rvii_prepare.py`](../../agx_ai/vllm/nemochonk/rvii_prepare.py)
writes where they are in the checkpoint, and the worker copies them from the memory-mapped shards (no copy on disk;
3 s for 3828 experts from the page cache). Later, the vLLM container replaces them by those that the conversation uses
([`../README.md`](../README.md#experts-that-follow-the-conversation-2026-12-19)): the worker connects to the vLLM
process, which shares the memory of its experts, and a thread copies the new ones from there (16 in ~10 ms) while the worker
serves.

The CPU expert server of vLLM ([`../experts/server.cpp`](../experts/server.cpp)) sends it, for each decode step, the jobs
of the experts that it has (up to 4 tokens each) over the segment of [`../experts/rvii.h`](../experts/rvii.h)
(`/dev/shm/nemochonk-rvii`, `ipc: host`), as many as it computes while the CPU computes the others, and computes them
itself if the worker does not answer within 50 ms or its heartbeat stops. The worker writes the time of each answer
(`done_ns`), from which the server measures its latency for the split (protocol version 3: the worker and the vLLM
image have to be from the same version, or the server does not use the worker).

Kernels: `k_w1` (16 rows per workgroup, all loads of a thread issued first, the activation; FP16 dot products,
`v_dot2_f32_f16`, with a table of the 256 bytes as FP16 pairs in LDS), `k_w2` (256 neurons per workgroup, w2 with one row
per neuron as in the RAM, only the rows of the nonzero neurons read, FP32), and `k_sum` (gfx906 has no float atomics in
global memory; with the CAS loops of `atomicAdd`, `k_w2` was twice as slow). Error 2.8e-4 against a float64 reference.

With 400 requests recorded from the served model (6.1 jobs on average, 2026-12-19), a request takes 57 + 8.4 µs per job,
against 48 + 8.4 µs with w2 in the checkpoint's layout before. The layout of the RAM is kept anyway: the replaced experts
need no conversion, and the requests mostly run while the RTX 3090 has other work. With random inputs, where only half of the
neurons are zero, the new `k_w2` is clearly slower (4 tokens x 10 experts 509 instead of 324 µs, before the last tuning), so
`rvii_bench.py` is no measure for it. The kernels before:

| Request (random experts and tokens, `rvii_bench.py`, 2026-12-18) | FP32 FMAs | FP16 dot products |
|---|---|---|
| 1 token x 10 experts | 173 µs | 141 µs |
| 4 tokens x 10 experts (37 jobs) | 486 µs | 363 µs |
| 4 tokens x 3 experts (11 jobs) | 195 µs | 155 µs |
| 16 tokens x 3 experts (43 jobs) | 1209 µs | 929 µs |

The table lookups were first inside the loop over the tokens (157 / 835 µs for the first two rows, slower than FP32
for 4 tokens): a word has to be decoded once for all tokens. Not kept: 64 or 128 rows per `k_w1` workgroup (FP32, 1 token x 10
experts: 88 and 170 µs instead of 61 µs, by the worker's own timing), and `w2` transposed to the CPU's layout with
one output per thread and whole zero neurons skipped (187 µs for `k_w2` of 1 x 10 against 90 µs). A plain read of 10
experts takes 42 µs on this card, and ~40 µs of a request are fixed (launches, the doorbell), so the kernels are still
~2 times slower than the bandwidth (TODO).

```sh
docker exec nemochonk-rvii-experts python /opt/nemochonk-rvii/rvii_bench.py --checkpoint <snapshot>  # vLLM stopped
```
