# The Radeon VII's expert worker of Mistral 5 Nano

The worker ([`worker.hip`](worker.hip)) keeps the next experts of each MoE block after the RTX 3090's
(`RVII_HOT`, the same as `NEMOCHONK_HOT`) in the Radeon VII's VRAM, by the same ranking
([`../experts/rankings.json`](../experts/rankings.json)), as many as fit (`RVII_PER_BLOCK`, default: the free VRAM minus
400 MiB; 172 per block on the whole card, 15.5 GiB). [`rvii_prepare.py`](../../agx_ai/vllm/nemochonk/rvii_prepare.py)
writes where they are in the checkpoint, and the worker copies them from the memory-mapped shards (no copy on disk;
10 s for 4988 experts from the page cache).

The CPU expert server of vLLM ([`../experts/server.cpp`](../experts/server.cpp)) sends it, for each decode step, the jobs
of the experts that it has (up to 4 tokens each) over the segment of [`../experts/rvii.h`](../experts/rvii.h)
(`/dev/shm/nemochonk-rvii`, `ipc: host`), as many as it computes while the CPU computes the others, and computes them
itself if the worker does not answer within 50 ms or its heartbeat stops. The worker writes the time of each answer
(`done_ns`), from which the server measures its latency for the split (protocol version 2: the worker and the vLLM
image have to be from the same version, or the server does not use the worker).

Kernels: `k_w1` (32 rows per workgroup, all loads of a thread issued first, the activation), `k_w2` (64 rows and 512
neurons per workgroup, the words whose 8 neurons are all zero for the job's tokens skipped and not read), and `k_sum`
(gfx906 has no float atomics in global memory; with the CAS loops of `atomicAdd`, `k_w2` was twice as slow). The
products are FP16 dot products (`v_dot2_f32_f16`, sums in FP32): a table of the 256 bytes as FP16 pairs in LDS turns a
word of 8 weights into 4 pairs (the E2M1 values are exact in FP16), and the activations are rounded to FP16 in LDS
(error 3e-4 against a float64 reference, 1.5e-7 with FP32).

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
