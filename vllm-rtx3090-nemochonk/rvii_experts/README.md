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
itself if the worker does not answer within 50 ms or its heartbeat stops.

Kernels (FP32 from the dequantized weights, error 1e-7 against a float64 reference): `k_w1` (32 rows per workgroup,
the activation), `k_w2` (64 rows and 512 neurons per workgroup, the words whose neurons are all zero skipped), and
`k_sum` (gfx906 has no float atomics in global memory; with the CAS loops of `atomicAdd`, `k_w2` was twice as slow).

| Request (random experts and tokens, `rvii_bench.py`) | Time |
|---|---|
| 1 token x 10 experts | 173 µs |
| 4 tokens x 10 experts (37 jobs) | 486 µs |
| 16 tokens x 3 experts (43 jobs) | 637 µs |

A plain read of 10 experts takes 42 µs on this card, so the kernels are 2-3 times slower than its bandwidth (TODO).

```sh
docker exec nemochonk-rvii-experts python /opt/nemochonk-rvii/rvii_bench.py --checkpoint <snapshot>  # vLLM stopped
```
