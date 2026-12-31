# TODO: vLLM on 2x RTX A4000

- **The custom all-reduce** (vLLM's one-shot all-reduce over peer-to-peer writes), possible since `iommu=pt`
  (2026-12-14, see [README.md](README.md#peer-to-peer-copies-between-the-gpus-2026-12-14)): +4 % in HyperQwen (chat,
  code context and edits) and +5-11 % for Gemma 4 with tensor parallelism, with the same answers. Not enabled yet:
  - HyperQwen (configuration 3): its launcher turns `expandable_segments` off with it, and the quick test already
    peaked at 15809 of 16376 MiB. Needs the stress test of [Commands](README.md#commands) (full-context prompt,
    concurrent prompts with embeddings, a video), probably with a smaller `KV_MEM`.
  - Stock vLLM: it cannot share the graph buffers of `expandable_segments:True` over CUDA IPC
    (`custom_all_reduce.cuh:166 'invalid argument'`), and the compose file sets that for all services. Without it,
    Qwen3.8-27B had 0.4 GiB less KV cache per GPU, Gemma 4 0.5 GiB more (with `gpu-memory-utilization` alone, before
    the explicit KV cache sizes). Would need the allocator setting per configuration.
- Full comparison of configuration 3 with the new image and peer-to-peer copies (`--repeat 2`, depths 6.4k, 32k and
  80k, the concurrency tests, PaperQA2), for new numbers in the summary table. The quick comparison of 2026-12-14 is in
  [changelog.md](changelog.md#vllm-v035-hyperqwen-5db33c8-and-peer-to-peer-2026-12-14).
- Configurations 1 and 2 have an explicit `kv-cache-memory-bytes`: with `gpu-memory-utilization` alone, vLLM 0.34-0.36
  leave ~1.5 GiB per GPU unused and too little KV cache for the context (checked again with 0.36 on 2026-12-31). Re-check with
  the next version whether the profiling path is fixed (then the KV cache could follow the free memory again).
- vLLM's FlashInfer all-reduce is not supported for 2 GPUs (`world_size=2`), and the symmetric-memory one not on sm_86, also
  in vLLM 0.36; re-check with newer versions.
- HyperQwen (configuration 3) is still on vLLM 0.34.0, as its newest commit is `5db33c8` (checked on 2026-12-31): update it with
  the `update-vllm` skill once its main branch moves.
