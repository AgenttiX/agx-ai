# TODO

- Pin the digest of `vllm-gfx906-base:v0.33.0` in `ARG BASE_IMAGE` of the Dockerfile once
  `../.github/workflows/deploy-docker-vllm-radeon-vii.yml` has published it (the run's summary shows it).
- Exllama's path for more than 50 tokens (prompt chunks) of the int4 GPTQ models multiplies the dequantized weights with
  `hipblasHgemm`, which sums in fp16 (relative error 1.3e-2 instead of 1e-3 in a test of 8-bit weights, README.md
  "vLLM v0.33.0"). Measure the quality of Qwen3.8 and Gemma 4 with fp32 sums there (e.g. the dequantization of the
  8-bit path and `torch.matmul`, or `hipblasGemmEx` with fp32 compute in exllama's kernel), and its prompt speed.
- Gemma 4's starts on v0.33.0 log one `expandable_segments: memory mapping failed` (the KV offloading's buffers at the
  limit of the GPU), after which PyTorch releases cached memory itself, the operation that corrupted memory in problems
  1 and 3. All 6 such starts were right; lower `kv-cache-memory-bytes` by ~50 MB if a bad start shows up.
- Qwen3.8 now peaks at 16111-16125 of 16368 MiB, as `empty_cache()` is disabled: release the profile run's memory in a
  safe way (e.g. a smaller profile batch) if a longer context is wanted.
- Report to KIntegrated/vllm-gfx906-mobydick: the corruption of memory by releasing `expandable_segments` memory
  (`max_split_size_mb` and `empty_cache()`), the uninitialized Gated DeltaNet output (`GFX906_GDN_EMPTY_CORE_OUT`), the
  slow sort-free top-k (`VLLM_GFX906_SORT_FREE_SMALL_K`) and the fp16 overflow of exllama's 8-bit kernel.
