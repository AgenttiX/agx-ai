# TODO

- Gemma 4's starts on v0.33.0 log one `expandable_segments: memory mapping failed` (the KV offloading's buffers at the
  limit of the GPU), after which PyTorch releases cached memory itself, the operation that corrupted memory in problems
  1 and 3. All 6 such starts were right; lower `kv-cache-memory-bytes` by ~50 MB if a bad start shows up.
- Qwen3.8 now peaks at 16111-16125 of 16368 MiB, as `empty_cache()` is disabled: release the profile run's memory in a
  safe way (e.g. a smaller profile batch) if a longer context is wanted.
- Submit the drafts of [`bug-reports/`](bug-reports) to KIntegrated/vllm-gfx906-mobydick: the corruption of memory by releasing `expandable_segments` memory
  (`max_split_size_mb` and `empty_cache()`), the uninitialized Gated DeltaNet output (`GFX906_GDN_EMPTY_CORE_OUT`), the
  slow sort-free top-k (`VLLM_GFX906_SORT_FREE_SMALL_K`) and the fp16 overflow of exllama's 8-bit kernel.
- Phai-A1 (`config-phai-a1-35b-1m-262k.yaml`) was not tested on v0.33.0: its checkpoint
  (`/models/Phai-A1-35B-1M-W4A16-mtp`, built in ../vllm-rtx3090) is no longer on agx-z2e. Its int8 dense layers now take
  the dequantize + `torch.matmul` path at every decode step (160-490 us per layer instead of exllama's 20-40 us at 1-3
  tokens): before using it again, give the 8-bit weights a GEMV with fp32 sums for a few tokens (as `agx_gemv4` of
  agx_gfx906/gemv.hip for int4), or exllama's q-kernel for decode if its fp16 sums do not overflow with this model.
