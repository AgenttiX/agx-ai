# TODO

- Test Gemma 4 on vLLM v0.36.0 when its checkpoint is rebuilt: the start, the VRAM peak, the MTP acceptance, the KV offloading with the V2 model
  runner, and an image with the CPU vision tower, which now normalizes the pixels itself. If it fails: the image `v0.33` with
  `VLLM_USE_V2_MODEL_RUNNER=0`.
- Gemma 4's starts on v0.33.0 log one `expandable_segments: memory mapping failed` (the KV offloading's buffers at the
  limit of the GPU), after which PyTorch releases cached memory itself, the operation that corrupted memory in problems
  1 and 3. All 6 such starts were right; lower `kv-cache-memory-bytes` by ~50 MB if a bad start shows up.
- Qwen3.8 now peaks at 16246 of 16368 MiB (16111-16125 with v0.33.0), as `empty_cache()` is disabled: release the profile run's memory in a
  safe way (e.g. a smaller profile batch) if a longer context is wanted.
- Submit the drafts of [`bug-reports/`](bug-reports) to KIntegrated/vllm-gfx906-mobydick: the corruption of memory by releasing `expandable_segments` memory
  (`max_split_size_mb` and `empty_cache()`), the uninitialized Gated DeltaNet output (`GFX906_GDN_EMPTY_CORE_OUT`), the
  slow sort-free top-k (`VLLM_GFX906_SORT_FREE_SMALL_K`) and the fp16 overflow of exllama's 8-bit kernel.
- Phai-A1 (`config-phai-a1-35b-1m-262k.yaml`) was not tested on v0.33.0: its checkpoint
  (`/models/Phai-A1-35B-1M-W4A16-mtp`, built in ../vllm-rtx3090) is no longer on agx-z2e. Its int8 dense layers (groups
  of 128) now go through `gemv8_kernel` in decode (16-45 us per layer in the microbenchmark, exllama 25-74 us): measure
  its decode and quality against the v0.30.0 numbers when it is rebuilt. The GEMV needs N % 64 == 0 (and K % 32 == 0):
  an int8 layer of another width, e.g. an lm_head whose vocabulary is not a multiple of 64, falls back to dequantizing
  the whole matrix at every step, so check the shapes.
