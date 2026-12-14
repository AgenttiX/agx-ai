# Releasing `expandable_segments` memory corrupts other memory on gfx906 (NaN weights, broken MTP drafts)

## Summary

With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (needed to fit large models in 16 GB), every release of cached
memory back to the driver (`torch.cuda.empty_cache()`, or PyTorch's own release when an allocation fails) can corrupt
other tensors that live in the same segment. vLLM v0.33.0 triggers this in two ways on gfx906:

1. **`max_split_size_mb:20` during the model load and the profile run** (`_scoped_allocator_max_split` in
   `vllm/v1/worker/gpu_worker.py`). PyTorch then never splits a free block larger than
   20 MiB, so each weight that exllama repacks (`gptq_shuffle` into a new tensor) gets new memory instead of reusing
   the freed block. The allocator's cache grows by ~180 MB per layer of Qwen3.8-27B until the GPU is full, and PyTorch
   releases its cached memory to retry the allocation. From that layer on (layer 17), all quantized weights
   differ from v0.30.0's and their scales are NaN (checksums of all 1497 tensors after the load). The model answers
   NaN. Calling `torch.cuda.empty_cache()` after each layer, instead of hitting the limit, corrupted the same weights.
   v0.30.0 of the fork set the same limit during the load (v0.33.0 also during the profile run), but only v0.33.0
   corrupted the weights; we did not find what changed between them.
2. **`empty_cache()` during the startup** (after the profile run, the KV cache allocation and the CUDA graph capture).
   Gemma 4 26B-A4B with its MTP drafter (`num_speculative_tokens` > 1) accepted 0 % of the drafted tokens for the
   whole life of the server in 8 of 12 starts (chat 42 instead of 168 t/s), or died of a memory access fault in
   `index_copy_` of the reduced draft vocabulary. The other starts drafted, but with different tokens each time. The
   same configuration without `expandable_segments` drafted in 5 of 5 starts, always the same tokens.

## Cause

Not in the fork's own code: unmapping `hipMemMap` pages while other pages of the same virtual range are in use is
unsafe with ROCm 7.14 and this driver. An earlier, related finding on the same GPU (reproduced without vLLM, with
`hipMemCreate`/`hipMemMap` directly): when less than ~18 MiB of VRAM is free, pages mapped with `hipMemMap` are silently
replaced by zeros, while `hipMalloc` memory is not affected. See the
["First starts damaged the weights" section of the README](../README.md#first-starts-damaged-the-weights-2026-12-10). It may be worth a
ROCm issue too; it is reported here because the fork is where gfx906 users meet it.

## Workaround (in [`../vllm-gfx906.patch`](../vllm-gfx906.patch))

- No `max_split_size_mb` limit on gfx906 (`gpu_worker.py`). The limit keeps the profile's KV-cache estimate exact; with
  `kv-cache-memory-bytes` set, the estimate is not used anyway. The weights are then bit-identical to v0.30.0's.
- `torch.cuda.empty_cache()` (and `torch.cuda.memory.empty_cache`, `torch.accelerator.empty_cache`) is a no-op on
  gfx906 when `expandable_segments` is on. Gemma's drafter then drafted in 5 of 5 starts. The cost: the memory stays in
  PyTorch's cache (Qwen3.8-27B peaks ~440 MiB higher, 16111-16125 instead of 15685 of 16368 MiB with a 32k prompt;
  Gemma 4 unchanged).

## Suggested fix

On gfx906 with `expandable_segments`: skip the `max_split_size_mb` scope, and do not release cached memory
(`empty_cache()`); or allocate the weights before the KV cache with `hipMalloc` (without `expandable_segments`), if the
fragmentation allows.

## Steps to reproduce

1. Qwen3.8-27B GPTQ int4 (exllama) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and a `gpu-memory-utilization`
   that fills the 16 GB (e.g. [`../config-qwen3.8-27b.yaml`](../config-qwen3.8-27b.yaml)).
2. Any request: NaN logits, or compare the checksums of the weights after the load with those of v0.30.0.
3. For the drafter: [`../config-gemma-4-26b-a4b-qat.yaml`](../config-gemma-4-26b-a4b-qat.yaml) (MTP, `num_speculative_tokens: 3`),
   start the server several times and look at the acceptance rate in the log.
