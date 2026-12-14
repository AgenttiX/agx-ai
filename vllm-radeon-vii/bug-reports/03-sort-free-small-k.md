# The sort-free top-k (`VLLM_GFX906_SORT_FREE_SMALL_K`) is slower than vLLM's top-k, and fails on an empty batch

## Summary

`apply_top_k_top_p_sort_free` in `vllm/v1/sample/ops/topk_topp_sampler.py` (on by default for k <= 64 and fewer than 8
rows) has two problems on gfx906:

### 1. Slower generation with top-k sampling

Gemma 4 26B-A4B (default top-k 64) generated 33 % slower than on v0.30.0 (chat 115 instead of 166-173 t/s; 92-100
instead of 125-132 t/s at a depth of 32k tokens), and Qwen3.8-27B (top-k 20) 5-8 % slower. Only top-k was affected:

| Sampling (Gemma 4, 256 tokens) | v0.30.0 | v0.33.0, sort-free on | v0.33.0, sort-free off |
|---|---|---|---|
| greedy, temperature only, top-p only | 166-185 t/s | 166-185 t/s | 166-185 t/s |
| top-k 64 | 161-167 t/s | 109-118 t/s | 159-165 t/s |

The path calls `int(k.max())` twice per step (in `_can_use_sort_free_small_k` and in `apply_top_k_top_p_sort_free`),
each a host synchronization, and `torch.topk` over the whole vocabulary of 262k tokens. We did not profile which of
these costs the time; vLLM's Triton top-k (the path with the variable off) needs no host synchronization.

### 2. Crash on an empty batch

The rejection sampler of speculative decoding passes a batch with zero rows in a step without drafted tokens. Then
`k.max()` raises `RuntimeError: Expected reduction dim to be specified for input.numel() == 0.` and the engine dies at the
first request of Gemma 4 with MTP.

## Workaround

`ENV VLLM_GFX906_SORT_FREE_SMALL_K=0` in [`../Dockerfile`](../Dockerfile), and in
[`../vllm-gfx906.patch`](../vllm-gfx906.patch) an early return for `logits.shape[0] == 0 or k.numel() == 0`.

## Suggested fix

Return early on an empty batch, and default the variable to 0 (or decide on the device without `int(k.max())`, e.g.
pass the maximum k from the CPU-side sampling metadata, which vLLM already has).
