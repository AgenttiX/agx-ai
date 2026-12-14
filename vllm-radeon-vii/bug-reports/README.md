# Bug reports for KIntegrated/vllm-gfx906-mobydick

Drafts of issues for [KIntegrated/vllm-gfx906-mobydick](https://github.com/KIntegrated/vllm-gfx906-mobydick), found
while moving [`..`](..) to vLLM v0.33.0 (2026-12-12 to 2026-12-14). They have not been submitted yet.

| Report | Effect | Workaround in this repository |
|---|---|---|
| [`01-expandable-segments-corruption.md`](01-expandable-segments-corruption.md) | Corrupted weights (NaN answers) and broken MTP drafts with `expandable_segments` | [`../vllm-gfx906.patch`](../vllm-gfx906.patch): no `max_split_size_mb` during the load and the profile, `empty_cache()` a no-op on gfx906 |
| [`02-gdn-empty-core-out.md`](02-gdn-empty-core-out.md) | Changed answers of Qwen3.8-27B (mean KLD 0.073) | `GFX906_GDN_EMPTY_CORE_OUT=0` |
| [`03-sort-free-small-k.md`](03-sort-free-small-k.md) | Generation up to 33 % slower with top-k sampling; a crash on an empty batch | `VLLM_GFX906_SORT_FREE_SMALL_K=0`, and an early return in the patch |
| [`04-exllama-8bit-fp16-overflow.md`](04-exllama-8bit-fp16-overflow.md) | NaN embeddings with 8-bit GPTQ weights | [`../vllm-gfx906.patch`](../vllm-gfx906.patch): [`../agx_gfx906/gemv.hip`](../agx_gfx906/gemv.hip): an FP32-summing GEMV for 1-5 rows, dequantization + `torch.matmul` for more |

Common environment of all reports:

| | |
|---|---|
| vLLM | v0.33.0 of the fork, commit `fd7fa5063e002b27c2b289942052aeac21214135`, built by [`../../vllm-gfx906/Dockerfile`](../../vllm-gfx906/Dockerfile) |
| PyTorch | 2.13.0 for gfx906 (`mixa3607/pytorch-gfx906`), HIP 7.14.60850 |
| Triton | 3.8.0 (commit `c01b6774`) |
| GPU | AMD Radeon VII (gfx906, 16 GB HBM2) |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic |
| Models | Qwen3.8-27B (GPTQ int4), Gemma 4 26B-A4B QAT (int4, MTP drafter), Qwen3-Embedding-4B (GPTQ int8) |
