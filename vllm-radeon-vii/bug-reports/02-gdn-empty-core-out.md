# `GFX906_GDN_EMPTY_CORE_OUT` changes the output of Qwen3.8-27B

## Summary

The gfx906 shortcut in `GatedDeltaNetAttention` (`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, around
line 1200) allocates `core_attn_out` with `torch.empty` instead of `torch.zeros` in pure decode steps without
speculative decoding, on the assumption that `fused_recurrent_gated_delta_rule_packed_decode` writes every row. It is on
by default. With it, Qwen3.8-27B (GPTQ int4, 48 Gated DeltaNet layers, no speculative decoding in the quality test)
answers differently from vLLM v0.30.0:

| `GFX906_GDN_EMPTY_CORE_OUT` | Retrieval test (44 questions at 8k tokens) | Mean KLD of the top-20 log-probabilities vs v0.30.0 |
|---|---|---|
| 1 (default) | 35/44 | 0.073 |
| 0 | 41/44 (as v0.30.0; all 44 answers identical to v0.30.0's) | 0.0006 |

The test is `agx_ai/benchmark/quality_http.py --tests retrieval --depth 8000 --logprobs 20` of the repository
[AgenttiX/agx-ai](https://github.com/AgenttiX/agx-ai). A KLD of 0.0003-0.004 is the noise between builds; 0.073 is
two orders of magnitude more.

The only difference between the two rows of the table is the environment variable, in the same image and
configuration, with Qwen3.8-27B as in [`../config-qwen3.8-27b.yaml`](../config-qwen3.8-27b.yaml).

## Cause (not found)

The comment of the shortcut says that every row is written by `fused_recurrent_gated_delta_rule_packed_decode` on
this path, but the A/B above says that something reads memory that the kernel did not write. We did not find which
rows; a hypothesis is the padded rows of CUDA graphs (`num_tokens` > `num_decodes` when a batch is padded to a capture
size). The shortcut saves ~3 µs per layer and step.

## Workaround

`ENV GFX906_GDN_EMPTY_CORE_OUT=0` in [`../Dockerfile`](../Dockerfile).

## Suggested fix

Default to the zero fill, or check (e.g. with a NaN-filled buffer in a debug mode) that the kernel writes every row,
including the padding of CUDA graphs, before enabling `torch.empty`.
