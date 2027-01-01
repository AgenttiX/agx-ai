# TODO of the Muse Glimmer 1.5 configuration

In order of priority:

1. **Long prompts:** the global attention takes most of the time of prompts beyond ~400k tokens (1M tokens: see the README). The kernel
   reaches ~40 % of the tensor cores' speed. Ideas: more tokens per block, so that the conversion of K and V is shared by more
   rows; skipping tiles per head instead of per token (one of the 16 heads usually needs a tile); a part of the keys on the
   Radeon VII, whose memory is as fast as that of the RTX 3090.
2. **Returning conversations:** the prefix cache is only in the VRAM. Test `kv-offloading-size` (RAM) with the 4-bit pages, for agents
   whose context was replaced by another one: reading 1M tokens again takes half an hour.
3. **The drafter's KV cache** takes 273 MB per request while a prompt is read, as vLLM pads its 5 layers to 13. With 4 requests, that
   is a quarter of the cache.
4. **3 or 4 requests at once:** the drafter computes 48-64 tokens per step with the kernel for prompts, and the model 24-32 with one
   that needs two rounds of blocks. A variant of the decode kernel with fewer registers would make both faster.
5. **Quality:** compare the log-probabilities with those of BF16 activations (`MUSE_ACT=a16`) and with the checkpoints that others
   quantized from BF16 (e.g. guilhermedemelocabral's W4, 1.6 GiB larger, without 1M tokens of context).
6. **llama.cpp** with Meta's GGUF on this computer, for comparison. Its support for the 4-bit cache only in the global layers was
   not merged on 2026-12-23.
7. Update vLLM when a release has the model. v0.36.0 does not (checked on 2027-01-01): it was branched on 2026-12-15, and version 1.5 came
   to `main` on 2026-12-21 ([#75696](https://github.com/vllm-project/vllm/pull/75696)), so the preview image in use is newer than the release
   ([#77942](https://github.com/vllm-project/vllm/issues/77942)). On `main` the model has moved out of `model_executor/models`, which the plugin
   has to follow.
