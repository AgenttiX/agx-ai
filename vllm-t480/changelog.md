# Changelog: vLLM on the ThinkPad T480

Major changes and their results. The earlier history (since 2026-11-30) is in the [README](README.md), section by
section with dates.

## 2026-12-20: an NVFP4 KV cache for Qwen4-35B-A3B, 262144 tokens

- [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml): the QSA layers' K/V in Qwen4's QAT NVFP4
  format, with new CUDA-core (prefill attention, store) and AVX2 (CPU decode attention) kernels in
  [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch), [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)
  and [`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp)
  ([README](README.md#nvfp4-kv-cache-2026-12-20)).
- 267185 KV tokens in 1.85 GB of pinned RAM (FP8: 144179 in 1.7 GB): 262144 tokens of context instead of 131072.
- Chat 15.4 t/s (FP8 15.3), 14.4 / 13.9 / 13.5 / 12.3 t/s after 6.4k / 32k / 100k / 255k tokens; prompts 128-129
  t/s up to 32k, 126.0 t/s at 100k (FP8 118.2), 109.9 t/s at 255k. Peak VRAM 1979 MiB as with FP8.
- Retrieval 39/44 at 9.4k tokens (as FP8), 38/44 at 61k; mean KLD 0.039 against FP8 (noise floor 0.013-0.019).
- Tested with the patched files mounted into the image of 2026-12-14; the image needs a rebuild.
