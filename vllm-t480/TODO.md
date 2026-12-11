# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-11. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- VRAM for Qwen4-35B-A3B (README.md#vram-for-larger-copies-of-the-kv-pages-2026-12-11): ~32 MiB that two side streams
  keep (`VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`, the Gated DeltaNet's `in_proj_ba`), the routers in int4 (40 -> 11 MiB,
  with a quality check), the QSA top-k buffer and the RoPE table (33 MiB). Each MiB goes to the prefill chunks or the copies
  of the KV pages, not to the context, which is in RAM.
- Undervolt the GPU with a clock offset ([instructions](gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
- The long contexts (32k-129.5k tokens) of Qwen4-35B-A3B at fan level 7.
- Trip points between 72 and 85 °C with the faster fan.
