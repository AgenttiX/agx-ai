# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-12. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- VRAM for Qwen4-35B-A3B (README.md#decode-kernels-2026-12-12): 15-17 MiB are left with 3264-token chunks and 48 MiB of
  KV page copies (64 ran out of memory). Candidates: the QSA top-k buffer (25.5 MiB at 3264 tokens; the QSA layers'
  queries in sub-chunks), the routers in int8 (40 -> 20 MiB, with a quality check), the RoPE table in RAM for prefill
  only (its decode kernel read it over PCIe at 89 instead of 4 µs per call).
- Decode kernels (README.md#decode-kernels-2026-12-12, each ~0.5-1 % of a step): the QSA indexer's ~25 small PyTorch ops
  per layer (vLLM's fused `qsa_prepare` with an FP8 writer for sm_61), a faster `topkGating`, the routers on a GEMV
  that sums like cuBLAS (the CUDA-core GEMV changed some expert choices).
- The full benchmark (`--depth 6400 32000 100000`) of the configuration of 2026-12-12 once the image is built.
- Undervolt the GPU with a clock offset ([instructions](gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
- The long contexts (32k-129.5k tokens) of Qwen4-35B-A3B at fan level 7.
- Trip points between 72 and 85 °C with the faster fan.
