# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-12. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- VRAM for Qwen4-35B-A3B (README.md#3264-token-prefill-chunks-2026-12-12): 55 MiB are left with 3264-token chunks. More
  would go to chunks of 4352 tokens (~85 MiB more): the QSA top-k buffer (25.5 MiB at 3264 tokens; the QSA layers'
  queries in sub-chunks), the routers in int8 or int4 (40 -> 20 / 11 MiB, with a quality check).
- The full benchmark (`--depth 6400 32000 100000`) of the 3264-token chunks on a new server: the long run of 2026-12-12
  (side streams off) was slower than the short A/B tests of the same day.
- Undervolt the GPU with a clock offset ([instructions](gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
- The long contexts (32k-129.5k tokens) of Qwen4-35B-A3B at fan level 7.
- Trip points between 72 and 85 °C with the faster fan.
