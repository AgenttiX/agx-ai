# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-11. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- Qwen4-35B-A3B: the n-gram rows with direct I/O and on their own thread (`VLLM_PLE_DIRECT_IO=1`, `ple_rows.py`), which made the
  T550's decode 5 % faster; in the image since 2026-12-11, not measured here.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
- The long contexts (32k-129.5k tokens) of Qwen4-35B-A3B at fan level 7.
- Trip points between 72 and 85 °C with the faster fan.
