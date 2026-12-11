# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-11. The measurements behind it are in the [README](README.md).

## Qwen4-35B-A3B

- Upstream's own XPU implementation of the model (`models/qwen4_exp/xpu`, vLLM's pull request 71939, in the qwen4 tag
  since the nightly of 2026-12-10). The image runs the patched ROCm implementation with this repository's kernels
  instead; `AGX_QWEN4_XPU_NATIVE=1` selects upstream's. Its `Qwen4ExpPLEDiskOffloadEmbedding` may replace
  [`ple_table.py`](../agx_ai/vllm/intel/ple_table.py).
- Move the qwen4 tag to a release once one has the model (the first one branched after 2026-12-04), and then merge
  the two images.
- A longer context with the BF16 KV cache (~4-5 GB of RAM are left), or an FP8 KV cache with MTP.
- Why images take longer than with i915 and without MTP (10.4 against 8.3 s).
- llama.cpp and OpenVINO on this laptop.

## Gemma 4 and Qwen3.6

- Gemma 4's MTP drafters with the result copies on the main queue, which fixed Qwen4's hangs and may fix theirs
  ([the GPU hangs](README.md#the-gpu-hangs-a-second-queue)), and whether the host waits in their prefill steps are
  still needed with it.
- Qwen3.6's MTP, and its vision tower (`language-model-only` now; ~5 GB of RAM are left).
- Gemma 4 12B and 31B (dense; ~2-4 t/s expected from the memory bandwidth).

## All models

- llama.cpp and OpenVINO with the xe driver, for a fair comparison with vLLM.
- Several requests at once (`max-num-seqs: 1` now; the KV cache holds one full-length request).
- The NPU together with vLLM (OpenVINO only, see [`../openvino-l14`](../openvino-l14/README.md)).
