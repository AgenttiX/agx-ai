# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-11. The measurements behind it are in the [README](README.md).

## Qwen4-35B-A3B

- Experts on the SSD ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml),
  [README](README.md#experts-on-the-ssd-2026-12-11)):
  - Why a 6 GiB cache was not faster than 4 GiB although it missed half as many experts (the GPU's reads of a larger
    shared allocation? Several smaller allocations by layer would tell).
  - Prompts in the middle of a conversation (141 vs. 188 t/s at 6.4k): read the first chunk's experts ahead too.
  - The ~40 host tasks per step: a step takes ~220 ms against ~130 ms in RAM, of which the reading is only 70-90 ms.
  - The token embedding (0.95 GiB in BF16) could also be read from the SSD by rows, like the PLE table.
  - The vision config with the experts on the SSD (not tried).
  - Under memory pressure (another program holding 14 GiB), chat fell from 10.5 to 6.4 t/s: why, and whether a 2 GiB
    cache does better there.
- Report the [miscompiled convolution](README.md#a-miscompiled-convolution) to Triton's Intel backend and vLLM, with
  [`test_ple_conv.py`](../vllm-intel/kernels/test_ple_conv.py) as the start of a reproducer.
- Fuse the small kernels of the hyper-connections (SiLU into the down projection's GEMV, the gated mean into the up
  projection's): ~160 launches less per step.
- Move the qwen4 tag to a release once one has the model (the first one branched after 2026-12-04), and then merge
  the two images.
- A longer context with the BF16 KV cache (~4-5 GB of RAM are left), or an FP8 KV cache with MTP. FP8 was not tested on the server
  since the move to upstream's XPU implementation (only `qsa.cl` in `test_qsa.py --fp8`).
- Why images take longer than with i915 and without MTP (9.9 against 8.3 s).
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
