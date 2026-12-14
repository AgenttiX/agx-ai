# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-14. The measurements behind it are in the [README](README.md).

## Qwen4-35B-A3B

- Experts on the SSD ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml),
  [README](README.md#experts-on-the-ssd-2026-12-11)):
  - Prompts in the middle of a conversation (141 vs. 188 t/s at 6.4k): read the first chunk's experts ahead too.
  - Reading ahead while decoding into staging slots, which only a hit commits: a step waits 21-41 ms for the SSD
    with 6 GiB, and the reads are near the SSD's speed for one layer at a time.
  - The token embedding (0.95 GiB in BF16) could also be read from the SSD by rows, like the PLE table.
  - The vision config with the experts on the SSD (not tried).
  - Under memory pressure (another program holding 14 GiB), chat fell from 10.5 to 6.4 t/s: why, and whether a 2 GiB
    cache does better there (the default is now 6 GiB: 20-25 % faster than 4 on the idle laptop).
- The crash with OpenCL C kernels in place of Triton's (a gather's device assertion, "index out of bounds", while
  decoding; [README](README.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)): `hc_combine_norm` 2 of 7 benchmarks,
  `qsa_ops.cl` with the fused conv1d of MTP steps 1 of 6, the image's Triton kernels 0 of 10+; two busy CPU loops did
  not provoke it. All three are exact and off by default (`VLLM_XPU_HC_COMBINE_OCL=1`, `VLLM_XPU_QSA_OPS=1`,
  `VLLM_XPU_OCL_GDN_FUSE_CONV_SPEC=1`). Next: find which gather fails and where its index comes from (a debug
  build's `SYCL_UR_TRACE`, or `gdb` at the assertion with the step's kernel list; ~3-4 h), and whether a host wait
  every N launches (`VLLM_XPU_OCL_WAIT_EVERY_ALL`) avoids it and at what cost. Together they would give 1-3 %.
- Report the [miscompiled convolution](README.md#a-miscompiled-convolution) to Triton's Intel backend and vLLM, with
  [`test_ple_conv.py`](../vllm-intel/kernels/test_ple_conv.py) as the start of a reproducer.
- Decoding is limited by the host's time per kernel (~1850 kernels per step,
  [README](README.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)): fewer launches, above all Triton's. The OpenCL C
  replacements so far gave 0-3 % each and are blocked by the crash above. PyTorch's own launches are cheap (84 fewer
  per step: within the noise).
- The in-RAM config's GPU time per step without the profiler (fdinfo), to see how far its decoding is from the GPU's
  limit.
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
