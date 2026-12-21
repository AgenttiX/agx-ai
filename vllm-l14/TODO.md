# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-21. The measurements behind it are in the [changelog](changelog.md).

## Qwen4-35B-A3B

- Submit the drafted report of Triton kernels and buffers over 4 GiB
  ([`01-triton-4gb-buffers.md`](../vllm-intel/bug-reports/01-triton-4gb-buffers.md), with a standalone reproducer) to
  intel/intel-xpu-backend-for-triton (not submitted yet).
- **Push main**, so that the qwen4 image is rebuilt with `disk_embedding.py` (`embedding_on_ssd` in the 512k and 1M
  configs; the published image of 2026-12-21 ignores the key and holds the embedding in memory).
- `embedding_on_ssd` in the 262k and SSD configs too (0.95 GiB less memory; not measured there).
- Experts on the SSD ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml),
  [changelog](changelog.md#experts-on-the-ssd-2026-12-11)):
  - Reading ahead while decoding into staging slots, which only a hit commits, for the SSD config: with its 6 GiB a
    step waits 30 % of its time for the SSD (45.8 of 154 ms, 59 experts missing), against 6.7 % with the 11 GiB of the
    512k config, where it is not worth it ([changelog](changelog.md#the-token-embedding-on-the-ssd-2026-12-21)). The
    prediction (the next layer's router on this layer's input) used only 29-50 % of its experts in 2026-12-11.
  - Under memory pressure (another program holding 14 GiB), chat fell from 10.5 to 6.4 t/s: why, and whether a 2 GiB
    cache does better there (the default is now 6 GiB: 20-25 % faster than 4 on the idle laptop). Needs the desktop
    starved of RAM on purpose: run it when the laptop is not in use.
- The rare crash while decoding (a gather's device assertion or a segfault in the Level Zero adapter: 3 in 13 benchmarks
  with the OpenCL C replacements of Triton's kernels, and once in the chats with them off, without a saved log;
  [2026-12-16](changelog.md#the-crash-not-reproduced-2026-12-16)). The sampler no longer sorts the vocabulary, where it most
  likely died: run seeded chats unattended for ~10 h with the defaults, and then with `VLLM_XPU_HC_COMBINE_OCL`,
  `VLLM_XPU_QSA_OPS` and `VLLM_XPU_OCL_GDN_FUSE_CONV_SPEC` (together 1-3 %, off until then). Also again when a base
  image has `intel-cmplr-lib-ur` 2026.2 or newer (with a newer PyTorch), which fixes a double release of events.
- The sampler without the sort (`xpu_sampler.py`) in the latest image too (Gemma 4, Qwen3.6): v0.35.0's sampling code
  differs, so it needs its own hunks in `vllm-intel.patch`.
- Prompt chunks of two blocks (2176) for Qwen3.6 (2048 now, not tested; check the block size in the log).
- Report the [miscompiled convolution](changelog.md#a-miscompiled-convolution) to Triton's Intel backend and vLLM, with
  [`test_ple_conv.py`](../vllm-intel/kernels/test_ple_conv.py) as the start of a reproducer.
- Decoding is limited by the host's time per kernel (~1850 kernels per step,
  [changelog](changelog.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)): fewer launches, above all Triton's. The OpenCL C
  replacements so far gave 0-3 % each and stay off because of the crash above. PyTorch's own launches are cheap (84 fewer
  per step: within the noise).
- The in-RAM config's GPU time per step without the profiler (fdinfo), to see how far its decoding is from the GPU's
  limit.
- Move the qwen4 tag to a release once one has the model (the first one branched after 2026-12-04), and then merge
  the two images.
- 262144 tokens ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml), [changelog](changelog.md#262144-tokens-2026-12-20)), next steps:
  - With the NVFP4 cache ([changelog](changelog.md#nvfp4-kv-cache-2026-12-20)): its 1.22 GB saved went to the expert cache
    (13 -> 14 GiB). A 15 GiB cache with `kv-cache-memory-bytes` trimmed to ~1.05 times the context (~2.25 GB), if the
    RAM left available allows it (2.2-3.8 GB between starts of the same config), or more context: the model takes
    1048576 tokens, and the FP8 config's 3.62 GB hold 462119 in NVFP4 (e.g. 393216 with a 13 GiB expert cache).
  - Decoding in `qsa.cl` runs 2-6 work-groups (one per query row and KV head) over the 2048 selected tokens: a split
    of the selection over more work-groups (as upstream's split-K) for 1-3 rows, for all cache types (NVFP4 1.10 ms,
    FP8 1.41 ms per layer for one row).
  - The NVFP4 KV cache and the FP16 state measured apart (only together so far).
  - The SSD (6 GiB) and vision configs with 262144 tokens too (+1.4 GB of RAM each with NVFP4; not measured).
- Faster images (9.0 s for 1280x960; 8.3 s with i915 and without MTP): about half or more of it is the vision tower
  ([changelog](changelog.md#prompt-chunks-of-two-blocks-2026-12-16)).
- llama.cpp and OpenVINO on this laptop.

## Gemma 4 and Qwen3.6

- Gemma 4's MTP drafters with the result copies on the main queue, which fixed Qwen4's hangs and may fix theirs
  ([the GPU hangs](changelog.md#the-gpu-hangs-a-second-queue)), and whether the host waits in their prefill steps are
  still needed with it.
- Qwen3.6's MTP, and its vision tower (`language-model-only` now; ~5 GB of RAM are left).
- Gemma 4 12B and 31B (dense; ~2-4 t/s expected from the memory bandwidth).

## All models

- llama.cpp and OpenVINO with the xe driver, for a fair comparison with vLLM.
- Several requests at once (`max-num-seqs: 1` now; the KV cache holds one full-length request).
- The NPU together with vLLM (OpenVINO only, see [`../openvino-l14`](../openvino-l14/README.md)).
