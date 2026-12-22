# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-22. The measurements behind it are in the [changelog](changelog.md).

## Qwen4-35B-A3B

- Submit the drafted report of Triton kernels and buffers over 4 GiB
  ([`01-triton-4gb-buffers.md`](../vllm-intel/bug-reports/01-triton-4gb-buffers.md), with a standalone reproducer) to
  intel/intel-xpu-backend-for-triton (not submitted yet).
- `embedding_on_ssd` in the 262k config with its 14 GiB of experts (0.95 GiB less memory; with 15 GiB the speed was the
  same, [changelog](changelog.md#the-ssd-config-the-embeddings-memory-for-experts-2026-12-22)).
- Experts on the SSD ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml),
  [changelog](changelog.md#experts-on-the-ssd-2026-12-11)):
  - Reading ahead while decoding into staging slots, which only a hit commits, for the SSD config: with 7 GiB a
    step waits 28 % of its time for the SSD (41 of ~150 ms), against 6.7 % with the 11 GiB of the 512k config, where it
    is not worth it ([changelog](changelog.md#the-token-embedding-on-the-ssd-2026-12-21)). The
    prediction (the next layer's router on this layer's input) used only 29-50 % of its experts in 2026-12-11.
  - Under memory pressure (another program holding 14 GiB), chat fell from 10.5 to 6.4 t/s: why, and whether a 2 GiB
    cache does better there (the default is now 7 GiB; 6 GiB was 20-25 % faster than 4 on the idle laptop). Needs the desktop
    starved of RAM on purpose: run it when the laptop is not in use.
- **The laptop reads wrong bits from its RAM, the likely cause of the crashes while decoding**
  ([changelog](changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22)): reseat the two memory modules, then test
  each one alone, in both slots ([`ramcheck.c`](../agx_ai/benchmark/ramcheck.c) for hours, next to a running model), and replace the bad part.
  - Then a soak of several hours with the OpenCL C replacements of Triton's kernels (`VLLM_XPU_HC_COMBINE_OCL`,
    `VLLM_XPU_QSA_OPS`, `VLLM_XPU_OCL_GDN_FUSE_CONV_SPEC`, `VLLM_XPU_OCL_GDN_NORM`: together 3 % shorter steps), and
    turn them on if it does not crash. Until then they stay off, as a crash could not be explained.
  - Files written on this laptop may have wrong bits: compare the quantized checkpoints made on it with a new run.
- MTP for Gemma 4 with the v2 adapter (it hung with v1's batched command lists).
- Report the [miscompiled convolution](changelog.md#a-miscompiled-convolution) to Triton's Intel backend and vLLM, with
  [`test_ple_conv.py`](../vllm-intel/kernels/test_ple_conv.py) as the start of a reproducer.
- Decoding: host and GPU are roughly balanced ([changelog](changelog.md#the-decoding-steps-launches-in-c-2026-12-22)), so
  both need less work. On the host, Triton's remaining launches (16-20 % of its time) are the largest part; the OpenCL C
  replacements stay off until the RAM is fixed (above). PyTorch's own launches are cheap (84 fewer per step: within the
  noise).
- Move the qwen4 tag to a release once one has the model (the first one branched after 2026-12-04), and then merge
  the two images.
- 262144 tokens ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml), [changelog](changelog.md#262144-tokens-2026-12-20)), next steps:
  - With the NVFP4 cache ([changelog](changelog.md#nvfp4-kv-cache-2026-12-20)): its 1.22 GB saved went to the expert cache
    (13 -> 14 GiB; 15 GiB gave nothing more). More context instead: the model takes
    1048576 tokens, and the FP8 config's 3.62 GB hold 462119 in NVFP4 (e.g. 393216 with a 13 GiB expert cache).
  - The NVFP4 KV cache and the FP16 state measured apart (only together so far).
  - The SSD (7 GiB) and vision configs with 262144 tokens too (+1.4 GB of RAM each with NVFP4; not measured).
- Faster images (9.0 s for 1280x960; 8.3 s with i915 and without MTP): about half or more of it is the vision tower
  ([changelog](changelog.md#prompt-chunks-of-two-blocks-2026-12-16)).
- llama.cpp and OpenVINO on this laptop.

## Gemma 4 and Qwen3.6

- Gemma 4's MTP drafters with the result copies on the main queue, which fixed Qwen4's hangs and may fix theirs
  ([the GPU hangs](changelog.md#the-gpu-hangs-a-second-queue)), and whether the host waits in their prefill steps are
  still needed with it.
- Gemma 4 E2B gave the direction of a moving square in 3 of 3 videos the wrong way round (2026-12-22, `media_check`; the
  colours were right): check the order of its frames, also with the 26B-A4B.
- Qwen3.6's MTP, and its vision tower (`language-model-only` now; ~5 GB of RAM are left).
- Gemma 4 12B and 31B (dense; ~2-4 t/s expected from the memory bandwidth).

## All models

- llama.cpp and OpenVINO with the xe driver, for a fair comparison with vLLM.
- Several requests at once (`max-num-seqs: 1` now; the KV cache holds one full-length request).
- The NPU together with vLLM (OpenVINO only, see [`../openvino-l14`](../openvino-l14/README.md)).
