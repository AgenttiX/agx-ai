# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-31. The measurements behind it are in the [changelog](changelog.md).

## Qwen4-35B-A3B

- Submit the drafted report of Triton kernels and buffers over 4 GiB
  ([`01-triton-4gb-buffers.md`](../vllm-intel/bug-reports/01-triton-4gb-buffers.md), with a standalone reproducer) to
  intel/intel-xpu-backend-for-triton (not submitted yet).
- Experts on the SSD ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml),
  [changelog](changelog.md#experts-on-the-ssd-2026-12-11)):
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

- The number of drafted tokens by the acceptance of the latest steps is enabled except in the 26B-A4B and two Qwen4 configs
  ([changelog](changelog.md#the-number-of-drafted-tokens-by-the-acceptance-2026-12-31)). Next steps for it:
  - Qwen4 with more than 3: split the products of `dense.cl` into parts of at most 4 rows
    ([`xpu_dense.py`](../agx_ai/vllm/intel/xpu_dense.py) sends 5 and more rows to oneDNN's slow product, ~160 ms more per step).
    Qwen3.6 gained 12-27 % in edits with up to 4. Then measure 2-4 again, also in the SSD and 1M configs.
  - A cost per number of drafted tokens instead of one for all: the 4th costs about twice as much as the 3rd with E2B and E4B.
  - vLLM's `enable_adaptive_verification` cannot run here: its cost curve needs CUDA graphs (with `enforce-eager` it fails at
    the start), and it still drafts every token.
- Gemma 4 12B and 31B (dense; ~2-4 t/s expected from the memory bandwidth).

## All models

- llama.cpp and OpenVINO with the xe driver, for a fair comparison with vLLM.
- Several requests at once (`max-num-seqs: 1` now; the KV cache holds one full-length request).
- The NPU together with vLLM (OpenVINO only, see [`../openvino-l14`](../openvino-l14/README.md)).
