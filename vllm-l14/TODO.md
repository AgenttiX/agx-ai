# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-13. The measurements behind it are in the [README](README.md).

## Qwen4-35B-A3B

- Experts on the SSD ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml),
  [README](README.md#experts-on-the-ssd-2026-12-11)):
  - 4 against 6 GiB, alternating, on an idle laptop: 6 GiB misses half as many experts and is not slower on the GPU,
    but the benchmarks of 2026-12-13 varied with the laptop's state as much as between the sizes
    ([README](README.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)). Then perhaps 6 GiB as the default. Now
    with thinkfan and the laptop idle (~40 min; the 6 GiB runs of 2026-12-13 afternoon are the reference).
  - Prompts in the middle of a conversation (141 vs. 188 t/s at 6.4k): read the first chunk's experts ahead too.
  - Reading ahead while decoding into staging slots, which only a hit commits: a step waits 21-41 ms for the SSD
    with 6 GiB, and the reads are near the SSD's speed for one layer at a time.
  - The token embedding (0.95 GiB in BF16) could also be read from the SSD by rows, like the PLE table.
  - The vision config with the experts on the SSD (not tried).
  - Under memory pressure (another program holding 14 GiB), chat fell from 10.5 to 6.4 t/s: why, and whether a 2 GiB
    cache does better there.
- The OpenCL C `hc_combine_norm` (`VLLM_XPU_HC_COMBINE_OCL=1`, off by default): it crashed the engine 2 of 2 times on
  the busy, hot laptop of 2026-12-13 morning, and ran 3 of 3 benchmarks without a crash on the idle laptop with thinkfan
  that evening (1-3 % faster in RAM, [README](README.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)). Try to
  reproduce the crash under CPU load (e.g. `stress-ng --cpu 2` next to the SSD config, ~30 min), then find the cause
  with `gdb` on all threads at the crash (~2 h), and a quality check of the kernel before turning it on.
- The conv1d update of the drafted tokens (Triton, 28 launches per step with MTP) fused into `gdn.cl`'s `-DSPEC`
  path, as it already is for plain decoding: needs vLLM's conv state layout for drafts (the window starts at the last
  accepted token), ~2-3 h with a test against `causal_conv1d_update`.
- Report the [miscompiled convolution](README.md#a-miscompiled-convolution) to Triton's Intel backend and vLLM, with
  [`test_ple_conv.py`](../vllm-intel/kernels/test_ple_conv.py) as the start of a reproducer.
- Decoding is limited by the host's time per kernel (~1850 kernels per step,
  [README](README.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)): fewer launches, above all Triton's (~240 per
  step left: `hc_combine_norm`, the conv1d update of the drafted tokens, the gated RMSNorm of the Gated DeltaNet
  layers, mrope and the QSA stores). An OpenCL C `hc_combine_norm` crashed the engine together with the fused
  projections (see above). Dropping the `torch.zeros` and the two `.contiguous()` copies before `gdn.cl` (84
  PyTorch launches per step) was within the noise (2026-12-13): PyTorch's own launches are cheap, Triton's are not.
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
