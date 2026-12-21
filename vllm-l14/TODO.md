# TODO: vLLM on the ThinkPad L14 Gen 5

Open work for this configuration, as of 2026-12-21. The measurements behind it are in the [README](README.md).

## Qwen4-35B-A3B

- **1048576 tokens** need a KV cache of more than 4 GiB, which corrupts the model's activations
  ([README](README.md#1048576-tokens-a-kv-cache-above-4-gib-corrupts-the-model-2026-12-20)). Next: checksum the
  embedding and the hyper-connection mixer of layer 0 per step, 4.2 against 4.4 GB, and find the first kernel whose
  output differs; or allocate the cache as several tensors below 4 GiB each (vLLM's KV cache allocation).
  Until then, the default [`config-qwen4-35b-a3b-512k.yaml`](config-qwen4-35b-a3b-512k.yaml) has 524288 tokens.
- The 512k config with the GHCR image: its qwen4 tag does not have the NVFP4 kernels yet (the push of 2026-12-20
  failed; rerun `deploy-docker-vllm-intel-qwen4.yml`), so a pulled image would run upstream's Triton kernel
  (prompts 4.4 times as slow).
- Experts on the SSD ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml),
  [README](README.md#experts-on-the-ssd-2026-12-11)):
  - Reading ahead while decoding into staging slots, which only a hit commits: a step waits 21-41 ms for the SSD
    with 6 GiB, and the reads are near the SSD's speed for one layer at a time.
  - The token embedding (0.95 GiB in BF16) could also be read from the SSD by rows, like the PLE table.
  - The vision config with the experts on the SSD (not tried).
  - Under memory pressure (another program holding 14 GiB), chat fell from 10.5 to 6.4 t/s: why, and whether a 2 GiB
    cache does better there (the default is now 6 GiB: 20-25 % faster than 4 on the idle laptop).
- The rare crash while decoding (a gather's device assertion or a segfault in the Level Zero adapter: 3 in 13 benchmarks
  with the OpenCL C replacements of Triton's kernels, and once in the chats with them off, without a saved log;
  [2026-12-16](README.md#the-crash-not-reproduced-2026-12-16)). The sampler no longer sorts the vocabulary, where it most
  likely died: run seeded chats unattended for ~10 h with the defaults, and then with `VLLM_XPU_HC_COMBINE_OCL`,
  `VLLM_XPU_QSA_OPS` and `VLLM_XPU_OCL_GDN_FUSE_CONV_SPEC` (together 1-3 %, off until then). Also again when a base
  image has `intel-cmplr-lib-ur` 2026.2 or newer (with a newer PyTorch), which fixes a double release of events.
- The sampler without the sort (`xpu_sampler.py`) in the latest image too (Gemma 4, Qwen3.6): v0.35.0's sampling code
  differs, so it needs its own hunks in `vllm-intel.patch`.
- Prompt chunks of two blocks (2176) for Qwen3.6 (2048 now, not tested; check the block size in the log).
- Report the [miscompiled convolution](README.md#a-miscompiled-convolution) to Triton's Intel backend and vLLM, with
  [`test_ple_conv.py`](../vllm-intel/kernels/test_ple_conv.py) as the start of a reproducer.
- Decoding is limited by the host's time per kernel (~1850 kernels per step,
  [README](README.md#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)): fewer launches, above all Triton's. The OpenCL C
  replacements so far gave 0-3 % each and stay off because of the crash above. PyTorch's own launches are cheap (84 fewer
  per step: within the noise).
- The in-RAM config's GPU time per step without the profiler (fdinfo), to see how far its decoding is from the GPU's
  limit.
- Move the qwen4 tag to a release once one has the model (the first one branched after 2026-12-04), and then merge
  the two images.
- 262144 tokens ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml), [README](README.md#262144-tokens-2026-12-20)), next steps:
  - With the NVFP4 cache ([README](README.md#nvfp4-kv-cache-2026-12-20)): its 1.22 GB saved went to the expert cache
    (13 -> 14 GiB). A 15 GiB cache with `kv-cache-memory-bytes` trimmed to ~1.05 times the context (~2.25 GB), if the
    RAM left available allows it (2.2-3.8 GB between starts of the same config), or more context: the model takes
    1048576 tokens, and the FP8 config's 3.62 GB hold 462119 in NVFP4 (e.g. 393216 with a 13 GiB expert cache).
  - Decoding in `qsa.cl` runs 2-6 work-groups (one per query row and KV head) over the 2048 selected tokens: a split
    of the selection over more work-groups (as upstream's split-K) for 1-3 rows, for all cache types (NVFP4 1.10 ms,
    FP8 1.41 ms per layer for one row).
  - The NVFP4 KV cache and the FP16 state measured apart (only together so far).
  - The SSD (6 GiB) and vision configs with 262144 tokens too (+1.4 GB of RAM each with NVFP4; not measured).
- Faster images (9.0 s for 1280x960; 8.3 s with i915 and without MTP): about half or more of it is the vision tower
  ([README](README.md#prompt-chunks-of-two-blocks-2026-12-16)).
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
