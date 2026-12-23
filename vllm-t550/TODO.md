# TODO

- The VRAM peak of Qwen4-35B-A3B's start: 3887-3893 MiB for ~2 s of the warm-up, against 3669 MiB while serving, and
  Windows has frozen once above ~3870 MiB ([changelog.md](changelog.md#the-kernels-compiled-before-the-weights-2026-12-23)).
  Find the allocation (`torch.cuda.memory._record_memory_history`) and lower it, e.g. with `VLLM_QWEN4_SLICE_ROWS=1088` as
  on the T480 ([changelog](../vllm-t480/changelog.md)).
- With the VRAM that `VLLM_QWEN4_SLICE_ROWS` and `VLLM_ROPE_CACHE_IN_RAM` free: prefill chunks of 4352 instead of 3264
  tokens for Qwen4-35B-A3B, as on the T480, or a larger KV cache.
- At the next vLLM release after v0.35.0: compare Qwen4-35B-A3B with upstream's newer Qwen4Exp code (the nightly of
  [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/changelog.md#the-nightly-of-2026-12-11) has work that v0.35.0 lacks), and
  port [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) to it.
- Once vLLM uses PyTorch 2.16: drop the sleeping wait of [`../vllm/v0.35.patch`](../vllm/v0.35.patch)
  ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)); here the engine's thread keeps a core busy with both versions.
- The crash of Qwen4-35B-A3B at a 107-token prefill (`CUDA error: unknown error` at the copy of
  `w4a8_moe_cpu_split_wait`, once in seven runs of the 200-prompt sweep with the image of bb3b4ba;
  [changelog.md](changelog.md#the-image-of-bb3b4ba-2026-12-12-the-t480s-decode-kernels)): if it recurs, run with
  `CUDA_LAUNCH_BLOCKING=1` or compute-sanitizer and check the CPU/GPU split of `_apply_split` (the staged GEMM of the
  pinned experts while the CPU computes the others).
- Why the image of fe11358 (and v0.34.0 of the same day) prefilled the benchmark's 32k-token code context 1.8 times as
  slowly after its chat requests, but not on a fresh server: if it comes back, compare the state of the CPU/GPU split
  and the PLE row cache after the chats. It did not with the image of dd00b90, but after chats the prompts of 32k
  tokens were 6-10 % slower than those of 64k in the three servers that ran both (2026-12-22).
- The CPU experts of Qwen4-35B-A3B: a layer takes ~0.53 ms against a plain 0.40 ms read. Tried without a gain:
  pre-gating and per-item prefetching ([changelog.md](changelog.md#pre-gating-and-the-profilers-2026-12-13)), the gate and
  up rows interleaved in memory ([changelog.md](changelog.md#the-cpu-experts-prefetches-2026-12-22)).
