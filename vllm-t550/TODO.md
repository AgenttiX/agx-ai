# TODO

- Calibrated int4 hyper-connections for Qwen4-35B-A3B, whose uncalibrated ones [cost quality](changelog.md#quality-of-the-int4-hyper-connections)
  at long contexts here: on the T480, GPTQ removed the measurable loss in the same format
  ([measurements](../vllm-t480/changelog.md#calibrated-hyper-connections-2026-12-31)). Either copy its result (193 MB) and run the `apply`
  command of [`qwen4_hc_gptq.py`](../agx_ai/vllm/quantize/qwen4_hc_gptq.py) (the names, dtypes and shapes must match, which it checks), or
  make it here. Then compare the quality at 24k tokens again.
- Once vLLM uses PyTorch 2.16 (v0.36.0 still has 2.14): drop the sleeping wait of [`../vllm/v0.36.patch`](../vllm/v0.36.patch)
  ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)); here the engine's thread keeps a core busy with both versions.
- The direction of motion in videos: E4B took a square that moves to the left for one that moves to the right in 4 of 4 videos, and E2B
  had 7 of 7 wrong, with v0.35.0 and v0.36.0 ([changelog.md](changelog.md#vllm-v0360-and-4352-token-prefill-chunks-2026-12-29)). Compare with
  llama.cpp or Transformers whether the models or the frames' order or positions are the cause
  (`agx_ai.benchmark.media_check --seed 1 video`).
- Why the speed of Qwen4-35B-A3B varies between servers (chat 13.4-18.7 t/s). Log the battery's charge and the CPU's clock with the
  runs: a nearly empty battery slowed E2B's chat by 30 %.
- The crash of Qwen4-35B-A3B at a 107-token prefill (`CUDA error: unknown error` at the copy of
  `w4a8_moe_cpu_split_wait`, once in seven runs of the 200-prompt sweep with the image of bb3b4ba;
  [changelog.md](changelog.md#the-image-of-bb3b4ba-2026-12-12-the-t480s-decode-kernels)). It did not recur in 400 prompts with v0.36.0,
  whose kernel launches are checked for errors, so that the message would now name the kernel. If it does: compute-sanitizer, and the CPU/GPU
  split of `_apply_split` (the staged GEMM of the pinned experts while the CPU computes the others).
- The CPU experts of Qwen4-35B-A3B: a layer takes ~0.53 ms against a plain 0.40 ms read. Tried without a gain:
  pre-gating and per-item prefetching ([changelog.md](changelog.md#pre-gating-and-the-profilers-2026-12-13)), the gate and
  up rows interleaved in memory ([changelog.md](changelog.md#the-cpu-experts-prefetches-2026-12-22)).
