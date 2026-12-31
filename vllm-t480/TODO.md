# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-31. The measurements behind it are in the
[changelog](changelog.md), and more ideas are [below](#not-tried).

- Decode ([the CPU experts' kernel](changelog.md#the-cpu-experts-kernel-2026-12-13)): the CPU reads the experts at the RAM's
  speed, so the next gain there needs a smaller weight format: a new quantization from the original checkpoint, kernels
  for the CPU and the GPU, and a quality check. The smaller candidates of 2026-12-13 are done or gained nothing
  ([measurements](changelog.md#decode-candidates-not-adopted-2026-12-22)).
- Undervolt the GPU with a clock offset ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.36.patch`](../vllm/v0.36.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). PyTorch 2.16.0 was released on 2026-12-17, but vLLM
  v0.36.0 still requires 2.14.0. Optionally open an issue for vLLM, which has none.

## Not tried

- Qwen4-35B-A3B (the ideas looked into on 2026-12-31 are in the
  [changelog](changelog.md#untried-ideas-looked-into-2026-12-31)):
  - MTP with the GPU copy of the Gated DeltaNet states and the CPU attention, which both take one token per step now. MTP 1 without
    them lost ([measurements](changelog.md#threads-mtp-and-prefill-chunks-2026-12-06)), and the gain is small at best.
- Prefill attention with 8 tokens per block for head size 512 (64 query rows instead of 32; Gemma 4's full-attention
  layers), which would halve the K/V traffic per token. Evaluated on 2026-12-03 and left: each thread's FP32 output
  accumulators would double from 64 to 128 values, more than the 128 registers per thread of the two blocks per SM
  that made the kernel 1.3 times as fast on Pascal; it would need one block of 512 threads per SM, the configuration
  that the two blocks replaced. Head size 256 (the sliding-window layers) has 64 rows already.
- More than one sequence at a time (`max-num-seqs`): the KV cache would hold ~1.35 full-context requests (E2B).
- 26B-A4B: MTP (its drafter's VRAM would come from the 16k tokens of context, and each draft token to verify adds its
  experts' work on the CPU) or larger prefill chunks with a smaller context.
