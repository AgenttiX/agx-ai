# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-13. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- VRAM for Qwen4-35B-A3B (README.md#decode-kernels-2026-12-12): 15-17 MiB are left with 3264-token chunks and 48 MiB of
  KV page copies (64 ran out of memory). Candidates: the QSA top-k buffer (25.5 MiB at 3264 tokens; the QSA layers'
  queries in sub-chunks), the routers in int8 (40 -> 20 MiB, with a quality check), the RoPE table in RAM for prefill
  only (its decode kernel read it over PCIe at 89 instead of 4 µs per call).
- Decode (README.md#the-cpu-experts-kernel-2026-12-13): the CPU experts' kernel now reads at the RAM's speed (0.50 ms
  per MoE layer offline, 0.60 ms in the server at ~2.2 GHz); the next gain there needs fewer bytes, e.g. the FP16
  scales (11 % of the weights) in a smaller format, with a quality check. Profile the CPU's QSA decode attention at
  32k-100k tokens (`VLLM_QSA_CPU_PROFILE`). On the GPU, each ~1 % of a step: the routers on a GEMV that sums exactly
  like cuBLAS's `gemv2T_kernel_val<..., 128, 16, 2, 4>` (the CUDA-core GEMV changed some expert choices), `topkGating`
  fused with the post to the CPU, and for sampled requests the top-k and top-p kernel (one block over the vocabulary,
  0.35 ms per token).
- Rebuild the image and run the full benchmark with the CPU kernel and the sampler of 2026-12-13 (measured so far in
  test servers with the files mounted).
- The T550 (`../vllm-t550`): measure `VLLM_DP4A_CPU_MOE_PREFETCH` (0 and 1024) with the new kernel; its row pairs are on
  there too (bit-identical, not yet measured on the i7-1260P).
- Undervolt the GPU with a clock offset ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
- The long contexts (32k-129.5k tokens) of Qwen4-35B-A3B at fan level 7.
- Trip points between 72 and 85 °C with the faster fan.
