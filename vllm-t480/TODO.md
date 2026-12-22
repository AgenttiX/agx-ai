# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-22. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- A RAM limit for the container (AGENTS.md): `docker-compose.yml` has none; it uses ~23.5 GiB of the 31 GiB. The page
  cache of the PLE file counts towards a limit, so measure the speed with one (e.g. 27 GiB) first.
- Decode (README.md#the-cpu-experts-kernel-2026-12-13): the CPU experts' kernel reads at the RAM's speed, and the
  compact scales (README.md#the-cpu-experts-compact-scales-2026-12-13) cut its bytes by 8 %; the next gain there needs
  a smaller weight format, with a quality check. The CPU's QSA decode attention
  (README.md#the-cpus-qsa-decode-attention-at-depth-2026-12-14): its P V in a register-blocked micro-kernel (~2.7
  times its FMA bound, ~1 % of a token); the scores are RAM-bound. On the GPU, each ~1 % of a step: the routers on a GEMV that sums exactly
  like cuBLAS's `gemv2T_kernel_val<..., 128, 16, 2, 4>` (the CUDA-core GEMV changed some expert choices), `topkGating`
  fused with the post to the CPU, and for sampled requests the top-k and top-p kernel (one block over the vocabulary,
  0.35 ms per token).
- The T550 (`../vllm-t550`): measure `VLLM_DP4A_CPU_MOE_PREFETCH` (0 and 1024) with the new kernel; its row pairs are on
  there too (bit-identical, not yet measured on the i7-1260P).
- Undervolt the GPU with a clock offset ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
