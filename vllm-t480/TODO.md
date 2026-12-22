# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-22. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- A RAM limit for the container (AGENTS.md): `docker-compose.yml` has none; it uses ~23.5 GiB of the 31 GiB. The page
  cache of the PLE file counts towards a limit, so measure the speed with one (e.g. 27 GiB) first.
- Decode ([the CPU experts' kernel](README.md#the-cpu-experts-kernel-2026-12-13)): the CPU reads the experts at the RAM's
  speed, so the next gain there needs a smaller weight format: a new quantization from the original checkpoint, kernels
  for the CPU and the GPU, and a quality check. The smaller candidates of 2026-12-13 are done or gained nothing
  ([README](README.md#decode-candidates-not-adopted-2026-12-22)).
- The T550 (`../vllm-t550`): measure `VLLM_DP4A_CPU_MOE_PREFETCH` (0 and 1024) with the new kernel; its row pairs are on
  there too (bit-identical, not yet measured on the i7-1260P).
- Undervolt the GPU with a clock offset ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
