# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-22. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- Rebuild the image with the changes of 2026-12-22 (the vision tower's kernels, the VRAM for 4352-token chunks, the
  routing kernel; measured with the files mounted into the image of `6adeecd`). **Until then, do not restart the server
  with this configuration**: the present image runs out of memory with `max-num-batched-tokens: 4352`. If it has to
  restart, set it to 3264 in `config-qwen4-35b-a3b-nvfp4.yaml`, and `VLLM_ROPE_CACHE_IN_RAM: "0"` in `docker-compose.yml`.
  With the new image: `agx-ai start`, then `media_check image repeat video`.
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
