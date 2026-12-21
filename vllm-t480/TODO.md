# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-21. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- Rebuild the image with `cpu_vision.py` and `dp4a_w4a8_cpu.cpp` of the evening of 2026-12-21 (the streamed vision
  tower, `QWEN38_VISION_DEVICE=stream`, now set in `docker-compose.yml`; the CPU attention's row scales; measured with
  the files mounted into the image of `ee9d418`). **Until then, the image's `cpu_vision.py` does not know `stream` and
  vLLM would build its own vision tower on the GPU**: set `QWEN38_VISION_DEVICE: cpu` in `docker-compose.yml` if the
  server has to restart before the new image is published. Then `agx-ai start` and `media_check.py image repeat
  video` with the image.
- The streamed vision tower (README.md#the-streamed-vision-tower-2026-12-21): its SGEMMs take 7.7 of its 13.2 s per
  image at ~440 GFLOPS (cuBLAS); `cc_gemm` of `cc_tower.py` (FP16 inputs, FP32 sums) was 4.4-4.8 times cuBLAS on the
  T550 but has not been measured on Pascal, and would need FP16 weights (the error against the CPU's FP32 to be
  checked, as `cc_attn`'s FP16 inputs gave 80 times the error for 6 %).
- A RAM limit for the container (AGENTS.md): `docker-compose.yml` has none; it uses ~23.5 GiB of the 31 GiB. The page
  cache of the PLE file counts towards a limit, so measure the speed with one (e.g. 27 GiB) first.
- With NVFP4, `VLLM_QSA_STAGE_MAX_MB=32` would cover more tokens (58k) than 48 did with FP8 (49k) and give back 16 MiB
  of VRAM (the RoPE table for 262144 positions took 16 MiB more).

- VRAM for Qwen4-35B-A3B (README.md#decode-kernels-2026-12-12): 15-17 MiB are left with 3264-token chunks and 48 MiB of
  KV page copies (64 ran out of memory). Candidates: the QSA top-k buffer (25.5 MiB at 3264 tokens; the QSA layers'
  queries in sub-chunks), the routers in int8 (40 -> 20 MiB, with a quality check), the RoPE table in RAM for prefill
  only (its decode kernel read it over PCIe at 89 instead of 4 µs per call).
- Decode (README.md#the-cpu-experts-kernel-2026-12-13): the CPU experts' kernel reads at the RAM's speed, and the
  compact scales (README.md#the-cpu-experts-compact-scales-2026-12-13) cut its bytes by 8 %; the next gain there needs
  a smaller weight format, with a quality check. The CPU's QSA decode attention
  (README.md#the-cpus-qsa-decode-attention-at-depth-2026-12-14): its P V in a register-blocked micro-kernel (~2.7
  times its FMA bound, ~1 % of a token); the scores are RAM-bound. On the GPU, each ~1 % of a step: the routers on a GEMV that sums exactly
  like cuBLAS's `gemv2T_kernel_val<..., 128, 16, 2, 4>` (the CUDA-core GEMV changed some expert choices), `topkGating`
  fused with the post to the CPU, and for sampled requests the top-k and top-p kernel (one block over the vocabulary,
  0.35 ms per token).
- Rebuild the image with the faster top-k and FP8 decode of the CPU's QSA attention (2026-12-14, measured in a test
  server with the file mounted); no full benchmark needed (~1.2 ms per token at 100k tokens).
- The T550 (`../vllm-t550`): measure `VLLM_DP4A_CPU_MOE_PREFETCH` (0 and 1024) with the new kernel; its row pairs are on
  there too (bit-identical, not yet measured on the i7-1260P).
- Undervolt the GPU with a clock offset ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). Optionally open an issue for vLLM, which has none.
- Qwen3.6-35B-A3B with vLLM v0.35.0: not tested, as its checkpoint is deleted.
