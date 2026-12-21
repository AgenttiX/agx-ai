# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-21. The measurements behind it are in the [README](README.md), and more
ideas in its section [Not tried](README.md#not-tried).

- Rebuild the image with the `v0.35-offload.patch` and kernels of 2026-12-20 and 2026-12-21 (the NVFP4 KV cache, the
  FP8 indexer keys, the CPU's two-key score loop, the vision tower's attention on the GPU; measured with the files
  mounted into the image of 2026-12-20): `config-qwen4-35b-a3b-nvfp4.yaml`, now the default, needs it. Then restart
  the server (`agx-ai start`) and run the 255k-token depth test with the image.
  Watch for the one stall of 2026-12-20 (a prefill of a 32k-token context after earlier requests; not reproduced in
  four full passes since): if it recurs, the GPU's wait kernels (the CPU MoE's mailbox, the PLE rows) are the suspects.
- The CPU's decode attention over the 2048 selected tokens now takes more than its indexer scores: 0.45-0.53 ms per
  layer with NVFP4 rows (FP8: 0.37 ms), ~4.5 ms per token at any depth. Its NVFP4 decode (`decode16_nv`) costs more µops
  than FP8's; a decode to FP32 bits without the int-to-float conversions, or P V with the scale applied per group
  after the sums, could win ~1-2 % of a token.
- The prefill GEMMs (README.md#the-prefill-gemms-2026-12-21-not-adopted) are bound by instruction issue (44 % dp4a);
  removing `I2F` or the weights' unpacking from the loop was slower. Next to try: 2 blocks of K per inner step with
  the scales applied once per 2 blocks where the activations' scales allow it, or a register-blocked 8 x 4 tile with
  the loads of the next stage overlapped (double buffering).
- The vision tower: the whole tower streamed to the GPU in FP32 took 13.6 s per image instead of 23 s, but needs 334
  MiB of VRAM; with its MLP and attention in slices (as `../agx_ai/vllm/hyperqwen/streamed_vision.py`) and FP16
  weights converted per block, it might fit in ~200 MiB.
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
