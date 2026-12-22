# TODO: vLLM on the ThinkPad T480

Open work for this configuration, as of 2026-12-22. The measurements behind it are in the
[changelog](changelog.md), and more ideas are [below](#not-tried).

- Rebuild the image with the changes of 2026-12-22 (the vision tower's kernels, the VRAM for 4352-token chunks, the
  routing kernel; measured with the files mounted into the image of `6adeecd`). **Until then, do not restart the server
  with this configuration**: the present image runs out of memory with `max-num-batched-tokens: 4352`. If it has to
  restart, set it to 3264 in `config-qwen4-35b-a3b-nvfp4.yaml`, and `VLLM_ROPE_CACHE_IN_RAM: "0"` in `docker-compose.yml`.
  With the new image: `agx-ai start`, then `media_check image repeat video`.
- Decode ([the CPU experts' kernel](changelog.md#the-cpu-experts-kernel-2026-12-13)): the CPU reads the experts at the RAM's
  speed, so the next gain there needs a smaller weight format: a new quantization from the original checkpoint, kernels
  for the CPU and the GPU, and a quality check. The smaller candidates of 2026-12-13 are done or gained nothing
  ([measurements](changelog.md#decode-candidates-not-adopted-2026-12-22)).
- Undervolt the GPU with a clock offset ([instructions](https://github.com/AgenttiX/overclocking/blob/main/t480/gpu-undervolt.md)); needs root, not applied yet.
- Drop the sleeping event of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) once vLLM uses PyTorch 2.16,
  which fixes it ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)). PyTorch 2.16.0 was released on 2026-12-17, but vLLM's
  main branch still requires 2.14.0 (2026-12-22). Optionally open an issue for vLLM, which has none.

## Not tried

- Qwen4-35B-A3B:
  - MTP 2 or 3 (MTP 1 already lost, [measurements](changelog.md#threads-mtp-and-prefill-chunks-2026-12-06)), or MTP with the GPU
    copy of the Gated DeltaNet states (it would need a copy per draft position; at most ~5 %).
  - The PLE table in RAM (41 GB in FP16; int8 would be 20 GB, next to 17 GiB of pinned experts in 32 GB).
  - Calibrated (GPTQ) int4 hyper-connections instead of round-to-nearest.
  - The indexer's compressed keys in VRAM (decode reads them on the CPU now; in FP8 they would take 84 MB at 262144 tokens,
    more than the headroom).
  - For the QSA kernel on CUDA cores: register tiles over several query rows (it reaches ~290 of the MX150's ~1100 GFLOPS).
  - int4 (dp4a) for the layers that the checkpoint keeps in FP16 (3.7 ms per token on 2026-12-07,
    [profile](changelog.md#where-the-time-goes-now-2026-12-07); ~1-2 %, with a quality risk for the routers).
  - The CPU attention with fewer threads (less of the power budget at short contexts).
- Prefill attention with 8 tokens per block for head size 512 (64 query rows instead of 32; Gemma 4's full-attention
  layers), which would halve the K/V traffic per token. Evaluated on 2026-12-03 and left: each thread's FP32 output
  accumulators would double from 64 to 128 values, more than the 128 registers per thread of the two blocks per SM
  that made the kernel 1.3 times as fast on Pascal; it would need one block of 512 threads per SM, the configuration
  that the two blocks replaced. Head size 256 (the sliding-window layers) has 64 rows already.
- More than one sequence at a time (`max-num-seqs`): the KV cache would hold ~1.35 full-context requests (E2B).
- 26B-A4B: MTP (its drafter's VRAM would come from the 16k tokens of context, and each draft token to verify adds its
  experts' work on the CPU) or larger prefill chunks with a smaller context.
