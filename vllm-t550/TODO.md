# TODO

- Qwen4-35B-A3B from processreap's GPTQ, as on the T480
  ([`../agx_ai/vllm/convert_qwen4_gptq_dp4a.py`](../agx_ai/vllm/convert_qwen4_gptq_dp4a.py)): calibrated, and its scales
  repeat, so the CPU experts would read the compact scales (8 % fewer bytes, chat +3 % on the T480), which this
  checkpoint cannot use ([changelog](changelog.md#the-compact-scales-do-not-apply-here-2026-12-22)). Needs a large
  download, and a quality comparison with the current checkpoint.
- The CPU experts' decode kernel of 2026-12-13 (`../vllm/patches/dp4a_w4a8_cpu.cpp`: an expert's gate and up row in one
  loop, the down rows in pairs, bit-identical; [`../vllm-t480`](../vllm-t480/README.md#the-cpu-experts-kernel-2026-12-13):
  0.63 -> 0.50 ms per Qwen4 MoE layer with `VLLM_DP4A_CPU_MOE_PREFETCH=1024`, which is off by default): measure it here
  with the next image, with and without the prefetches (they were slower 2-8 rows ahead on the i7-1260P,
  [changelog](changelog.md#the-cpu-experts-on-the-i7-1260p-2026-12-12)). The sampling parameters are on the GPU since the same
  patch (`v0.35-offload.patch`), which only saves PCIe reads.
- At the next vLLM release after v0.35.0: compare Qwen4-35B-A3B with upstream's newer Qwen4Exp code (the nightly of
  [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/changelog.md#the-nightly-of-2026-12-11) has work that v0.35.0 lacks), and
  port [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) to it.
- Once vLLM uses PyTorch 2.16: drop the sleeping wait of [`../vllm/v0.35.patch`](../vllm/v0.35.patch)
  ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)); here the engine's thread keeps a core busy with both versions.
- Qwen4-35B-A3B with MTP: not tried on this GPU.
- The full comparison of v0.35.0 (`--repeat 2`, two depths, retrieval at 32k) for new numbers in the summary table: only
  the quick comparison was run ([changelog.md](changelog.md#vllm-v0350-2026-12-12)).
- The crash of Qwen4-35B-A3B at a 107-token prefill (`CUDA error: unknown error` at the copy of
  `w4a8_moe_cpu_split_wait`, once in seven runs of the 200-prompt sweep with the image of bb3b4ba;
  [changelog.md](changelog.md#the-image-of-bb3b4ba-2026-12-12-the-t480s-decode-kernels)): if it recurs, run with
  `CUDA_LAUNCH_BLOCKING=1` or compute-sanitizer and check the CPU/GPU split of `_apply_split` (the staged GEMM of the
  pinned experts while the CPU computes the others).
- Why the image of fe11358 (and v0.34.0 of the same day) prefilled the benchmark's 32k-token code context 1.8 times as
  slowly after its chat requests, but not on a fresh server: if it comes back, compare the state of the CPU/GPU split
  and the PLE row cache after the chats.
- The CPU experts of Qwen4-35B-A3B: pre-gating and per-item prefetching were slower
  ([changelog.md](changelog.md#pre-gating-and-the-profilers-2026-12-13)); the barrier-free pool call of 2026-12-13 gained
  7-9 % per layer and 3 % in decode ([changelog.md](changelog.md#the-cpu-experts-without-the-barrier-2026-12-13)), the
  gate and up rows are read in one loop since 20d91e0. A layer still takes ~0.53 ms against a plain 0.40 ms read.
  Untried: the gate and up rows interleaved in memory (a second copy of the experts, or a GPU prefill that reads the
  new layout); a full benchmark of the image with both changes for the summary table.
- More context for Qwen4-35B-A3B: the 3264-token chunks and the cuBLAS workspace lowered the peak to 3625 MiB, so the
  KV cache (`kv-cache-memory-bytes`) could take ~200 MiB more (~17k tokens), if the peak at 94k-106k tokens allows it.
