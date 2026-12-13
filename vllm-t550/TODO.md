# TODO

- At the next vLLM release after v0.35.0: compare Qwen4-35B-A3B with upstream's newer Qwen4Exp code (the nightly of
  [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md#the-nightly-of-2026-12-11) has work that v0.35.0 lacks), and
  port [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) to it.
- Once vLLM uses PyTorch 2.16: drop the sleeping wait of [`../vllm/v0.35.patch`](../vllm/v0.35.patch)
  ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)); here the engine's thread keeps a core busy with both versions.
- Qwen4-35B-A3B with MTP: not tried on this GPU.
- The full comparison of v0.35.0 (`--repeat 2`, two depths, retrieval at 32k) for new numbers in the summary table: only
  the quick comparison was run ([README.md](README.md#vllm-v0350-2026-12-12)).
- The crash of Qwen4-35B-A3B at a 107-token prefill (`CUDA error: unknown error` at the copy of
  `w4a8_moe_cpu_split_wait`, once in seven runs of the 200-prompt sweep with the image of bb3b4ba;
  [README.md](README.md#the-image-of-bb3b4ba-2026-12-12-the-t480s-decode-kernels)): if it recurs, run with
  `CUDA_LAUNCH_BLOCKING=1` or compute-sanitizer and check the CPU/GPU split of `_apply_split` (the staged GEMM of the
  pinned experts while the CPU computes the others).
- Why the image of fe11358 (and v0.34.0 of the same day) prefilled the benchmark's 32k-token code context 1.8 times as
  slowly after its chat requests, but not on a fresh server: if it comes back, compare the state of the CPU/GPU split
  and the PLE row cache after the chats.
- The CPU experts of Qwen4-35B-A3B: pre-gating and per-item prefetching were slower
  ([README.md](README.md#pre-gating-and-the-profilers-2026-12-13)). The kernel loses ~0.18 ms per layer to a poor
  overlap of its loads and arithmetic (0.58 ms vs. a plain 0.40 ms read); untried: one phase per expert without the
  global barrier, and the gate and up rows interleaved in one stream (a second copy of the experts, or a GPU prefill
  that reads the new layout).
- More context for Qwen4-35B-A3B: the 3264-token chunks and the cuBLAS workspace lowered the peak to 3625 MiB, so the
  KV cache (`kv-cache-memory-bytes`) could take ~200 MiB more (~17k tokens), if the peak at 94k-106k tokens allows it.
