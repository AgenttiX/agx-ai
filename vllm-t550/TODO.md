# TODO

- Qwen4-35B-A3B from processreap's GPTQ, as on the T480
  ([`../agx_ai/vllm/convert_qwen4_gptq_dp4a.py`](../agx_ai/vllm/convert_qwen4_gptq_dp4a.py)): calibrated, and its scales
  repeat, so the CPU experts would read the compact scales (8 % fewer bytes, chat +3 % on the T480), which this
  checkpoint cannot use ([changelog](changelog.md#the-compact-scales-do-not-apply-here-2026-12-22)). Needs a large
  download, and a quality comparison with the current checkpoint.
- At the next vLLM release after v0.35.0: compare Qwen4-35B-A3B with upstream's newer Qwen4Exp code (the nightly of
  [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/changelog.md#the-nightly-of-2026-12-11) has work that v0.35.0 lacks), and
  port [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) to it.
- Once vLLM uses PyTorch 2.16: drop the sleeping wait of [`../vllm/v0.35.patch`](../vllm/v0.35.patch)
  ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)); here the engine's thread keeps a core busy with both versions.
- The full comparison of v0.35.0 with the Gemma 4 models (`--repeat 2`, two depths, retrieval at 32k) for new numbers in
  the summary table (Qwen4's are new since 2026-12-22): only the quick comparison was run ([changelog.md](changelog.md#vllm-v0350-2026-12-12)).
- The crash of Qwen4-35B-A3B at a 107-token prefill (`CUDA error: unknown error` at the copy of
  `w4a8_moe_cpu_split_wait`, once in seven runs of the 200-prompt sweep with the image of bb3b4ba;
  [changelog.md](changelog.md#the-image-of-bb3b4ba-2026-12-12-the-t480s-decode-kernels)): if it recurs, run with
  `CUDA_LAUNCH_BLOCKING=1` or compute-sanitizer and check the CPU/GPU split of `_apply_split` (the staged GEMM of the
  pinned experts while the CPU computes the others).
- Why the image of fe11358 (and v0.34.0 of the same day) prefilled the benchmark's 32k-token code context 1.8 times as
  slowly after its chat requests, but not on a fresh server: if it comes back, compare the state of the CPU/GPU split
  and the PLE row cache after the chats. It did not with the image of dd00b90, but after chats the prompts of 32k
  tokens were 6-10 % slower than those of 64k in the three servers that ran both (2026-12-22).
- The CPU experts of Qwen4-35B-A3B: a layer takes ~0.53 ms against a plain 0.40 ms read. Tried without a gain:
  pre-gating and per-item prefetching ([changelog.md](changelog.md#pre-gating-and-the-profilers-2026-12-13)), the gate and
  up rows interleaved in memory ([changelog.md](changelog.md#the-cpu-experts-prefetches-2026-12-22)).
- `VLLM_DP4A_CPU_MOE_PREFETCH=1024` with Gemma 4 26B-A4B: set for all models, but measured only with Qwen4.
- Compile the kernels of a new image before the weights are loaded (`cc_gemm`, `gdn_rec` and `qsa_cc` are compiled
  after it, which thrashes with Qwen4's experts in RAM; [changelog.md](changelog.md#the-cpu-experts-prefetches-2026-12-22)).
- The NVFP4 prefill kernel of Qwen4 with FP16 pair products (`half2`), as the FP8 one: prompts are up to 10 % slower
  with NVFP4 ([changelog.md](changelog.md#nvfp4-kv-cache-2026-12-22)).
