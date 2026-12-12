# TODO

- At the next vLLM release after v0.35.0: compare Qwen4-35B-A3B with upstream's newer Qwen4Exp code (the nightly of
  [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md#the-nightly-of-2026-12-11) has work that v0.35.0 lacks), and
  port [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch) to it.
- Once vLLM uses PyTorch 2.16: drop the sleeping wait of [`../vllm/v0.35.patch`](../vllm/v0.35.patch)
  ([report](../vllm/CUDA_BUSY_WAIT_2026-12-11.md)); here the engine's thread keeps a core busy with both versions.
- Qwen4-35B-A3B with MTP: not tried on this GPU.
- The full comparison of v0.35.0 (`--repeat 2`, two depths, retrieval at 32k) for new numbers in the summary table: only
  the quick comparison was run ([README.md](README.md#vllm-v0350-2026-12-12)).
