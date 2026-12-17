# TODO

- Measure images and videos again with the `streamed_vision.py` of 2026-12-17, which takes 193 instead of 362 MiB of
  temporary VRAM for a 1280x960 image (measured only on the RTX A4000, [`../vllm-rtx-a4000-qwen4`](../vllm-rtx-a4000-qwen4/README.md#fitting-next-to-the-embedding-model)).
- A repeat of the retrieval test at 900k tokens with both index types (one run each so far), and with several requests at
  once.
- More than 4 requests at once, if needed: each takes ~50 MB of the card's cache, and 16 tokens per step leave 1-2 drafts each.
- `streamed_vision.py` in the other configurations with the vision tower on the CPU or the Radeon VII
  (`../vllm-rtx3090-qwen4`, `../vllm-rtx3090-hyperqwen`, `../vllm-rtx3090-flash-next`).
- `vision_prefetch.py`: if a request with a new image is cancelled during the encoding while another request with the same
  image waits behind it, the second one probably gets a cache-miss error once (not tested).
- `rvii-1m`: several requests, and drafting from the request's own text (edits 1180-2020 t/s in HyperQwen's measurements, ~540
  now), now that graphs of more than 8 tokens work (README.md, Several requests at once). A step of 64 tokens takes 8 slices
  per layer, so with 20 layers measure whether it still pays.
- Confirm that NaN padding rows caused the wrong outputs of `rvii.py`'s general path in CUDA graphs, and make the worker answer
  an invalid token with zeros instead of the whole request.
- Micro-batches in prefill (as `../vllm-rtx3090-qwen4`'s `dbo-schedule: offload-overlap`), so that the Radeon VII's
  experts cost less prompt speed (rvii-1m: ~5100 against ~7000 t/s without experts there).
- The DFlash2 drafter (`MODE=dflash`): HyperQwen measured it faster than MTP in code and edits. It takes 0.8 GB more VRAM
  and does not take `HOST_KV`, so it would need a short on-card context; measure what fits.
- The quality against `../vllm-rtx3090-qwen4` beyond retrieval (the log-probabilities are not comparable between the
  checkpoints): e.g. HyperQwen's `qa_eval.py` and HumanEval in both.
- When HyperQwen publishes a new Qwen4 image: compare it with the pinned one (update-vllm skill), and check that
  `qwen4_int4_experts.py` still matches its `int4_experts.py`.
