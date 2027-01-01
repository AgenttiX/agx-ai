# TODO

- A repeat of the retrieval test at 900k tokens with both index types (one run each so far), and with several requests at
  once. Not urgent: the FP8 index does not save VRAM in the default, as 4 requests need the blocks of the card's cache
  (with `KVM` 1.0 GB, 4 agents got ~310 instead of ~495 t/s, changelog.md, 2026-12-22).
- More than 4 requests at once, if needed: each takes ~50 MB of the card's cache, and 16 tokens per step leave 1-2 drafts each.
- `streamed_vision.py` in the other configurations with the vision tower on the CPU or the Radeon VII
  (`../vllm-rtx3090/qwen4.md`, `../vllm-rtx3090-hyperqwen`, `../vllm-rtx3090-flash-next`).
- `vision_prefetch.py`: if a request with a new image is cancelled during the encoding while another request with the same
  image waits behind it, the second one probably gets a cache-miss error once (not tested).
- `rvii-1m`: several requests, and drafting from the request's own text (edits 1180-2020 t/s in HyperQwen's measurements, ~540
  now), now that graphs of more than 8 tokens work (README.md, Several requests at once). A step of 64 tokens takes 8 slices
  per layer, so with 20 layers measure whether it still pays.
- Micro-batches in prefill (as `../vllm-rtx3090/qwen4.md`'s `dbo-schedule: offload-overlap`) for `rvii-1m` (~5100 against ~7000 t/s
  without experts on the Radeon VII). Not for the default: with 5 layers and chunks of 3072 tokens its prompts are already
  about as fast as without the Radeon VII. Try larger chunks in `rvii-1m` first (rvii.py splits them since 2026-12-22).
- New prompts next to two or more long ones still wait (128 tokens per step are left, changelog.md, 2026-12-22): the scheduler
  would have to reserve a part of the step for them.
- `rvii-1m`: CUDA graphs of up to 256 tokens and more than 7 drafts, as rvii.py's general path is right in graphs since
  2026-12-22 (not tested in `rvii-1m`).
- HyperQwen's open pull request [579](https://github.com/syv-ai/HyperQwen/pull/579): with `HOST_KV`, `HOST_CHATS` and 2
  requests at once, the engine of its reporter crashed after 6 hours ("Chunk ... not found in cache"). The default has the
  same combination. Not seen here in the logs of 2026-12-18 to 2026-12-22. Take the patch when it is merged, or if it happens.
- The DFlash2 drafter (`MODE=dflash`): HyperQwen measured it faster than MTP in code and edits. Not for the default: the
  launcher refuses it with `HOST_KV` and says that it does not fit next to the vision tower on 24 GB.
- The quality against `../vllm-rtx3090/qwen4.md` beyond retrieval (the log-probabilities are not comparable between the
  checkpoints): e.g. HyperQwen's `qa_eval.py` and HumanEval in both.
- When HyperQwen publishes a new Qwen4 image (its `latest` of 2026-12-21 is the pinned one, built from the same commit with
  identical layers): compare it with the pinned one (update-vllm skill), and check that
  `qwen4_int4_experts.py` still matches its `int4_experts.py`.
