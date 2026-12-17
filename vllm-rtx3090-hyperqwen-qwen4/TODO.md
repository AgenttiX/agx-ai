# TODO

- Measure images and videos again with the `streamed_vision.py` of 2026-12-17, which takes 193 instead of 362 MiB of
  temporary VRAM for a 1280x960 image (measured only on the RTX A4000, [`../vllm-rtx-a4000-qwen4`](../vllm-rtx-a4000-qwen4/README.md#fitting-next-to-the-embedding-model)).

- The default: 2-3 instead of 4 layers on the Radeon VII (prompts a little faster, ~0.4 GiB less free per layer), and a
  repeat of the retrieval test at 900k tokens with both index types (one run each so far).
- `streamed_vision.py` in the other configurations with the vision tower on the CPU or the Radeon VII
  (`../vllm-rtx3090-qwen4`, `../vllm-rtx3090-hyperqwen`, `../vllm-rtx3090-flash-next`).
- `vision_prefetch.py`: if a request with a new image is cancelled during the encoding while another request with the same
  image waits behind it, the second one probably gets a cache-miss error once (not tested).
- Find why `rvii.py`'s general path (vLLM's router, the request, a poll and a copy) gives wrong outputs when HyperQwen
  captures it in a CUDA graph (prefill steps of up to 256 tokens, verify steps of 9, 25 and 64 tokens), while it is
  right eagerly and the fused decode path is right in graphs (README.md, The Radeon VII). Fixed, it would let
  `rvii-1m` draft from the request's own text again (edits 1180-2020 t/s in HyperQwen's measurements, ~540 now) with
  8 drafts. Leads: the captured steps are padded (eager ones are not), so check whether a padding row can disturb the
  real rows in the worker's 8-bit prefill (`bench.py --prefill` with one row of NaN or 1e30); and whether the general
  path is right in graphs of up to 8 tokens (`QWEN4_RVII_FUSED=0`).
- Micro-batches in prefill (as `../vllm-rtx3090-qwen4`'s `dbo-schedule: offload-overlap`), so that the Radeon VII's
  experts cost less prompt speed (rvii-1m: ~5100 against ~7000 t/s without experts there).
- The DFlash2 drafter (`MODE=dflash`): HyperQwen measured it faster than MTP in code and edits. It takes 0.8 GB more VRAM
  and does not take `HOST_KV`, so it would need a short on-card context; measure what fits.
- Two requests at a time (`SEQS=2` with `HOST_KV`, if the launcher allows it), for an agent and a user.
- The quality against `../vllm-rtx3090-qwen4` beyond retrieval (the log-probabilities are not comparable between the
  checkpoints): e.g. HyperQwen's `qa_eval.py` and HumanEval in both.
- When HyperQwen publishes a new Qwen4 image: compare it with the pinned one (update-vllm skill), and check that
  `qwen4_int4_experts.py` still matches its `int4_experts.py`.
