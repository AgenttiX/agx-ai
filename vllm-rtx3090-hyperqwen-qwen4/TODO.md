# TODO

- Images and videos: run Qwen4's vision tower on the Radeon VII (as `../vllm-rtx3090-qwen4` does with its
  `rvii-vision` service) instead of HyperQwen's `VISION=1`, which puts it on the RTX 3090 (~0.9 GiB, not free next to
  the desktop). Needs a port of the encoder hook to HyperQwen's vLLM.
- The DFlash2 drafter (`MODE=dflash`): HyperQwen measured it faster than MTP in code and edits. It takes 0.8 GB more VRAM
  and does not take `HOST_KV`, so it would need a short on-card context; measure what fits.
- Two requests at a time (`SEQS=2` with `HOST_KV`, if the launcher allows it), for an agent and a user.
- The quality against `../vllm-rtx3090-qwen4` beyond retrieval (the log-probabilities are not comparable between the
  checkpoints): e.g. HyperQwen's `qa_eval.py` and HumanEval in both.
- When HyperQwen publishes a new Qwen4 image: compare it with the pinned one (update-vllm skill), and check that
  `qwen4_int4_experts.py` still matches its `int4_experts.py`.
