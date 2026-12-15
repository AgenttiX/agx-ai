# TODO

- PaperQA2 timings with Qwen4-35B-A3B (`tp2` and `tp2-embedding`), compared with configuration 3 of
  [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md) (Qwen3.8-27B with HyperQwen); this also checks that the client works
  with the model name `Qwen/Qwen4-35B-A3B`.
- The image of `../vllm-rtx3090-qwen4` with 8 slots on both GPUs (`concurrent_agents.py`), and with the custom
  all-reduce (without `expandable_segments`), for a fair comparison with HyperQwen's 8 slots.
- A logprob comparison of the image of `../vllm-rtx3090-qwen4` with TP 2 against one GPU (MTP off, `quality_http.py
  --reference`): so far only the answers, the retrieval score and the draft acceptance were checked.
- HyperQwen `MODE=dflash` against `MODE=mtp` on PaperQA2's summaries (upstream: slower on prose, faster on code).
- `tp2-embedding`: `KCOPY=24` with 8 slots (copied drafts for edits) if the memory allows.
- `1gpu`: `--hc-bits 8` (-312 MiB of VRAM, ~-4 % generation on the RTX 3090) for one more layer of experts on the GPU;
  HyperQwen's image with vLLM's UVA offloading of the experts; llama.cpp with `--n-cpu-moe` for the comparison of the
  README's summary table.
- Images and videos (HyperQwen `VISION=1`, or the CPU vision tower of `qwen4.patch`).
- Update HyperQwen's image (pinned by digest) and the image of `../vllm-rtx3090-qwen4` with the `update-vllm` skill.
