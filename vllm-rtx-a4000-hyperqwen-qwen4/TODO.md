# TODO

- The n-gram table on the SSD with a cold ZFS ARC (the file evicted): each missing row then reads a 128K record; measure
  it, and if it is slow, a copy of `ple-ngram.safetensors` on a dataset with a small `recordsize` (needs sudo).
- `tp2` with the threaded reader of the n-gram table (measured only with HyperQwen's reader: -13 to -17 %).
- `tp2-1m` with the n-gram table on the SSD (the default since 2026-12-18; not measured: `QWEN4_MEM_LIMIT=32g` is a guess
  from upstream's 15.4 GiB).
- `1gpu`: the image of `../vllm-rtx3090/qwen4.md` keeps the 41.9 GB n-gram table pinned; try `engram-config: {"disk_offload":
  true}` with `VLLM_PLE_DIRECT_IO=1` as in `../vllm-t480`, if the image has them.

- PaperQA2: its keyword search of the papers limits the answers more than the retrieval now (`phd-research`,
  `literature/paperqa.md`, Evaluation): try a larger `agent.search_count`.
- PaperQA2 timings with Qwen4-35B-A3B on the three questions of [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md#paperqa2)
  (`tp2` and `tp2-embedding`), compared with its configuration 3 (Qwen3.8-27B with HyperQwen). Done so far
  (2026-12-15): the client works with `Qwen/Qwen4-35B-A3B` at reasoning effort `low` (`medium` does not exist for
  Qwen4), and question 1 takes ~10 s with `tp2-embedding` (9 s with 8 concurrent requests, 10 s with 4).
- The image of `../vllm-rtx3090/qwen4.md` with 8 slots on both GPUs (`concurrent_agents.py`), and with the custom
  all-reduce (without `expandable_segments`), for a fair comparison with HyperQwen's 8 slots.
- A logprob comparison of the image of `../vllm-rtx3090/qwen4.md` with TP 2 against one GPU (MTP off, `quality_http.py
  --reference`): so far only the answers, the retrieval score and the draft acceptance were checked.
- HyperQwen `MODE=dflash` against `MODE=mtp` on PaperQA2's summaries (upstream: slower on prose, faster on code).
- `tp2-embedding`: `KCOPY=24` with 8 slots (copied drafts for edits), with a smaller KV cache.
- HyperQwen with the int4 experts of processreap's GPTQ checkpoint (`moe-int4-experts`; upstream 1.45 GB less on
  one card at the same speed): a conversion from compressed-tensors (symmetric, group 128, static act-order: check whether
  its layout is permuted) to the GPTQModel tensors that `qwen4/scripts/int4_experts.py` reads, then the quality against NVFP4 and the freed memory
  as KV cache or `KCOPY` rows (README.md, Combining the two images).
- Retune HyperQwen's hyper-connection kernels (`_down_fused`, `_up_mix`: 15.5 % of a decode step, ~10 µs per call)
  and the rest of its 3090-tuned launch tables for the A4000's 48 SMs (README.md, Decode kernels).
- A profile of the prefill of both images, to find why `vllm-qwen4` reads prompts of code ~25 % faster.
- `tp2-1m` (`HOST_KV=11`): decode speed deep into the context, retrieval at 1M tokens, and the embedding server next
  to it (2.3 GB free per GPU).
- `1gpu`: `--hc-bits 8` (-312 MiB of VRAM, ~-4 % generation on the RTX 3090) for one more layer of experts on the GPU;
  HyperQwen's image with vLLM's UVA offloading of the experts; llama.cpp with `--n-cpu-moe` for the comparison of the
  README's summary table.
- `tp2-embedding`: ~150 MiB are free at the peak. `offload-prefetch-step: 1` of the two VL servers would give ~100 MiB more per
  GPU, e.g. for more KV cache or `KCOPY=24`, at some cost in their speed.
- LiteLLM: add the embedding model and the reranker of this machine to `../litellm/config.yaml` (as those of agx-z2e).
- `tp2-1m`: a control with `QWEN4_VISION_DEVICE=cpu` of the 1033435-token prompt whose answer left out the number in the last
  image.
- Update HyperQwen's image when its main branch moves (still `5db33c8` on 2026-12-31), and the image of
  `../vllm-rtx3090/qwen4.md` (`1gpu`) together with the RTX 3090's configuration, with the `update-vllm` skill.
- Prompts of code were 2-7 % slower on 2026-12-31 than on 2026-12-18 (`changelog.md`): compare the shared image with the one
  before it back to back, if that is still in the registry.
- `tp2-embedding`: prompts over ~250k tokens with 48-64 images leave out the number in the last image (3 of 3): the model, the NVFP4
  KV cache (`QWEN4_KV=fp8`), or the streamed vision tower?
