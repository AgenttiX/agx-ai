# TODO

- PaperQA2 timings with Qwen4-35B-A3B (`tp2` and `tp2-embedding`), compared with configuration 3 of
  [`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md) (Qwen3.8-27B with HyperQwen).
- HyperQwen `MODE=dflash` against `MODE=mtp` on PaperQA2's summaries (upstream: slower on prose, faster on code).
- `tp2-embedding`: `--disable-custom-all-reduce` for HyperQwen, which would leave room for more KV cache or the 63
  copy rows; measure its speed cost.
- `1gpu`: fewer experts in RAM with `--hc-bits 8` (-312 MiB of VRAM, ~-4 % generation on the RTX 3090) and one layer
  less offloaded; llama.cpp with `--n-cpu-moe` for the comparison of the README's summary table.
- Images and videos (HyperQwen `VISION=1`, or the CPU vision tower of `qwen4.patch`).
- Update HyperQwen's image (pinned by digest) and the image of `../vllm-rtx3090-qwen4` with the `update-vllm` skill.
