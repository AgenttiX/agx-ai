# Changelog of the Muse Glimmer 1.5 configuration

The experiments behind [the configuration](README.md), newest first.

## 2026-12-23: first version

### What was available

- **Checkpoints** (Meta, Apache 2.0, not gated): BF16 (59.6 GB), NVFP4 for Blackwell (17.4 GB), and
  [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (16.0 GB) with its own
  [DFlash2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) (1.75 GB). Both quantized ones were trained
  with quantization-aware distillation. INT4 is the one for GPUs before Blackwell: asymmetric 4-bit weights with a fractional
  zero point per 256 values, int8 activations per token, and a 4-bit KV cache in the 13 global layers.
- **vLLM** reads only the BF16 and the NVFP4 checkpoint. Two community projects serve the INT4 one on two RTX 3090:
  [tonyd2wild's plugin](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090) with Triton kernels and int8 activations
  (its GEMMs are the start of `fq4_kernels.py`), and
  [guilhermedemelocabral's conversion](https://github.com/guilhermedemelocabral/muse-glimmer-1.5-int4-vllm-ampere) to Marlin with
  bf16 activations, which takes 0.59 GiB more for repeated scales and corrections. Its measurements: against BF16, Meta's INT4
  has a lower perplexity in chats (-2.5 %) and a higher one in other text (+2.6 to +3.3 %); GSM8K 0.973 against 0.975; int8 activations
  cost 0.6 % perplexity in text against bf16 ones; retrieval up to 996k tokens 61/64.
- Third-party quantizations of BF16 that are closer to it (e.g. guilhermedemelocabral's W4, 17.0 GiB) do not leave room for 1M
  tokens and the drafter on one card.
- **Another engine on the RTX 3090:** [NInfer](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090), text only: greedy chat 162.5 t/s,
  code 253 t/s, prompts 2.5-2.6k t/s, 65536 tokens of context with the drafter.

### The first server

vLLM's image with a plugin ([`agx_ai/vllm/muse_glimmer`](../agx_ai/vllm/muse_glimmer)): Meta's repository as published, Triton GEMMs
with int8 activations, and an attention kernel of its own ([`kernels/attn_q4.cu`](kernels/attn_q4.cu)) for the 4-bit KV cache of the global
layers. One request at a time, 7 drafted tokens, prompt chunks of 2048 tokens:

| Chat | Code context of 6.4k / 32k: prompt | generation | Edits | Retrieval at 8k and 32k |
|---|---|---|---|---|
| 115 t/s | 1847 / 1751 t/s | 94 / 117 t/s | 161 t/s (with reasoning at the highest effort) | 87/88 |

**VRAM** of the server with 1M tokens of KV cache: 22.0 GiB at first, now 20290 MiB at rest, 20990 MiB with images and a video,
and 21434 MiB with an image of the largest size (4096 tokens):

| In RAM instead of the VRAM | Saves |
|---|---|
| The token embedding (int4) | 0.64 GiB |
| The weights of the vision tower, streamed layer by layer | 3.4 GiB |
| The RoPE table of 1M positions, of which a prompt chunk reads ~40 MB | 256 MiB |
| The weights of the vision adapter and the patch embedding | 138 MiB |
| The pixels and embeddings of images and videos | up to 2 GiB for a long video |
| (The vision tower's MLPs in chunks of 2048 patches, and 8192 instead of 16384 patches at once) | 0.9 GiB at the peak |

**The attention kernel** (13 layers with 32 heads and 2 KV heads of 128 dimensions), per layer on the RTX 3090:

| Version | 131072 keys, 2048 tokens | 1048576 keys, 8 tokens |
|---|---|---|
| bf16 tensor cores | 140 ms | 4.09 ms |
| Q K^T in int8, P V in fp16 per tile | 115 ms | 3.53 ms |
| and the columns of the shared memory swizzled by the row | **54 ms** | **1.66 ms** |

- On GeForce GPUs, fp16 and bf16 matrix products that are added in fp32 run at half rate, so int8 and fp16 sums are used.
- `ldmatrix` loads 8 rows. If they are 128 bytes apart (or a multiple), they are in the same memory banks and the load takes 8 times
  as long. Nsight Compute showed it as `short_scoreboard` stalls at the matrix products.
- Error against fp64: 2e-3 to 1e-2 of the output, of which most is the rounding of the output to bf16.
