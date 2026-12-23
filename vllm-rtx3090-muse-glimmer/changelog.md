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

### CUDA kernels for the weights

[`kernels/gemm_q4.cu`](kernels/gemm_q4.cu) replaced the Triton GEMMs. The matrices of all 52 layers, with 8 tokens (a decode step) and 2048
(a prompt chunk):

| Version | 8 tokens | 2048 tokens |
|---|---|---|
| Triton, int8 activations | 25.7 ms | 996 ms |
| Triton, bf16 activations | 31.5 ms | 1990 ms |
| CUDA, first version | 23.0 ms | 878 ms |
| Weights read ahead by chunks instead of groups: 58 instead of 84 registers, so that all blocks of a layer run at once | 20.9 ms | |
| Prompts: prefetching into the L1 cache, blocks of 64 tokens and 128 outputs | | 728 ms |
| Centered codes and the offsets in a small matrix product of their own | **20.1 ms** | **710 ms** |

- In a CUDA graph, i.e. without the host's launches between the kernels, the decode step takes 17.0 ms. The memory delivers
  825-870 GB/s in a plain read, so ~16 ms is the limit.
- The int8 tensor cores reach 283 TOPS in a loop of matrix products alone, i.e. 364 ms per prompt chunk. Under the real load, the
  GPU reaches its power limit of 350 W and runs at 1410-1515 MHz instead of 1695-1900. Without the scaling step per group of
  columns the kernel took 617 instead of 800 ms, which led to the last row of the table.
- **Tried without success:** larger blocks (128 tokens, or 256 outputs in four passes), which halve the traffic to the L2 cache but
  need the registers of two blocks (774-1130 ms); prefetching 1 to 4 chunks ahead (within 5 %).
- **A bug that the timings did not show:** the ring of prefetched weights had 3 places for groups of 4 chunks, so all but the
  first group used wrong weights, and the server produced garbage. `bench_kernels.py` now checks every shape of the model.

The GPU time of a decode step in the server (7 drafts, before the drafter used the CUDA kernels) was 25.0 ms: 17.8 ms for the
weights of the model, 3.1 ms for those of the drafter, 1.4 ms for the quantization of the activations (210 launches), 0.5 ms
for the sliding layers' attention and 0.25 ms for the global one. The GPU waited 0.1 ms. A prompt chunk of 2048 tokens takes 843 ms
at ~10k tokens of context, of which 703 ms are the weights.

### Speculative decoding

The table is in the [README](README.md#speculative-decoding). In addition: a minimum match of 10 instead of 6 tokens for the drafts from
the context gave the same (chat 153, edits 532 t/s).

Four requests at once, `concurrent_agents.py --depth 8000 --max-tokens 400`, in total (per agent):

| Drafts with 3-4 requests | 1 agent | 2 agents | 4 agents |
|---|---|---|---|
| 3 (16 tokens per step) | 204 (238) t/s | 215 (129) t/s | 274 (91) t/s |
| **7** (32 tokens per step) | 204 (238) t/s | 211 (122) t/s | 283 (102) t/s |

120 of 120 prompts with a code to repeat were answered correctly with 4 at once.

### Skipping keys that do not matter

In the attention kernel, a tile of 64 keys is skipped after the scores if none of the 16 heads of a token has a score above 2^-28 of
its largest one so far. The keys are read from the latest to the oldest, after the first tile. In real code, prompts of 100k tokens were
only 2 % faster (1841 instead of 1802 t/s): one of the 16 heads usually needs the tile.

### 1M tokens of context

`quality_http.py --tests retrieval --depth 1030000` with the default prefix cache settings (prompts of 1031240 tokens, the
lowest reasoning effort). The first prompt took 31 min (~550 t/s on average; ~710 t/s at 400k tokens), and the questions
after it 6-16 s each with their reasoning.
The server's peak VRAM was 21126 MiB. At the end the GPU was at 88-89 °C and lowered its clock because of the temperature.

| | Single facts | Two facts to combine |
|---|---|---|
| Answers of up to 512 tokens | 32/32 | 6/12 (the other 6 were cut off during the reasoning) |
| The 6 repeated with up to 4096 tokens | | 3 right, 3 wrong: **9/12** |

### Another question about the same text missed the prefix cache

In that test, the second question computed the whole prompt again, for 31 min. vLLM's `prefix-cache-retention-interval` is 0 by
default: the layers with a sliding window and the drafter keep only what a prompt that continues the previous one needs, i.e.
the 2048 tokens before its end. A question that was one block of the drafter (16 tokens) shorter needed a block before
those, and then there was no other place to continue from. Conversations that grow were not affected.

Reproduced with a cache of 940 MB, which prompts of 28k-36k tokens fill as much as 1M tokens fill the normal one: a long
question about a text, answered with 600 tokens, and then a shorter question about the same text.

| Setting | Second prompt 2 tokens shorter | 37-177 tokens shorter | Tokens from the cache |
|---|---|---|---|
| 0 (the default) | 11 of 13 had a hit | 0 of 7 | the last multiple of 1280, or nothing |
| **20480** | 2 of 2 | 5 of 5 | 20480 of 27.7k-34.7k |

More KV cache (1340 MB) did not help, nor did a longer tail of the drafter in the plugin, as the setting also decides what is
kept of it. Keeping everything (`None`) was not used: then the sliding layers of one long prompt would push all other
conversations out of the cache.

### The final configuration

The image `ghcr.io/agenttix/agx-ai/vllm-muse-glimmer` built from this commit, 1M tokens of context and 4 requests:

| | Prompt | Generation |
|---|---|---|
| Chat, 12 requests | | 158 t/s |
| Code context of 6.4k tokens, 3 requests | 2369 t/s | 187 t/s (137-257) |
| Code context of 32k tokens, 3 requests (one in another run) | 1998 t/s (2225) | 135 t/s, 107-156 (146) |
| Code context of 100k tokens, one request | 1822 t/s | 109 t/s |
| Edits, 3 requests (one in another run) | 1522 t/s (1840) | 489 t/s, 431-532 (397) |
| 1 / 2 / 4 agents with 8k tokens, in total | | 198 / 197 / 268 t/s |

Retrieval 88/88 at 8k and 32k tokens. An image, 4 images, a video, an image of the largest size (4257 tokens, 3.7 s) and a tool
call were right. VRAM of the server 21130 MiB, and 21710 MiB with the largest image. RAM 17.2 GiB.

Retrieval with 1.03M tokens (`--depth 1030000 --answer-tokens 4096`) in 39 min: **41/44**, i.e. all 32 single facts and 9 of 12
pairs, with the same 3 wrong answers as before. The first question took 31 min, the second one 27 s, and most of the
others 6-12 s. In all, 1.07M tokens were computed for the 44 prompts; with the default `prefix-cache-retention-interval`, it
was 2.08M for the first two.
