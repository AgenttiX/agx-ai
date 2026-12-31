# Changelog

The results of earlier configurations and experiments, moved from [`README.md`](README.md) on 2026-12-21 so that it
describes only the current configuration. The sections are in the order in which they were in the README.

## HyperQwen's modes

HyperQwen's launcher has a few ready-made modes (`SPEC` and `CTX`). On this GPU, with the 21 GiB that the other
configurations of this GPU use too (which leaves ~1 GB free next to a desktop of up to 2.7 GiB):

| Configuration | Context | Chat | Gen. 6.4k / 32k / 100k | Edit (short / after 32k) | Prompt 6.4k / 100k | Peak VRAM |
|---|---|---|---|---|---|---|
| [`../vllm-rtx3090`](../vllm-rtx3090) (before) | 147456 | 86.3 | 79.6 / 66.7 / 40.5 | 107.1 / 89.0 | 1143 / 544 | 21056 MiB |
| `SPEC=dflash2 CTX=long` (HyperQwen's defaults) | 131072 | 133.2 | 118.7 / 95.7 / 78.7 | 290.8 / 266.7 | 1208 / 818 | 22160 MiB |
| The same with `EMBED_UVA=1` | 131072 | 133.1 | 118.6 / 95.5 / 78.5 | 290.0 / 266.3 | 1205 / 816 | 20960 MiB |
| `SPEC=mtp CTX=long EMBED_UVA=1` | 150000 | 105.9 | 102.3 / 96.9 / 80.8 | 146.5 / 137.6 | 1182 / 801 | 20968 MiB |
| **`SPEC=dflash2 CTX=long EMBED_UVA=1` + 32 GiB CPU KV cache (current)** | 139264 | 136.4 | 128.4 / 109.7 / 79.9 | 290.3 / 266.7 | 1223 / 822 | 21466 MiB |

The current row was measured with the default KV cache (131072 tokens of context, peak 21130 MiB with a 128k-token
prompt: 67.1 t/s, 753 t/s prompt processing). With the larger cache of the configuration, 136k tokens of context gave
70.9 t/s and 743 t/s (peak 21466 MiB), and a final check of the production container chat 134.0 t/s, 125.5 / 101.8 t/s
at 6.4k / 32k, edits 298.8 t/s (peak 21478 MiB). The chat test varies by ±10 % from run to run (the generated text and its
draft acceptance change), the depth test at 32k by about as much.

- **DFlash2** ([Inco's block drafter](https://inco.ai/blog/dflash2/)) drafts 7 tokens in one pass from hidden states
  of the target model, plus tokens copied from the context by HyperQwen's lookup drafting when the model reproduces
  its context. Coding agents do that a lot: edits repeat the code around the change. The `edit` test runs at
  290 t/s with it (97 % of the drafts accepted), twice as fast as with MTP. It also wins in chats and short contexts;
  at 32k-100k tokens of context, MTP is as fast.
- **The pth-flash-attn kernel** ([noon-at-cgn/pth-flash-attn](https://github.com/noon-at-cgn/pth-flash-attn), `PTH_FA=1`,
  HyperQwen's default for this mode on sm_86) reads the int8 KV cache for the target and the drafter. It is the main
  reason why the long contexts are faster than with the patched Triton attention of
  [`../vllm/v0.34.patch`](../vllm/v0.34.patch) (see [Combining the optimizations](#combining-the-optimizations)).
- **`EMBED_UVA=1`** keeps the int8 token embedding in pinned RAM (the GPU reads the rows of the prompt's tokens over
  PCIe): 1.2 GiB less VRAM, with no measurable cost. Without it, this mode would need 22.2 GiB.
- **The context**: the mode's default KV cache (5.58 GB, `KV_MEM`) holds 136429 tokens for 131072 tokens of context.
  The configuration uses 5.95 GB (146461 tokens) for 139264 tokens of context, which keeps the peak at 21466 MiB with
  a 136k-token prompt and with 4 agents at once. HyperQwen's launcher warns about more than its default; it is
  tuned for a 24 GB GPU without a desktop. Each DFlash2 sequence reserves recurrent-state pages for all of its 8
  verified tokens (MTP: 4), so its pool holds fewer tokens per GB than MTP's (178643 tokens in 6.37 GiB), and the mode
  allows 4 instead of 8 sequences.
- `SPEC=mtp CTX=long` (150000 tokens of context) has no fixed KV cache size by default; `GPU_UTIL=0.85` gave 6.37 GiB.
  `GPU_UTIL` is set to 0.85 in all variants: vLLM checks at startup that this share of the GPU is free, and the default
  of 0.93 would fail next to the desktop. With a fixed KV cache (`KV_MEM`), it has no other effect.
- **`INT8_ACT=int8`** (2026-10-26; W4A8 Marlin GEMMs with int8 activations for all linear layers): prompt
  processing is much faster, but generation slower, as the DFlash2 verify batches of 8 tokens are slower with the
  int8 GEMMs. It also needs ~0.7 GiB more VRAM (21274 MiB after loading with the mode's default KV cache, 131072
  tokens of context, against 20584 MiB without it), so the configuration's 5.95 GB KV cache would exceed the 21 GiB
  (a first run with it ran out of memory in a prompt, while a video player may also have taken VRAM), and HyperQwen
  measured +4 % perplexity (prose; code about the same). Not used: an agent's turn usually processes a few thousand new tokens after a cached prefix and
  then generates. One run:

  | | Chat | Gen. 6.4k / 32k / 100k | Edit | Prompt 6.4k / 32k / 100k |
  |---|---|---|---|---|
  | Current configuration | 136.4 | 128.4 / 109.7 / 79.9 | 290.3 | 1223 / 1066 / 822 |
  | `INT8_ACT=int8`, 131072 tokens of context | 40.4 (5.3-87.0) | 95.9 / 87.3 / 85.7 | 235.4 | 1504 / 1737 / 1136 |

- Not tested: `DFLASH_TOKENS=15` ("reproduction mode", 16 instead of 8 verified tokens per step while the lookup
  drafting fires: HyperQwen measured +50 % when reproducing a document, but -3 to -20 % in mixed long-context work),
  which needs the FlashAttention-2 FP8 or Triton int8 KV cache instead of pth-flash-attn and leaves less context;
  `CTX=huge` (KVarN 4/2-bit KV cache, 240k tokens, about half the speed past 100k); `PREFILL_ATTN=int8` (HyperQwen:
  within a few percent either way without `INT8_ACT`).
- **Other programs on the GPU**: the configuration leaves ~1-2 GiB free next to the desktop. Opening a video player
  crashed a test server of this image (2026-10-26); the container restarts by itself.

## Concurrent agents

Each agent had its own 16k- or 32k-token code context already in the prefix cache (as for an agent's next turn), and
all agents asked their question at the same time (512 tokens each, one run per point;
[`../agx_ai/benchmark/vllm/concurrent_agents.py`](../agx_ai/benchmark/vllm/concurrent_agents.py)). DFlash2 ran with the CPU KV cache
(40 GiB at 16k, 32 GiB at 32k), MTP without it:

| Agents x context | DFlash2 (current), per agent | in total | MTP (`SPEC=mtp CTX=long`), per agent | in total |
|---|---|---|---|---|
| 1 x 16k | 99.8 t/s | | 115.4 t/s | |
| 2 x 16k | 103.4 t/s | 131 t/s | 91.2 t/s | 124 t/s |
| 4 x 16k | 57.0 t/s | 147 t/s | 79.8 t/s | 182 t/s |
| 1 x 32k | 113.2 t/s | | 105.6 t/s | |
| 2 x 32k | 86.1 t/s | 124 t/s | 91.5 t/s | 130 t/s |
| 3 x 32k | 82.4 t/s | 106 t/s | 47.4 t/s (two contexts computed again: 26 and 34 s to the first token) | 38 t/s |

DFlash2 is as fast as MTP for 1-2 agents (and twice as fast in edits), MTP is faster for 4. With 3 x 32k, MTP had lost
two of the three cached contexts although they fit in its pool; the current configuration got the third one back from
the CPU KV cache (9.3 s to the first token).

## Combining the optimizations

Which optimizations of HyperQwen and of this repository could be combined:

| Optimization | From | Combined | Result |
|---|---|---|---|
| pth-flash-attn kernel for the int8 KV cache | HyperQwen | **in [`../vllm`](../vllm)'s image** (built from its source, on x86-64) | our Qwen3.8-27B configuration: 100k tokens of context 40.5 -> 69.1 t/s, 32k 66.7 -> 80.4 t/s, prompt processing at 100k 544 -> 794 t/s |
| Recurrent state in FP16 (`mamba-ssm-cache-dtype: float16`) | HyperQwen | **in [`../vllm-rtx3090`](../vllm-rtx3090)'s Qwen3.8-27B configuration** | 6.5 % more tokens in the same KV cache (158480 -> 168848), context 147456 -> 155648; the speed is unchanged within the noise |
| CPU KV offloading | this repository | **in this configuration** | a 25k-token conversation evicted from the GPU: 1.8 s instead of 21 s |
| Split-KV Triton attention for MTP and larger prefill blocks on sm_86 ([`../vllm/v0.34.patch`](../vllm/v0.34.patch)) | this repository | not needed | pth-flash-attn is faster at long contexts (69 vs 41 t/s at 100k with our configuration) |
| Int4 embedding and lm_head (JRamirez-UAB's checkpoint) | this repository | not needed | HyperQwen has an int4 lm_head and keeps the int8 embedding in RAM (`EMBED_UVA`), which saves more VRAM |
| DFlash2 with lookup drafting, MTP draft vocabulary, sampler and Marlin patches | HyperQwen | not ported | they need most of HyperQwen's 50 patches; using its image is simpler than porting them |

So the main optimizations of both sides combine: HyperQwen's DFlash2, lookup drafting and pth-flash-attn kernel
with this repository's CPU KV offloading here, and HyperQwen's kernel and FP16 recurrent state in
[`../vllm`](../vllm)'s image and [`../vllm-rtx3090`](../vllm-rtx3090)'s Qwen3.8-27B configuration. That configuration
stays useful as the stock-vLLM alternative and for 4 agents at once (MTP, 4 sequences), but this one is faster for
the use case. Our Qwen3.8-27B configuration with each step (same tests as above):

| Our configuration ([`../vllm`](../vllm) image) | Context | Chat | Gen. 6.4k / 32k / 100k | Edit (short / after 32k) | Prompt 6.4k / 32k / 100k |
|---|---|---|---|---|---|
| Triton attention with the fix of [`../vllm/v0.34.patch`](../vllm/v0.34.patch) (before) | 147456 | 86.3 | 79.6 / 66.7 / 40.5 | 107.1 / 89.0 | 1143 / 867 / 544 |
| pth-flash-attn (copied from HyperQwen's image) | 147456 | 81.2 | 90.6 / 80.4 / 69.1 | 107.8 / 100.7 | 1212 / 1042 / 794 |
| pth-flash-attn (built from its source) + FP16 recurrent state (current) | 155648 | 82.8 | 83.4 / 79.4 / 66.3 | 112.2 / 102.9 | 1209 / 1054 / 812 |

The chat and the 6.4k depth test vary by up to ±10 % between runs. The pth-flash-attn backend worked with this
repository's CPU KV offloading in both images.

## Vision tower on the Radeon VII (2026-11-23)

The Radeon VII in the same computer is idle in this configuration (a draft model there would be slower than none, see
[`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#draft-model-on-the-cpu-or-the-radeon-vii)), so the vision
tower now runs there:

- [`rvii_vision/server.py`](../agx_ai/vllm/hyperqwen/rvii_vision/server.py): transformers' `Qwen3VLVisionModel` in FP16 on the Radeon VII
  (gfx906 has fast FP16, but no fast BF16), served over a Unix socket in a shared volume. It runs in the ROCm image of
  [`../vllm-radeon-vii`](../vllm-radeon-vii) with the script mounted (the `rvii-vision` service of
  [`docker-compose.yml`](docker-compose.yml)), so no image of its own is needed. The patch embedding (a `Conv3d` whose
  kernel equals its stride) is computed as the equivalent GEMM: MIOpen ran the `Conv3d` with a naive kernel, 2.0 of
  3.1 s for a 1-megapixel image. A warm-up at startup compiles the kernels (the first image took 2.8 instead of 1.1 s).
- [`cpu_vision.py`](../agx_ai/vllm/hyperqwen/cpu_vision.py) with `QWEN38_VISION_DEVICE=rvii`: the normalized pixels go to the service in FP16
  and the embeddings come back in BF16. If the service is not running or fails, the CPU computes the tower as before
  (tested: the request takes the CPU's time, and the log says why).
- It needs ~1.5 GiB of the Radeon VII at rest and up to ~4.4 GiB while encoding a 1-megapixel image, so
  [`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii) with a smaller model, or nothing else, can run next to it; the
  Qwen3.8-Flash-Next configuration needs the whole Radeon VII for its experts.

| 1-megapixel image (3888 patches) | Vision tower | Prompt of the request (1033 tokens) |
|---|---|---|
| CPU, FP32, 32 threads (before) | 5.9 s | ~7.5 s |
| Radeon VII, FP16 | 1.1 s | 1.7 s |

The embeddings differ from the CPU's FP32 ones by 1.0 % (relative norm; mean cosine similarity 0.99999, minimum 0.9995),
the precision of FP16. The answer about a generated test image (its text and the colors and positions of two shapes)
was correct, and the text answers of `chat_stream.py` 8/8. The peak VRAM of the RTX 3090 in the chat and image tests was 21140 MiB
(not compared with the CPU tower's image peak of ~21630 MiB, which was measured with long prompts too).

## GPU unlock

On 2026-10-31, with [gpu-unlock](../nvidia-unlock/README.md) 2.0.0 enabled (FP16/BF16 tensor-core math with FP32
accumulation at the full rate instead of the half rate of GeForce cards), the production container with the same
image and settings, measured once with the same tests (`--tests chat depth edit --repeat 2 --depth 6400 32000 100000
128000 --edit-depth 0 32000`, label "z2e vllm-rtx3090-hyperqwen with gpu-unlock 2.0.0"), against the run of
2026-10-26 before the unlock:

| | Chat | Gen. 6.4k / 32k / 100k / 128k | Edit (short / after 32k) | Prompt 6.4k / 32k / 100k / 128k | Peak VRAM |
|---|---|---|---|---|---|
| Before (2026-10-26) | 136.4 | 128.4 / 109.7 / 79.9 / 67.1 | 290.3 / 266.7 | 1223 / 1066 / 822 / 753 | 21130 MiB |
| **With the unlock** | 123.8 | 111.2 / 97.0 / 88.9 / 75.7 | 284.3 / 282.7 | **1713 / 1551 / 1247 / 1136** | 21500 MiB |
| Change | -9 % | -13 % / -12 % / +11 % / +13 % | -2 % / +6 % | **+40 % / +45 % / +52 % / +51 %** | |

- **Prompt processing is 40-52 % faster**, the more the longer the context: the W4A16 Marlin GEMMs and the attention
  of the prefill run on the FP16 tensor cores. The time to the first token of a 100k-token prompt falls from 122 s to
  80 s. The edit after 32k tokens of context gets a faster prompt (1589 vs 1056 t/s) as well.
- **Generation did not get faster at short contexts.** It is limited by the memory bandwidth, which the unlock does not
  change. The lower chat and 6.4k/32k figures are within the variation between days: the runs of 2026-10-28
  (before the unlock) gave chat 119.2-119.5 t/s and 102.3-110.3 / 82.3-90.5 t/s at 6.4k / 32k, i.e. the same as or
  lower than now. The generation at 100k and 128k (+11-13 %) is higher than on either earlier day, probably because the attention over
  the long KV cache in DFlash2's 8-token verify batches is partly compute-bound.
- The peak VRAM (21500 MiB) is the same as in the runs of 2026-10-28 (21478-21500 MiB).

## Base image of 2026-11-03 (vLLM 0.32.0)

On 2026-11-11, the base image was updated from HyperQwen's commit `ce9615c` (vLLM 0.31.0) to `6ab9bd0` (vLLM 0.32.0),
and [`hyperqwen-vision.patch`](hyperqwen-vision.patch) and [`cpu_vision.py`](../agx_ai/vllm/hyperqwen/cpu_vision.py) were ported (see
[Images and videos](README.md#images-and-videos)). Both images measured back to back with the GPU unlock, the same settings and
the same tests as above (`--tests chat depth edit --repeat 2 --depth 6400 32000 100000 128000 --edit-depth 0 32000`):

| | Chat | Gen. 6.4k / 32k / 100k / 128k | Edit (short / after 32k) | Prompt 6.4k / 32k / 100k / 128k | Peak VRAM |
|---|---|---|---|---|---|
| `ce9615c` (vLLM 0.31.0) | 136.0 | 120.3 / 96.1 / 71.9 / 58.6 | 254.7 / 238.7 | 1852 / 1596 / 1220 / 1104 | 21500 MiB |
| `6ab9bd0` (vLLM 0.32.0) | 121.3 | 118.6 / 103.7 / 85.7 / 65.6 | 259.2 / 231.8 | 1732 / 1538 / 1144 / 1025 | 21458 MiB |

- Prompt processing is 4-7 % slower with the new base image, consistently at all depths.
- Generation is within the run-to-run variation, which is large with DFlash2 (the draft acceptance differed by up to
  5 percentage points between the runs): faster at 32k-128k tokens of context, slower in chat (median 114.5 vs 123.5
  t/s), equal in edits.
- The KV cache holds 143870 instead of 146461 tokens with the same `KV_MEM`, still enough for the 139264 tokens of
  context. Text answers (8/8 in `chat_stream.py`) and image input with the vision tower on the CPU work.

## Base image of 2026-11-10 (vLLM 0.33.0)

On 2026-11-23, the base image was updated from HyperQwen's commit `6ab9bd0` (vLLM 0.32.0) to `3d6c954` (2026-11-10,
the newest; HyperQwen's port to vLLM 0.33.0 and ~95 commits of fixes). [`hyperqwen-vision.patch`](hyperqwen-vision.patch)
applies unchanged. The prepared model (`~/.cache/vllm-models/hyperqwen`) works as it is. Both images with the same
settings, measured with the GPU unlock and the same tests as above (`--tests chat depth edit --repeat 2 --depth 6400
32000 100000 128000 --edit-depth 0 32000`); the new image twice:

| | Chat | Gen. 6.4k / 32k / 100k / 128k | Draft acceptance at depth | Edit (short / after 32k) | Prompt 6.4k / 32k / 100k / 128k | Peak VRAM |
|---|---|---|---|---|---|---|
| `6ab9bd0` (vLLM 0.32.0) | 136.9 | 130.4 / 120.0 / 100.4 / 85.7 | 31.5 / 32.4 / 34.4 / 31.1 % | 273.9 / 270.3 | 1857 / 1603 / 1238 / 1130 | 21364 MiB |
| `3d6c954` (vLLM 0.33.0) | 137.8 | 117.0 / 115.4 / 88.6 / 77.6 | 27.0 / 30.2 / 28.6 / 28.2 % | 269.6 / 269.6 | 1850 / 1611 / 1238 / 1133 | 21430 MiB |
| `3d6c954`, again | 137.9 | 117.2 / 115.8 / 89.6 / 78.8 | the same | 275.3 / 270.8 | 1858 / 1646 / 1254 / 1129 | 21428 MiB |

- **The engine is as fast:** the generation at depth is lower only because the seeded sampling generated other text,
  whose drafts were accepted less often (the same in both runs of the new image). Per verify step (generation /
  (1 + 7 x acceptance)), the old image made 40.7 / 36.7 / 29.5 / 27.0 steps per second at 6.4k / 32k / 100k / 128k,
  the new one 40.5 / 37.1 / 29.5 / 26.1. Chats, edits, prompt processing, the KV cache (143870 tokens for the same
  `KV_MEM`) and the VRAM are the same.

## Base image of 2026-12-11 (vLLM 0.34.0)

On 2026-12-11, the base image was updated from HyperQwen's commit `3d6c954` (vLLM 0.33.0) to `a174374` (the newest; 232
commits, with HyperQwen's port to vLLM 0.34.0, whose changes are in its `docs/vllm-0.34.md`). The prepared model works as it
is. The image has
the tag `v0.34`: [`../vllm-rtx-a4000`](../vllm-rtx-a4000) uses the tag `latest`, which stays on the last build with vLLM 0.33.0
until the update is tested there (two GPUs, the vision tower on the CPU). Two things had to change here:

- **The vision patch had no effect at first.** vLLM 0.34 runs Qwen3.5/3.8 on CUDA from a new file
  (`vllm/models/qwen3_5/nvidia/model.py`), and [`hyperqwen-vision.patch`](hyperqwen-vision.patch) changed the old one: it
  applied without an error, but the vision tower was on the RTX 3090 again (peak 22156 instead of 21448 MiB, images in 0.7 s).
  The patch is now for the new file.
- The launcher's refusal of CPU KV offloading with `PTH_FA=1` is written differently, so the `sed` of
  [`docker-compose.yml`](docker-compose.yml) too.

Quick comparison, back to back, with the vision tower on the Radeon VII:

| KV cache | Image | Chat | Code context of 32k | Edits | Prompt of 32k | Image of 1280x960 | Peak VRAM |
|---|---|---|---|---|---|---|---|
| int8 | `3d6c954` | 134.8 | 149.2 | 324.6 | 1704 | 1.76 s | 21448 MiB |
| | `a174374` | 135.1 | 117.9 | 330.2 | 1694 | 1.71 s | 21250 MiB |
| int4 | `3d6c954` | 132.9 | 127.7 | 313.2 | 1680 | 1.76 s | 21422 MiB |
| | `a174374` | 137.4 | 136.7 | 318.0 | 1685 | 1.70 s | 21266 MiB |

- **The engine is as fast.** The code context differs by the accepted drafts of one sampled text. Over 60 sampled answers per
  image (int8; mean ± standard error): chat 137.6 ± 4.2 and 136.3 ± 4.2 t/s (3.33 and 3.29 tokens per step, 24.1 ms per step
  in both), code context of ~30k tokens 119.8 ± 1.7 and 120.9 ± 2.0 t/s (3.19 and 3.18 tokens, 26.4 and 26.2 ms).
- ~200 MiB less VRAM. The KV cache holds 143661 (int8) and 279887 (int4) tokens instead of 143870 and 281001, as vLLM 0.34
  rounds the block size up to 64 tokens: still enough for the contexts.
- Quality: the same 44 of 44 retrieval answers with the int8 cache (mean KLD 0.0003), 43 of 44 with int4 (0.0022), although the
  launcher now keeps the Gated DeltaNet state in BF16 instead of FP16.
- The Terminal-RSI-27B variant was not tested, as its checkpoint is no longer on the computer. It uses the same image and
  settings.

## Base image of 2026-12-14 (tag `5db33c8`)

On 2026-12-15, the base image was updated from HyperQwen's commit `a174374` to `5db33c8` (2026-12-14, the newest, still
vLLM 0.34.0; 46 commits, for Qwen3.8 only a fix of the tool-call grammar (xgrammar#1004) and `VISION_IMAGES`), the tag
`5db33c8` that [`../vllm-rtx-a4000`](../vllm-rtx-a4000/changelog.md#vllm-v035-hyperqwen-5db33c8-and-peer-to-peer-2026-12-14)
has used since 2026-12-14. The [`Dockerfile`](Dockerfile) takes the base image as the build argument `HYPERQWEN`, now
`5db33c8` by default, and the workflow builds only that tag; the tag `v0.34` (`a174374`) stays in the registry as it is.
Upstream built `5db33c8` twice on 2026-12-14 (the index digests `dce64983...`, pinned here, and `1f9558ac...`, the tag
`sha-5db33c8` and `latest` now): their layers are the same, only the metadata differs. Both patches of this directory
apply unchanged. It refuses a `MAX_LEN` whose 8 look-ahead positions of DFlash2 would go beyond the drafter's 262144
positions; the 139264 and 262128 tokens here are not affected.

Quick comparison, back to back, with the vision tower on the Radeon VII
(`bench_http.py --tests chat depth edit image --depth 32000 --long-requests 1 --repeat 1 --chat-n-predict 256`,
`quality_http.py --tests retrieval --depth 8000 --logprobs 20`):

| KV cache | Image | Chat | Code context of 32k | Edits | Prompt of 32k | Image of 1280x960 | Peak VRAM | Retrieval |
|---|---|---|---|---|---|---|---|---|
| int8 | `a174374` | 133.9 | 117.2 | 327.6 | 1688 | 1.77 s | 21250 MiB | 42/44 |
| | `5db33c8` | 129.5 | 115.4 | 322.9 | 1657 | 1.75 s | 21250 MiB | 42/44, the same answers (mean KLD 0) |
| int4 | `a174374` | 134.5 | 133.8 | 310.9 | 1643 | 1.75 s | 21266 MiB | 39/44 |
| | `5db33c8` | 134.4 | 133.1 | 310.7 | 1642 | 1.75 s | 21266 MiB | 39/44, the same answers (mean KLD 0) |

- **The same engine.** The answers and the log-probabilities are identical, the draft acceptance is the same to the
  decimal, and so are the KV cache (143661 and 279887 tokens) and the peak VRAM. The int8 pair differs by 1.5-3 % (the
  first run of the session), the int4 pair by under 0.5 %.
- **Tool calls:** a forced call of a tool without parameters returned `{}` (3 of 3) with both images, and a call with a
  parameter the right argument: the old image did not invent arguments in this test either.
- The Terminal-RSI-27B variant uses the same image and settings; not tested, as its checkpoint is not on the computer.
