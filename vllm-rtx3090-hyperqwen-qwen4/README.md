# HyperQwen: Qwen4-35B-A3B on the RTX 3090 of agx-z2e

The Qwen4 track of [HyperQwen](https://github.com/syv-ai/HyperQwen) (a patch series for vLLM 0.35, a re-quantized
checkpoint with an int8 n-gram table and int4 GDN projections, and its own launcher) for Qwen4-35B-A3B on the RTX 3090,
for up to 4 requests at once, with images and videos, and with the routed experts of some layers on the Radeon VII. The image
of this directory is HyperQwen's with the Radeon VII hooks of [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md)
([The Radeon VII](#the-radeon-vii-2026-12-15)); the routed experts of the checkpoint are replaced with int4 ones, so
that it fits next to the desktop. The default of agx-z2e for `uv run agx-ai start` since 2026-12-15 (before:
`../vllm-rtx3090-qwen4`). The same port (9931), model name (`Qwen/Qwen4-35B-A3B`) and API key as `../vllm-rtx3090-qwen4`.

| Configuration | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| **Default** since 2026-12-16 ([`docker-compose.yml`](docker-compose.yml)): Qwen4-35B-A3B, HyperQwen's checkpoint (`syvai/Qwen4-35B-A3B-HyperQwen`) with the int4 routed experts of [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md#checkpoint), FP8 KV cache with the attention K/V in 12 GiB of RAM (`HOST_KV`), the routed experts of layers 0-4 on the Radeon VII, MTP head with up to 6 drafted tokens per step and request (fewer with 3-4 requests), up to 4 requests at once ([below](#several-requests-at-once-2026-12-17)); images and videos with the vision tower on the RTX 3090, its weights in RAM ([below](#1m-tokens-next-to-the-embedding-model-and-the-reranker-2026-12-16)) | 1048576 | RTX 3090: 20536 MiB with a 1031719-token prompt of code, 64 images and a video next to short requests (23708 MiB with a desktop of 3.1 GiB); Radeon VII: 2.4 GiB (13.8 GiB with the embedding model and the reranker of [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md), which `uv run agx-ai start` starts too) | ~51 GiB | chat 267 t/s; 291 / 309 / 275 t/s at 6.4k / 32k / 100k; edits 540 t/s; 1 / 2 / 3 / 4 concurrent agents 245 / 344 / 417 / 508 t/s in total | 6250-6530 t/s at 6.4-120k, ~2860 t/s over a 1024687-token prompt while other requests are answered (6.0 min); an image in 0.44 s | the model's maximum context; 4 requests at once, which share 1142697 tokens of KV cache; a returning 50k-token conversation in 0.31 s; retrieval 85/88 at 8k and 32k tokens (125/132 up to 900k with the layers 0-3). llama.cpp is much slower ([`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#qwen4-35b-a3b): chat 103 t/s) |
| **`512k`** ([`docker-compose.512k.yml`](docker-compose.512k.yml), the default until 2026-12-16): the same with the attention K/V in 6 GiB of RAM and no experts on the Radeon VII | 524288 | RTX 3090: 21344 MiB with a 511719-token prompt of code, 64 images and a video (23884 MiB with the desktop); Radeon VII: nothing (11.5 GiB for the embedding model and the reranker of [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md), which `uv run agx-ai start` starts too, 4.5 GiB free) | ~42 GiB (33.2 GiB of shared memory, the n-gram table and the K/V pool, 9.1 GiB of process memory) | chat 292 t/s; 297 / 316 / 274 t/s at 6.4k / 32k / 100k tokens of context; edits 578 t/s | 6160-7010 t/s at 6.4-100k, 4823 t/s over a 522788-token prompt; an image in 0.33 s, a 10-s video in 2.0 s | one request at a time; needs a desktop of at most ~2.5 GiB of VRAM: with 3.1 GiB on 2026-12-17 it ran out of memory at the start; a returning 50k-token conversation in 0.29 s; leaves the Radeon VII to [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md). Against ../vllm-rtx3090-qwen4's former default (1M, Radeon VII) on 2026-12-15, without vision: chat +33 %, generation at 6.4-100k +19-23 %, edits +68 %, prompts 0 to -22 % ([Comparison](#comparison-with-vllm-rtx3090-qwen4-2026-12-15)). llama.cpp is much slower ([`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md#qwen4-35b-a3b): chat 103 t/s) |
| **`rvii-1m`** ([`docker-compose.rvii-1m.yml`](docker-compose.rvii-1m.yml)): the same with the routed experts of layers 0-19 on the Radeon VII and an NVFP4 KV cache of 8 GB on the RTX 3090, MTP with up to 7 drafted tokens, prefix caching on the card | 1048576 | RTX 3090: 20112 MiB with a 1047076-token prompt; Radeon VII: up to 12.3 GiB | ~37 GiB (estimated: the n-gram table of 32 GiB and the processes, no K/V pool) | chat 269 t/s; 265 / 264 / 269 t/s at 6.4k / 32k / 100k; edits 538 t/s | 5020-5220 t/s at 6.4-100k, 3625 t/s over a 1047076-token prompt (4.8 min); an image in 1.45 s, a 10-s video in 6.0 s | the model's maximum context; not next to an embedding server on the Radeon VII; retrieval 124/132 (mean KLD 0.018 against the default) |

## Comparison with `../vllm-rtx3090-qwen4` (2026-12-15)

Same day, the same tests one after the other (`bench_http.py --tests chat depth edit prompt --depth 6400 32000 100000
--long-requests 1 --repeat 1 --chat-n-predict 256 --prompt-tokens 120000`, `quality_http.py --tests retrieval
--depth 8000 32000 --logprobs 20`), each server alone on the GPUs:

| Configuration | Context | Chat | Generation at 6.4k / 32k / 100k | Edits | Prompt 6.4k / 32k / 100k / 120k | Peak VRAM | Retrieval |
|---|---|---|---|---|---|---|---|
| **This one** (prompts in chunks of 2048 tokens; chat with `--repeat 2`, a later run with a 522788-token prompt instead of 120k) | 524288 | **305.2** | **284.8 / 309.2 / 285.4** | **575.8** | 6952 / 6772 / 6117 / - | 21276 MiB (522788 tokens) | **85/88** |
| This one with the launcher's chunks of 4096 tokens | 524288 | 312.3 | 305.4 / 325.9 / 290.3 | 579.3 | 5064 / 7614 / 7009 / 7137 | 21702 MiB | 84/88 |
| [`vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md), the default (1M tokens, experts of 29 layers on the Radeon VII) | 1048576 | 228.7 | 231.9 / 259.2 / 240.0 | 343.1 | 6949 / 7790 / 7817 / 7976 | 21204 MiB | 80/88 |
| [`vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md), 129024 tokens, the RTX 3090 alone | 129024 | 277.4 | 290.0 / 301.9 / 284.4 | 405.4 | 7861 / 7800 / 7617 / 8130 | 21272 MiB | 81/88 |

- **Generation** (the final setting): against the default, +33 % in chat, +19-23 % deep in the context and +68 % in
  edits; against the 129k configuration, +10 % in chat, the same at depth (-2 to +2 %, within the noise: the two runs of
  this one differ by 7 % at 6.4k) and +42 % in edits. The MTP head drafts up to 6 tokens a step with `HOST_KV`
  (3 in `../vllm-rtx3090-qwen4`), adapted to how the drafts fare, with HyperQwen's own kernels (int8 dense layers, int4
  GDN projections, the sparse attention's decode kernels).
- **Prompts** are 0-22 % slower than the default's and 12-20 % slower than the 129k configuration's; 7-9 % of it is the
  chunk of 2048 tokens (below).
- With the benchmark's default of 3 long requests per depth and `--repeat 2` (the final setting, a separate run): chat
  297.4, generation 304.6 / 322.4 / 278.9 t/s, edits 582.6 t/s, prompts 6251 / 6579 / 6324 t/s, peak 21108 MiB. The
  production configurations were measured with 1 long request, so this row is not in the table.
- **Quality:** the checkpoints differ (NVFP4-derived dense and int8 parts against GPTQ int4), so the log-probabilities
  cannot be compared; retrieval found 84-85 of 88 answers here against 80-81 there (the 12 two-step lookups at 8k
  differ: 8-9 against 6-7). HyperQwen measured QA 64/65 with int4 experts (NVFP4: 65/65).
- **Not here at the time:** images and videos (since [the Radeon VII](#the-radeon-vii-2026-12-15): the vision tower
  there; the comparison above is without it, as G's text speeds are the same), more than 524288 tokens (since then
  `rvii-1m`) (`MODE=mtp` with `HOST_KV`
  stops there), two requests at a time, and
  HyperQwen's drafting from the request's own text (`spec-lookup`, edits at 1180-2020 t/s in its own measurements),
  which the launcher turns off with `HOST_KV`.

## The Radeon VII (2026-12-15)

The image of this directory ([`Dockerfile`](Dockerfile)) adds to HyperQwen's image what
[`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md) uses the Radeon VII for:

- **Routed experts:** `rvii.py` of [`../vllm-rtx3090-qwen4/qwen4.patch`](../vllm-rtx3090-qwen4/qwen4.patch) (taken
  from there at the build) and a hook in HyperQwen's MoE block ([`hyperqwen-rvii.patch`](hyperqwen-rvii.patch)): for the
  layers of `QWEN4_RVII_LAYERS`, the RTX 3090 computes the router and the shared expert, and the expert worker of
  [`../vllm-rtx3090-qwen4/rvii_experts`](../vllm-rtx3090-qwen4/rvii_experts/README.md) (its image unchanged) the routed
  experts, over shared memory. The worker's packed experts are those of the same GPTQ checkpoint as the int4 experts
  here. With `QWEN4_RVII_CHECK` the worker's output matched vLLM's own experts to 1.0-1.25e-2 of the output's range in
  all 40 layers (production: 2e-3 to 1e-2, the 8-bit activations of the worker's prefill). The patch also frees the
  offloaded experts on the RTX 3090 right after the main model's weights are processed, instead of at the first
  forward pass: otherwise the conversion of the MTP drafter's NVFP4 experts ran out of memory next to the desktop.
- **Vision tower:** `cpu_vision.py` of [`../agx_ai/vllm/hyperqwen`](../agx_ai/vllm/hyperqwen) and its hooks (also in
  `hyperqwen-rvii.patch`): with `QWEN38_VISION_DEVICE=rvii` the tower runs in the `rvii-vision` service on the Radeon VII
  (as in `../vllm-rtx3090-qwen4`), its inputs stay on the CPU, and it takes no VRAM of the RTX 3090. HyperQwen's own
  `VISION=1` runs it on the RTX 3090 (0.9 GiB). Since 2026-12-16 the API server encodes the media before the engine
  gets the request, and the tower can also run on the RTX 3090 with its weights in RAM
  ([below](#images-next-to-other-requests)).

Every variant serves images and videos (up to 64 images of 1 megapixel and one video of 64 frames and 12.6 megapixels
per request, as `../vllm-rtx3090-qwen4`).

**CUDA graphs and the experts on the Radeon VII** (as of 2026-12-15; since 2026-12-17, graphs of up to 256 tokens work,
[below](#several-requests-at-once-2026-12-17)). `rvii.py` has two paths: a fused one for steps of up to 8 tokens
(the router and the request in one launch, then one that waits and copies; production's decode path), and a general
one (vLLM's router, the request, a poll and a copy). The general path gave wrong outputs when HyperQwen captured it in
a CUDA graph, while it is right eagerly (`--enforce-eager`): HyperQwen captures prefill steps of up to 256 tokens,
verify steps of 9 tokens (8 drafts) and of 25 and 64 tokens (drafting from the request's own text, `KCOPY`), where
`../vllm-rtx3090-qwen4` captures only its 4-token decode steps. Short prompts were then answered as if unseen ("What is
the capital of Finland? One word." -> a rambling text; tool arguments `"上海"` and `"Berlin"` instead of `"Oulu"`), while
long prompts, read in eager chunks of 2048 tokens, gave right retrieval answers. Why the captured general path fails is
not known yet ([`TODO.md`](TODO.md)). The image now refuses to capture it (an error at the start), and
`docker-compose.rvii-1m.yml` keeps every captured step on the fused path: graphs of up to 8 tokens, at most 7 drafts,
no drafting from the request's own text. The measurements of the other variants with experts on the Radeon VII
(below) were made before that and are not valid for generation (their results were removed from
`../benchmark/results/`); their prompt speeds (long prompts, eager) are.

Back to back, `bench_http.py --tests chat depth edit image prompt --depth 6400 32000 100000 --long-requests 1
--repeat 1 --chat-n-predict 256 --prompt-tokens 120000`, a 10-s 1280x720 video (6048 prompt tokens, after a warm-up
with another video), `quality_http.py --tests retrieval --depth 8000 32000`:

| Variant | Layers on the Radeon VII | KV cache | Context | Prompts at 6.4k / 32k / 100k / 120k | Image / video | Peak VRAM: RTX 3090 server / Radeon VII |
|---|---|---|---|---|---|---|
| **G, the default until 2026-12-16:** vision on the Radeon VII | none | FP8 in RAM (`HOST_KV=6`) | 524288 | 7027 / 7309 / 6791 / 7022 | 1.35 / 5.7 s | 21064 / 4748 MiB |
| E: vision on the RTX 3090 | 0-4 | FP8 in RAM | 524288 | 4371 / 6710 / 6272 / 6424 | 0.32 / 1.7 s | 19958 / 2448 MiB |
| E2: as E, vision on the Radeon VII | 0-4 | FP8 in RAM | 524288 | 6330 / 6686 / 6256 / 6413 | 1.45 / ~5.7 s | 19080 / 6208 MiB |
| F: vision on the RTX 3090 | 0-19 | FP8 on the card, 7 GB | 524288 | 5294 / 5267 / 5132 / 5327 | 0.34 / 2.0 s | 21594 / 8388 MiB |
| H: vision on the Radeon VII | 0-19 | NVFP4 on the card, 8 GB | 1048576 | 4963 / 4950 / 4842 / 5042 | 1.48 / 6.1 s | 20860 / 12274 MiB |
| B: vision on the Radeon VII | 0-31 | FP8 on the card, 13.5 GB | 1048576 | 4561 / 4452 / 4412 / 4423 | 1.4 s | 21430 / 13141 MiB |
| A: vision on the RTX 3090 | 0-39 | FP8 on the card, 10 GB | 524288 (769506 in the cache) | - / 4129 / 4050 / 3609 (500k) | 0.43 s | 15868 / 16169 MiB |

G: chat 304.6 t/s, generation 277.5 / 368.1 / 250.9 t/s at 6.4k / 32k / 100k, edits 584.8 t/s, retrieval 84/88.

- **Each layer on the Radeon VII costs speed.** The RTX 3090 waits for the worker in every layer (this image has no
  micro-batches that would overlap the two GPUs, as `../vllm-rtx3090-qwen4` has for prefill). Prompts: ~7000 t/s with
  no layers, ~6400 with 5, ~5200 with 20, ~4400 with 32 and ~4000 with 40. So the fastest variant for text and code is
  G, which uses the Radeon VII only for the vision tower: as fast as without the Radeon VII, with images and videos,
  and with the rest of the Radeon VII free for [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md).
- **What the experts on the Radeon VII buy is VRAM on the RTX 3090**, 0.39 GiB per layer: a KV cache on the card
  instead of in RAM, for the model's whole 1M tokens. With NVFP4 (1.6 times the tokens per byte of FP8; HyperQwen
  measured NLL +0.0013 against FP8 on the RTX 3090), 1M fits with 20 layers on the Radeon VII, against 32 with FP8,
  whose prompts are slower (4400 against 4950 t/s). Its main advantage would be HyperQwen's drafting from the request's
  own text (a file sent back with edits at 1180-2020 t/s in HyperQwen's measurements; the runs above showed 1450-1650
  t/s, but with the graph bug and unchecked outputs; ~580 with `HOST_KV`, which turns it off), but that needs the
  general path in graphs (above).
- **Vision on the Radeon VII** costs nothing in text and code: a 1-megapixel image takes 1.35-1.5 s instead of 0.3 s, a
  10-s video 5.7-6.1 s instead of 1.7-2.0 s (`../vllm-rtx3090-qwen4`: 1.4-1.5 s and 6.2 s). The first image or video
  after a start takes 20-40 s more (the service's kernels). Kept in the RTX 3090's VRAM it needs the experts of ~5 layers on the
  Radeon VII to fit next to the desktop (E).

## Images next to other requests

The vision tower runs on the RTX 3090 with its weights in RAM
([`streamed_vision.py`](../agx_ai/vllm/hyperqwen/streamed_vision.py)), the default since 2026-12-16. With
`QWEN4_VISION_DEVICE=rvii` (in the shell or in `.env`) it runs on the Radeon VII as before; the API server then sends new images and
videos to the service `rvii-vision` before the engine gets the request
([`vision_prefetch.py`](../agx_ai/vllm/hyperqwen/vision_prefetch.py)), so the RTX 3090 answers other requests meanwhile. Otherwise that service idles and takes nothing of the Radeon VII. The time to the first token:

| Vision tower | Image | Video (10 s) | Text request during an image / a video |
|---|---|---|---|
| **RTX 3090, weights in RAM (the default)**, measured with `512k` | **0.33 s** | **2.0 s** | 0.36 / 0.76 s |
| Radeon VII | 1.31 s; 6.7 s while the embedding model and the reranker are busy | 5.7 s; 32 s | **0.05 / 0.06 s** (as alone) |

Text speed, context and VRAM of the RTX 3090 are the same. The RTX 3090 suits one user at a time better, and leaves the
Radeon VII to the embedding model, the reranker and 5 layers of experts. The vision tower fits on the Radeon VII next to the first
two only in `512k`: with both busy with texts and images its peak was 11747 of 16368 MiB (up to
15616 MiB with the vision tower there). The measurements are in [`changelog.md`](changelog.md).

## 1M tokens next to the embedding model and the reranker (2026-12-16)

The default since 2026-12-16 (before: `512k`), with layers 0-4 and `KVM` 1.7 GB since [2026-12-17](#several-requests-at-once-2026-12-17). With the vision tower on the RTX 3090, 4621 MiB of the Radeon VII stay free next to the embedding model and the reranker.
That does not hold context directly: the attention K/V is in RAM, and the Radeon VII can only take routed experts (~0.39 GiB per
layer and ~0.45 GiB for the worker), which frees VRAM on the RTX 3090 for what 1M tokens need there. `HOST_KV=12` with
`MML=1048576` overrides the launcher's limit of 524288 tokens for `MODE=mtp`. `KVM` is the cache on the card; it has to
hold the sparse attention's index, in BF16 (vLLM's default) or FP8. The peaks are with a 1045036-token prompt:

| Experts on the Radeon VII | Index | `KVM` | Prompt of 120k / 1045k | Generation after 120k / 1045k | Peak RTX 3090: server / with the desktop | Peak Radeon VII | Retrieval at 32k / 200k / 900k |
|---|---|---|---|---|---|---|---|
| none | FP8 | 1.0 GB | 6051 / 3076 t/s | 254 / 169 t/s | 21442 / 23983 MiB | 11747 MiB | 44 / 41 / 37 of 44 |
| **layers 0-3** | BF16 | 1.5 GB | 5773 / **3254** t/s | 251 / 137 t/s | **19992 / 22366 MiB** | 13790 MiB | 44 / 41 / **40** of 44 |
| layers 0-7 | FP8 | 1.0 GB | 5378 / 2897 t/s | 242 / 150 t/s | 17978 / 20624 MiB | 15374 MiB | |

- **1M tokens fit without the Radeon VII too**, with the FP8 index, but with only 0.6 GiB of the card left next to the desktop.
  Four layers make room for the BF16 index and leave 2.2 GiB. The FP8 index found 3 fewer of the two-step lookups at 900k
  tokens (one run each, so within the noise; mean KLD 0.012) and read the longest prompt 5 % slower.
- The generation speeds of this table are from one answer of up to 200 tokens each, with different texts: only a rough
  comparison.
- Against `512k` with the vision tower on the RTX 3090 (a run of the same day): prompts of 6.4k and 32k tokens 3-4 %
  slower, chat 273 / 280 t/s, generation 290 / 284 t/s at 6.4k and 292 / 368 t/s at 32k (single requests, which vary with the
  accepted drafts), edits 540 t/s against 578 t/s on 2026-12-15; 6 GiB more RAM. Against
  `rvii-1m`: prompts ~25 % faster, and the embedding model and the reranker keep running.
- The largest media at full context (960k tokens of code, 64 images of 1 megapixel and a video) fit while the embedding
  model and the reranker were busy with texts and images, with the right answer; a returning 50k-token conversation took
  0.31 s; short prompts and tool calls were right.
- `docker compose -f docker-compose.yml -f docker-compose.512k.yml up -d` starts the former default. For `uv run agx-ai start`, put
  `COMPOSE_FILE=docker-compose.yml:docker-compose.512k.yml` into `.env` in this directory.

## Several requests at once (2026-12-17)

Until 2026-12-17 the server processed one request at a time, the launcher's default with `HOST_KV`; a second one waited until
the first was answered. Now up to 4 run at once (`SEQS=4`). HyperQwen documents the context in RAM only for one request, but
it works for several. `concurrent_agents.py --depth 8000`, the agents' tokens per second in total and the second agent's first
token:

| Requests at once, tokens per step | 1 agent | 2 agents | 4 agents | Second agent waits | First token of a short prompt | VRAM at rest |
|---|---|---|---|---|---|---|
| 1 (before) | 236-240 | 249-250 | | 2.2 s | 0.12 s; 2.1 s while another request runs | 19530 MiB |
| 2, up to 8 | 234-239 | 348-362 | | 0.3 s | 0.12 / 0.14 s | 19592 MiB |
| 2, up to 16, graphs to 256 tokens | 237 | 354-356 | | 0.3 s | 0.07 / 0.08 s | 19934 MiB |
| **4, up to 16, graphs to 256 tokens** | 238-240 | 345-357 | 498-538 | 0.3 s | 0.07 / 0.09 s | 20034 MiB |
| 4, up to 28 (always 6 drafts), graphs to 256 tokens | 240-241 | 359-363 | 486-487 | 0.3 s | 0.07 / 0.10 s | 20150 MiB |

- **Drafts by the number of requests** ([`step_budget.py`](../agx_ai/vllm/hyperqwen/step_budget.py), `AGX_SPEC_STEP_TOKENS`): a decode
  step has 1 + k tokens per request, its last token and k drafts. HyperQwen chooses k for every step by how the
  requests' drafts were accepted, up to the same maximum for any number of requests. The maximum is now the step's 16 tokens
  divided by the requests, so up to 6 drafts each for 1 or 2 requests, 4 for 3 and 3 for 4, and every step has a CUDA graph. A
  request that is still reading its prompt does not take drafts from the others.
- **CUDA graphs of up to 256 instead of 8 tokens, with experts on the Radeon VII.** The general path of `rvii.py` gave wrong
  outputs in graphs ([The Radeon VII](#the-radeon-vii-2026-12-15)). Graphs now always take the fused decode path, a larger step in
  slices of 8 tokens, one after the other (~0.2 ms per slice and layer). The likely cause of the wrong outputs: a graph's
  padding rows can hold NaN, which leads to an invalid expert number, and the worker answers such a request with zeros for
  all tokens (its log had such requests of 14 and 192 tokens from the warm-up). The fused path replaces such values now. Not
  proven, as the general path was not tried again.
- **A long prompt next to other requests:** the others got one step per chunk of 2048 tokens, 8-16 t/s. With
  `--prefill-schedule-interval 8` and `HQ_PREFILL_DEFER_CHUNKS=1`, prompts are read in every 8th step while others generate:
  77-91 t/s, and a 237k-token prompt takes 48.5 instead of 44.6 s. With an interval of 16: 98-147 t/s and 50.1 s, but a
  short prompt next to 3 requests starts after 0.29 instead of 0.18 s. Next to a 1024687-token prompt (358 s), short requests
  ran at 65 t/s at its start and 42 t/s at its end, with the first token after 0.6 and 1.1 s.
- **The KV cache is shared:** 1142697 tokens for all requests together. Of two 633211-token prompts, the second waited until
  the first was answered (164 s), and both answers were right. When the cache is nearly full, a request can be paused and started
  again (13 times at the end of a 1M-token prompt with `KVM` 1.5 GB, so it is 1.7 GB now; not seen again).
- **VRAM:** the requests and graphs take ~0.5 GiB more, the larger card cache 0.2 GiB, and the experts of a fifth layer on the Radeon
  VII give ~0.4 GiB back. Peak 20536 MiB (before: 20134), 0.8 GiB of the card free with a desktop of 3.1 GiB.
- **Right answers:** prompts of 2-900 words with a number to repeat, next to 0, 1 and 3 other requests: 2400 of 2400 (597 of 600 with the
  final files; the other 3 were cut off at 12 tokens before the number); 4 different 94k-token prompts at once 12 of 12 codes; retrieval 85/88
  (before: 84-85). Greedy answers can differ in wording from those of a request that runs alone, as the steps are grouped
  differently. In the first test with steps of up to 8 tokens, one answer next to another request was empty; it did not
  happen again in 1200 requests of that variant or in those above.

## Hardware

| | |
|---|---|
| Computer | agx-z2e |
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-48-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-3466 in 4 channels (8 x 16 GB unbuffered ECC DIMMs), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop (1.9-2.3 GiB of VRAM); driver 610.43.02, power limit 350 W, PCIe 4.0 x16 |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |

The Radeon VII of the computer runs the experts of 5 layers and `../vllm-radeon-vii-embedding`. See [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware) for
the details.

## Setup

```sh
docker compose -f ../vllm-rtx3090-qwen4/docker-compose.yml stop
docker compose run --rm prepare       # once: HyperQwen's checkpoint (43 GB) and the DFlash2 drafter (0.8 GB)
docker compose run --rm int4-experts  # once: the int4 experts (16 GB of new files, the rest hard links)
docker compose run --rm add-vision    # once: the vision tower's weights (0.9 GB download)
docker compose up -d                  # the default, or with 524288 tokens and no experts on the Radeon VII:
docker compose -f docker-compose.yml -f docker-compose.512k.yml up -d
```

or `uv run agx-ai start` (the default of agx-z2e) from the root of the repository, which stops the other
configurations of the RTX 3090 and the Radeon VII (the expert worker of `../vllm-rtx3090-qwen4` pins RAM too) and also
starts the embedding model and the reranker of `../vllm-radeon-vii-embedding` (all healthy after ~3 min). Stop those
before the `rvii-1m` variant: `docker compose -f ../vllm-radeon-vii-embedding/docker-compose.yml stop`.

- **The image** `ghcr.io/agenttix/agx-ai/vllm-hyperqwen-qwen4` is HyperQwen's `ghcr.io/syv-ai/hyperqwen-qwen4` of its
  commit `5db33c8` (2026-12-14, vLLM 0.35.0rc1.dev241 with HyperQwen's patches, pinned by digest in the
  [`Dockerfile`](Dockerfile)) with [`hyperqwen-rvii.patch`](hyperqwen-rvii.patch), `rvii.py`, `cpu_vision.py`, `streamed_vision.py`, `vision_prefetch.py` and `step_budget.py`, built by
  [`../.github/workflows/deploy-docker-vllm-rtx3090-hyperqwen-qwen4.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-hyperqwen-qwen4.yml).
  Without `QWEN4_RVII_LAYERS` and `QWEN38_VISION_DEVICE` it behaves as HyperQwen's. Its launcher (`qwen4/serve.sh`) is
  configured with environment variables, and the arguments after `serve` go to `vllm serve` after its own (the later
  one wins). The services `rvii-vision` and `rvii-experts` use the images of `../vllm-rtx3090-qwen4`.
- **The checkpoint** is in `~/.cache/vllm-models/hyperqwen-qwen4` (owned by root, as the container writes it):
  `Qwen4-35B-A3B-HyperQwen` as fetched (41 GiB, of which the n-gram table `ple-ngram.safetensors` is 19 GiB; 32 GiB in RAM) and
  `Qwen4-35B-A3B-HyperQwen-int4` with the int4 experts and `Qwen4-35B-A3B-HyperQwen-int4-vision` with the vision
  tower's weights too (served; vLLM checks that they are there). The fetch took ~40 min at ~20 MB/s without a Hugging Face
  token.
- **The first start** compiles kernels: 6.4 min here with an empty cache volume; with the cache a start took ~2 min.
  Requests without the API key get HTTP 401. The model name is `Qwen/Qwen4-35B-A3B` and
  also HyperQwen's `qwen4`. Tool calls use HyperQwen's `qwen4` parser with `--tool-strict-level parameter`: a forced
  call of a tool without parameters gave `{}` and one with a parameter the right argument (3 of 3 each); reasoning is
  on by default (`chat_template_kwargs: {"enable_thinking": false}` turns it off).

## Fitting next to the desktop (2026-12-15)

HyperQwen's modes are measured on a dedicated 24 GB card, where `MODE=agent` (98304 tokens, KV cache 2.2 GB) peaks at
24.1 GiB. Here the desktop takes 1.9-2.3 GiB, and vLLM sees 23.56 GiB in total:

| Checkpoint | Settings | Result |
|---|---|---|
| As fetched (NVFP4 experts) | `MODE=agent` (`KVM` 2.2 GB) | out of memory at the start, 21.43 GiB in use |
| As fetched | `MODE=agent MML=40960 KVM=600000000` | out of memory while loading the weights (20.7 GiB in use) |
| int4 experts | `MODE=agent` | weights 18.57 GiB (1.45 GiB less), KV cache of 126744 tokens, out of memory in the warm-up |
| int4 experts | `MODE=agent MML=81920 KVM=1600000000` | out of memory while capturing the CUDA graphs |
| int4 experts | `MODE=agent MML=32768 KVM=1000000000` | 35435 tokens of KV cache, graphs 0.51 GiB, peak 21454 MiB with a 31k-token prompt; chat 336 t/s (128 tokens) |
| int4 experts | the same with `KCOPY=8` | 59056 tokens in the same KV cache (blocks of 256 instead of 896 tokens), peak 21164 MiB; chat 330 t/s |
| int4 experts | `MODE=mtp HOST_KV=6` (card cache 1.2 GB, chunks of 4096 tokens) | one start: out of memory with the first long prompt; the next start with the same effective settings (`KCOPY=8`, which `HOST_KV` ignores): 524288 tokens, 100k-token prompt at 7180 t/s, chat 326 t/s, edits 592 t/s, peak 21700 MiB |

- **int4 experts.** HyperQwen's experts are NVFP4 (16.9 GiB); the checkpoint of `../vllm-rtx3090-qwen4`
  (`processreap/Qwen4-35B-A3B-W4A16`, GPTQ int4, symmetric, group size 128, no act-order reordering) has them in the
  layout of HyperQwen's `INT4_PB_WO` path (int32 words of 8 values, value k at bits 4k, stored as q+8; the scales per
  group), so [`qwen4_int4_experts.py`](../agx_ai/vllm/hyperqwen/qwen4_int4_experts.py) only copies them over. It is
  HyperQwen's `qwen4/scripts/int4_experts.py` for compressed-tensors instead of GPTQ tensors. HyperQwen measured the
  int4 experts as fast as NVFP4 on an RTX 3090 and QA 64/65 against 65/65.
- **`KCOPY`.** When a request repeats its own text (an edit), HyperQwen drafts up to 63 tokens a step from it
  (`spec-lookup`). Its ring of draft rows makes the KV cache blocks 896 tokens long and takes ~290 MiB more at the peak
  (the `MODE=agent` rows above). With `HOST_KV` the launcher turns this drafting off, whatever `KCOPY` is: the runs
  with `KCOPY` 8 and 24 had the same blocks (1472 tokens), 6 drafted tokens and edits at 587 and 571 t/s.
- **`HOST_KV`** keeps the attention K/V in pinned RAM (vLLM's HiSparse tier, 6 GiB for 524288 tokens with the MTP
  layer); the RTX 3090 keeps the index of the sparse attention (32 bytes per token and layer), the pages being written
  and the rows read last. On the card it needs about as much as a KV cache of ~1 GB, which alone would hold only ~59k
  tokens. Generation deep in the context stays at 285-309 t/s up to 100k.
- **The card's cache** (`KVM`): 1.0 GB instead of the launcher's 1.2 GB, no difference in speed or peak (the peak is the
  prefill's activations).

## Prefill chunk (2026-12-15)

The launcher reads prompts in chunks of 4096 tokens with `HOST_KV`. Back to back, `HOST_KV=6` (the two 4096 rows are
repeats of the same setting, as `KCOPY` makes no difference):

| `--max-num-batched-tokens` | Prompt of 120k | Prompt of 32k | Chat | Generation at 32k | Edits | Peak VRAM (with the desktop) |
|---|---|---|---|---|---|---|
| 4096 | 7162 | 7626 | 308.4 | 324.1 | 587.3 | 21482 MiB (23801 MiB) |
| 4096 (a repeat) | 7137 | 7591 | 304.3 | 321.2 | 570.6 | 21482 MiB (23797 MiB) |
| **2048** | 6626 (-7 %) | 6922 (-9 %) | 314.2 | 311.3 | 582.1 | **20976 MiB (22900 MiB)** |

With 4096, only 0.75 GiB of the card stayed free next to the desktop, which takes up to 2.3 GiB, and one start ran out
of memory with its first long prompt; 2048 leaves 1.6 GiB (1.0 GiB with the 522788-token prompt), as for
`../vllm-rtx3090-qwen4`.

## Returning conversations

`HOST_CHATS=2` turns on prefix caching and keeps the states of 2 conversations that left the card in RAM. With
`vllm/prefix_return.py --tokens 50000 --evict 1 --evict-tokens 100000`: a 50042-token conversation took 7.51 s to the
first token cold, 0.26 s from the GPU's prefix cache and 0.29 s after a 100000-token prompt in between, with the same
answer each time. In `rvii-1m` (prefix caching on the card): 9.6-9.8 s cold, 0.11-0.15 s from the prefix cache, also
after a 100000-token prompt; the cached answers are the same as each other and say the same as the cold one, worded
differently after ~20 words (a prefix hit computes the last tokens in another grouping, which moves near-ties).

## Not tried

- The DFlash2 drafter (`MODE=dflash`, downloaded with `prepare`): faster than MTP in code and edits by HyperQwen's
  numbers, but it takes 0.8 GB more VRAM and does not take `HOST_KV`.
- Micro-batches that overlap the RTX 3090's attention with the Radeon VII's experts in prefill, as
  `../vllm-rtx3090-qwen4` does (`dbo-schedule: offload-overlap`, its patches to vLLM's ubatching).
- `MODE=conc HOST_KV=11` for the model's whole 1M tokens without MTP.

## Commands

```sh
uv run -m agx_ai.benchmark.bench_http --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests chat depth edit prompt --depth 6400 32000 100000 --repeat 2 --chat-n-predict 256 \
  --prompt-tokens 522788 --timeout 3000 --label "..."
uv run -m agx_ai.benchmark.quality_http --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env \
  --tests retrieval --depth 8000 32000 --logprobs 20 --label "..."
uv run -m agx_ai.benchmark.vllm.prefix_return --url http://127.0.0.1:9931 --env-file llama-cpp/llama-cpp.env \
  --tokens 50000 --evict 1 --evict-tokens 100000
```

The results are in [`../benchmark/results/agx-z2e-kubuntu.jsonl`](../benchmark/results/agx-z2e-kubuntu.jsonl) with the
labels `z2e vLLM HyperQwen Qwen4-35B-A3B ...` (`..., compare` for the comparison, `..., final` for the final run).
