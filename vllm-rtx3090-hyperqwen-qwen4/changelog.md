# Changelog

The changes of this configuration with their measurements, newest first. Those before 2026-12-16 are in
[`README.md`](README.md) and in [Earlier sections of the README](#earlier-sections-of-the-readme).

## 2027-01-01: The vision service with the gfx906 image of vLLM v0.36.0

`rvii-vision` (used by `rvii-1m` and with `QWEN4_VISION_DEVICE=rvii`) uses `vllm-gfx906:latest`, which is vLLM v0.36.0 now (transformers 5.21.0).
The service on its own, with the vision tower of `processreap/Qwen4-35B-A3B-W4A16` and synthetic images, against the same tower in FP32 on the CPU:

| Patches (time x height x width) | Tokens | Time | Cosine similarity per token, mean / least |
|---|---|---|---|
| 1 x 16 x 16 | 64 | 0.05 s | 0.999995 / 0.99998 |
| 1 x 64 x 64 (1 megapixel) | 1024 | 1.17 s | 0.99999 / 0.9995 |
| 1 x 80 x 60 | 1200 | 1.40 s | 0.99999 / 0.9997 |
| 4 x 32 x 32 (video) | 1024 | 0.57 s | 0.999995 / 0.9999 |

As fast as before (1.1-1.3 s per image), with a peak of 4922 MiB on the Radeon VII. HyperQwen was not running in this test.

## 2026-12-22: one image with the RTX A4000s

The Dockerfile and the patches are in [`../vllm-hyperqwen-qwen4`](../vllm-hyperqwen-qwen4/README.md) now, shared with
[`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md), which had an image of its own on the same build of HyperQwen's. New in the image and not
used here: the threaded reader of the n-gram table on the SSD and `VLLM_ENCODER_OUTPUTS_CPU`. All other files of vLLM are the same as in the
image before. One run each on this computer, without the embedding model and the reranker (`bench_http.py --tests chat depth edit
--depth 6400 32000`; `media_check`: images, a video and both next to texts of 8000 tokens, all answers right):

| Settings | Chat | Generation at 6.4k / 32k | Prompts at 6.4k / 32k | Edits | Peak VRAM of the server |
|---|---|---|---|---|---|
| The default | 261 t/s | 257 / 277 t/s | 6776 / 6868 t/s | 537 t/s | 20088 MiB |
| With the RTX A4000s' `LOW_RAM=1`, `VLLM_PLE_DIRECT_IO=1`, `VLLM_PLE_BUFFERED=1`, `VLLM_ENCODER_OUTPUTS_CPU=1` and `VLLM_ENCODER_EMPTY_CACHE=1` | 248 t/s | 248 / 258 t/s | 6334 / 6566 t/s | 524 t/s | 20256 MiB |

The default is as fast as before (chat 268, edits 539 t/s, the section below). The second row is only a test of the shared code.

## 2026-12-22: prompts in chunks of 3072 tokens, new prompts next to a long one

The chunk was 2048 tokens because the Radeon VII's worker takes at most 2304 per request. `rvii.py` now splits a larger chunk over
the worker's two prefill slots, so that it copies one part while it computes the other. Speeds next to the idle embedding model
and reranker (`bench_http.py`, prompts at 6.4k / 32k / 120k tokens; `concurrent_agents.py --depth 8000 --max-tokens 384`, two runs):

| Chunk | Layers on the Radeon VII | Index, `KVM` | Prompts | Chat | Edits | 2 / 4 agents in total | Peak VRAM of the server at 120k |
|---|---|---|---|---|---|---|---|
| 2048 (before) | 0-4 | BF16, 1.7 GB | 6466 / 6324 / 6483 | 278 | 536 | 321-336 / 475-515 | 19964 MiB |
| **3072** | **0-4** | **BF16, 1.7 GB** | **6813 / 6905 / 6846** | **268** | **539** | **339-341 / 482-500** | **20358 MiB** |
| 4096 | 0-4 | BF16, 1.7 GB | 6808 / 7007 / 6998 | 276 | 541 | | 20570 MiB |
| 4096 | 0-5 | BF16, 1.7 GB | 6940 / 6827 / 6769 | 278 | 533 | 307-340 / 453-483 | 20186 MiB |
| 4096 | 0-6 | BF16, 1.7 GB | 6820 / 6744 / 6698 | 270 | 528 | 298-308 / 456-457 | 19898 MiB |
| 4096 | 0-4 | FP8, 1.0 GB | 7047 / 6847 / 6368 | 267 | 544 | 273-291 / 301-321 | 19932 MiB |

- An earlier start with chunks of 2048 tokens: prompts 6229 / 6066 / 6023 t/s, chat 259, edits 519 t/s, so the starts differ by up
  to 7 %. The row with 3072 is the final configuration, with the threshold below.
- Chunks end at KV blocks of 1472 tokens, so a prompt gets 1472 of 2048, but 2944 of both 3072 and 4096 tokens per step.
- More layers on the Radeon VII pay for the VRAM of larger chunks, but every step of several requests gets slower.
- With the FP8 index and a card cache of 1.0 GB (663 instead of 1127 blocks), the fourth agent waited 3.5 s and returning contexts
  were partly read again (first token 0.4-0.8 instead of 0.2 s).
- **New prompts next to a long one:** what does not fit into the rest of the step waited for the end of the long prompt.
  `--long-prefill-token-threshold 1472` limits a prompt to one block per step while there are other requests. Next to a
  250044-token prompt, the time to the answer (before / now): 64 tokens 0.54 / 0.87 s, 544 tokens 0.53 / 0.72 s, 844 tokens
  **40.6 / 1.0 s**; now also 2044 tokens 1.1 s and 4044 tokens 1.6 s; the long prompt 46.0 / 43.1 s. Next to the
  1028435-token prompt with 64 images and a video, three short requests at once: the longest wait 294 / 3.5 s.
- The largest request: peak 20766 MiB (before, the same day: 20416), 22879 MiB of the card with the desktop, in 315 s. Its answer
  was the same before and now (one run each): right about the video, without the number in the last image. With a desktop of
  3.1 GiB, 0.6 GiB of the card stay free (before: 0.8).
- One agent alone got 237-240 t/s in total with the final configuration, 257 with chunks of 2048 the same day, and 238-240 on
  2026-12-17. Decode steps take the same path as before, so this is probably the answers' draft acceptance.
- The largest request with chunks of 3072 tokens but without the threshold got no useful answer ("COLOUR, DIRECTION"), in one run.
- **Limit:** next to two long prompts at once only 128 tokens per step are left. Next to two of 200044 tokens, one of three
  short prompts waited 65 s (before: two of three, 30 and 35 s).
- **Retrieval at 200k tokens**, one request at a time, so with the full chunks: 80/88 over two seeds against 83/88 with chunks of
  2048 the same day, so repeated with 128 two-step lookups (seeds 3-6): 82 against 84 right, 5 right only now and 7 only before: no
  measurable difference.
- Retrieval 85/88 at 8k and 32k tokens, small media right, short requests with a number to repeat 199 of 200 (before: 199 and 199).
- `512k` and `rvii-1m` keep chunks of 2048 tokens, as they have no VRAM to spare.

## 2026-12-22: the graph bug of the Radeon VII's experts

- **Cause:** vLLM's router gives the padding rows of a step with a CUDA graph's size the expert -1 (`get_moe_padding_mask`), and
  the expert worker answers a request with an invalid expert with zeros for all of its tokens, also the real ones. Not NaN
  logits, as supposed before: replacing them changed nothing.
- **Fix** in `rvii.py` (`hyperqwen-rvii.patch`): such rows get expert 0 with the weight 0. Checked with the general path allowed in
  graphs, short prompts with a number to repeat: without the fix rambling answers (as on 2026-12-15) and 385 invalid requests in the
  worker's log, with it 100 of 100 right and no invalid request. The 13 invalid requests per layer in the worker's log of every start
  came from the warm-up and are gone too; no answer of the default was affected, as its graphs avoided the general path.
- **Graphs of 64 tokens and more now take the general path**, one request to the worker instead of slices of 8 tokens. The first
  token with 7 layers on the Radeon VII, slices / one request: 39 / 44 ms at 24 prompt tokens (graph of 32), 42 / 40 ms at 63
  (64), 55 / 43 ms at 123 (128), 84 / 58 ms at 243 (256). With the default's 5 layers: 75 ms before and 56 ms now at 243 tokens.

## 2026-12-17: the image of GitHub Actions, with the smaller streamed vision tower

- The published image (`7b0055a`) has the `streamed_vision.py` of [`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md), which takes
  less temporary VRAM. `media_check.py`: all images and videos right, also next to three 30k-token prompts: an image 0.5-0.7 s,
  16 images 5.1 s, a 20-s 640x360 video 1.6 s, a 30-s 1080p video 2.8-2.9 s (the first one after the start 19.5 s).
  Not measured again: 64 images and a video at the full context.
- Text as before within the noise: chat 265 t/s, edits 545 t/s, prompts 6346 t/s at 32k; 1 / 2 / 4 agents 237 / 329 / 479 t/s (mean of
  three runs).

## 2026-12-17: up to 4 requests at once

- `SEQS=4` instead of 1: 1 / 2 / 3 / 4 concurrent agents get 245 / 344 / 417 / 508 t/s in total (before: 2 agents 250 t/s, one after the
  other). A single user's speeds are the same within the noise: chat 267 / 267 t/s, edits 540 / 555 t/s, prompts 6460 / 6620 t/s at 6.4k
  (with a fifth layer on the Radeon VII).
- The draft tokens depend on the number of requests (`AGX_SPEC_STEP_TOKENS=16`, [`step_budget.py`](../agx_ai/vllm/hyperqwen/step_budget.py)).
- CUDA graphs of up to 256 instead of 8 tokens with experts on the Radeon VII: a short prompt starts after 0.07 instead of 0.12 s.
- A prompt is read in every 8th step while other requests generate, so that they go on at 77-91 instead of 8-16 t/s.
- Layers 0-4 instead of 0-3 on the Radeon VII and `KVM` 1.7 instead of 1.5 GB. Peak 20536 MiB (before: 20134).
- `512k` and `rvii-1m` still have one request at a time. `512k` ran out of memory at the start next to a desktop that took 3.1 GiB,
  also with its files and image from before this change.
- Details: [`README.md`](README.md#several-requests-at-once-2026-12-17).

## 2026-12-16: vision on the RTX 3090 and 1M tokens of context by default

- The vision tower runs on the RTX 3090 with its weights in RAM by default (`QWEN4_VISION_DEVICE=stream`, the measurements are
  in the next section); the service `rvii-vision` idles unless `QWEN4_VISION_DEVICE=rvii`. The Radeon VII's peak with the embedding
  model and the reranker busy with texts and images fell from 15616 to 11747 MiB of 16368. The largest media (64 images of 1
  megapixel and a video) in a 511719-token prompt (with 524288 tokens of context): peak 21344 MiB (23884 MiB with the desktop).
- `rvii-1m` keeps its vision tower on the Radeon VII, as measured.
- 1048576 instead of 524288 tokens of context, next to the embedding model and the reranker: the attention K/V in 12 GiB of
  RAM, the routed experts of layers 0-3 on the Radeon VII. Prompts 3-4 % slower; chat 273 / 280 t/s, edits 540 / 578 t/s. The
  former default is [`docker-compose.512k.yml`](docker-compose.512k.yml) ([`README.md`](README.md#1m-tokens-next-to-the-embedding-model-and-the-reranker-2026-12-16)).

## 2026-12-16: images next to other requests

vLLM runs the vision encoder inside the engine's step, so with the tower on the Radeon VII the RTX 3090 waited idle for
it, and every other request with it. Two changes:

- **Encoding before the engine** ([`vision_prefetch.py`](../agx_ai/vllm/hyperqwen/vision_prefetch.py), at first the default): the API
  server sends the pixels of new images and videos to the Radeon VII's service in a thread and gives the engine the
  finished embeddings (Qwen's `image_embeds` / `video_embeds` inputs). The engine answers other requests meanwhile. One
  request at a time still runs on the RTX 3090 (`max-num-seqs` 1), but a text request overtakes one whose image is being
  encoded, and an image is encoded while a longer answer is generated. If the service fails, the engine encodes the
  pixels as before, with the CPU as fallback. `QWEN38_VISION_PREFETCH=0` turns it off.
- **The tower on the RTX 3090 with its weights in RAM** ([`streamed_vision.py`](../agx_ai/vllm/hyperqwen/streamed_vision.py),
  `QWEN4_VISION_DEVICE=stream docker compose up -d`): the 27 blocks are copied over PCIe 4.0 to two buffers of one
  block each, one while the other computes, and videos are computed in batches of frames. Alone, 0.10 s for an image
  of 1 megapixel and 0.54 s for a 10-s video (Radeon VII: 1.09 and 4.15 s), with at most 340 MiB of VRAM, most of which
  comes from memory that PyTorch has cached for the prompts. Mean cosine similarity with FP32 on the CPU: 0.9997.

[`media_overlap.py`](../agx_ai/benchmark/media_overlap.py), a 1280x960 image or a 10-s 1280x720 video, medians. "Text
meanwhile" is the time to the first token of a short text request that arrives during the encoding (alone: 0.06 s):

| Vision tower | Image: first token | Text meanwhile | Video: first token | Text meanwhile | Peak VRAM of the server, 518k-token context with a video |
|---|---|---|---|---|---|
| Radeon VII, encoding in the engine (before) | 1.32 s | 1.16 s | 5.63 s | 3.84 s | |
| **Radeon VII, encoding before the engine (the default at first)** | 1.31 s | **0.05 s** | 5.68 s | **0.06 s** | 21316 MiB |
| The same with the embedding model and the reranker busy | 6.73 s | 0.05 s | 32.3 s | 0.06 s | |
| **RTX 3090, weights in RAM** | **0.33 s** | 0.36 s | **1.96 s** | 0.76 s | 21384 MiB |

- On the RTX 3090, the wait of the text request includes the prompt and the 32-token answer of the request with the
  image, which is ahead of it.
- With both, the longest pause in an answer that was already being generated was 11-20 ms: a new request waits for its
  end (one request at a time).
- Text speed is the same (Radeon VII / RTX 3090): chat 291.8 / 279.7 t/s, generation 285.7 / 283.8 and 372.2 / 368.0 t/s
  at 6.4k and 32k tokens, prompts 6869 / 6902 and 6695 / 6715 t/s.
- The context did not have to be reduced for the streamed tower (23779 MiB of the card in use at the peak, with the desktop).
- **Which one:** the Radeon VII never delays text. The RTX 3090 answers questions about images 3-4 times sooner (16-20 times
  when the Radeon VII also embeds or reranks) and leaves all of the Radeon VII to the embedding server (the
  `rvii-vision` service can then be stopped), but the encoding holds up other requests (0.10 s per
  image and 0.54 s per video in the tower; the whole wait is in the table): better for
  one user at a time.
- In the first minute after a server start, two videos took 6-12 s longer, before the encoding began; not seen in the 26
  videos after that.
- Checked in both: repeated images (from the cache), six images in order, a client that leaves during the encoding,
  two clients with the same new image, the colour and direction of two test videos; and the service stopped (an image
  took 5.8 s on the CPU).

## Earlier sections of the README

The results of earlier configurations and experiments, moved from [`README.md`](README.md) on 2026-12-21 so that it
describes only the current configuration. The sections are in the order in which they were in the README.

## Comparison with `../vllm-rtx3090-qwen4` (2026-12-15)

Same day, the same tests one after the other (`bench_http.py --tests chat depth edit prompt --depth 6400 32000 100000
--long-requests 1 --repeat 1 --chat-n-predict 256 --prompt-tokens 120000`, `quality_http.py --tests retrieval
--depth 8000 32000 --logprobs 20`), each server alone on the GPUs:

| Configuration | Context | Chat | Generation at 6.4k / 32k / 100k | Edits | Prompt 6.4k / 32k / 100k / 120k | Peak VRAM | Retrieval |
|---|---|---|---|---|---|---|---|
| **This one** (prompts in chunks of 2048 tokens; chat with `--repeat 2`, a later run with a 522788-token prompt instead of 120k) | 524288 | **305.2** | **284.8 / 309.2 / 285.4** | **575.8** | 6952 / 6772 / 6117 / - | 21276 MiB (522788 tokens) | **85/88** |
| This one with the launcher's chunks of 4096 tokens | 524288 | 312.3 | 305.4 / 325.9 / 290.3 | 579.3 | 5064 / 7614 / 7009 / 7137 | 21702 MiB | 84/88 |
| [`vllm-rtx3090-qwen4`](../vllm-rtx3090/qwen4.md), the default (1M tokens, experts of 29 layers on the Radeon VII) | 1048576 | 228.7 | 231.9 / 259.2 / 240.0 | 343.1 | 6949 / 7790 / 7817 / 7976 | 21204 MiB | 80/88 |
| [`vllm-rtx3090-qwen4`](../vllm-rtx3090/qwen4.md), 129024 tokens, the RTX 3090 alone | 129024 | 277.4 | 290.0 / 301.9 / 284.4 | 405.4 | 7861 / 7800 / 7617 / 8130 | 21272 MiB | 81/88 |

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
- **Not here at the time:** images and videos (since [the Radeon VII](README.md#the-radeon-vii-2026-12-15): the vision tower
  there; the comparison above is without it, as G's text speeds are the same), more than 524288 tokens (since then
  `rvii-1m`) (`MODE=mtp` with `HOST_KV`
  stops there), two requests at a time, and
  HyperQwen's drafting from the request's own text (`spec-lookup`, edits at 1180-2020 t/s in its own measurements),
  which the launcher turns off with `HOST_KV`.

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
