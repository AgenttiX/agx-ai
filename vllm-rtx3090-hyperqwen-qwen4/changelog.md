# Changelog

The changes of this configuration with their measurements, newest first. Those before 2026-12-16 are in
[`README.md`](README.md).

## 2026-12-17: the image of GitHub Actions, with the smaller streamed vision tower

- The published image (`7b0055a`) has the `streamed_vision.py` of [`../vllm-rtx-a4000-qwen4`](../vllm-rtx-a4000-qwen4/README.md), which takes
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
