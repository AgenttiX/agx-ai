# Changelog

The changes of this configuration with their measurements, newest first. Those before 2026-12-17 are in
[`README.md`](README.md).

## 2026-12-31: the embedding model and the reranker with vLLM v0.36.0, and the shared image tested

- Qwen3-VL-Embedding-2B, Qwen3-VL-Reranker-2B and the text embedding model of the profile `embedding-text` use
  `ghcr.io/agenttix/agx-ai/vllm:v0.36` instead of `v0.35`. The text embedding model was tested in
  [`../vllm-rtx-a4000`](../vllm-rtx-a4000/changelog.md), not next to Qwen4.
- HyperQwen stays at `5db33c8` (2026-12-14), still the newest commit of its main branch. The image of the `1gpu` variant is
  that of [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md) and was not changed.

The two VL servers alone, one start each, back to back:

| | v0.35.0 | v0.36.0 |
|---|---|---|
| Embedding, texts | 11544 t/s | 11531 t/s |
| Embedding, with images | 9550 t/s | 9851 t/s |
| Embedding, similarity to v0.35.0 | | 1.000000 |
| Embedding, peak VRAM | 1317 MiB | 1297 MiB |
| Reranker, per question | 0.88 s | 0.88 s |
| Reranker, per question with images | 5.16 s | 5.15 s |
| Reranker, largest difference of a score | | 0.022 |
| Reranker, peak VRAM | 1374 MiB | 1394 MiB |
| KV cache of each | 4160 tokens | 4160 tokens |

`tp2-embedding` as a whole, as `docker compose up -d` starts it. This is also the first test of the image shared with the RTX 3090
(2026-12-22) on this machine. The benchmark is that of 2026-12-18 (`--repeat 2`), run twice within one start; as the earlier
results are from another day and both the image and the VL servers changed, small differences have no known cause:

| | 2026-12-18 | 2026-12-31 (two runs) |
|---|---|---|
| Generation, 256 tokens | 218.5 t/s | 200.2 / 211.9 t/s |
| Chat | 234.0 t/s | 231.2 / 231.3 t/s |
| Code context 6.4k / 32k / 100k: generation | 215.2 / 207.0 / 221.7 t/s | 213.6 / 208.0 / 215.5 and 222.2 / 214.3 / 224.6 t/s |
| Code context 6.4k / 32k / 100k: prompt | 4321 / 4387 / 4285 t/s | 4024 / 4203 / 4127 and 4129 / 4283 / 4117 t/s |
| Edits: generation / prompt | 490.6 / 4546 t/s | 490.1 / 4362 and 490.8 / 4407 t/s |
| Prompt of 8192 tokens of repeated text | 5342 t/s | 5250 / 5004 t/s |
| 4 / 8 concurrent requests | 125.0 / 63.7 t/s | 128.7 / 63.4 and 135.6 / 63.4 t/s |

Prompts of code are 2-7 % slower, chat and edits the same. Retrieval 84/88 as before (9/12 and 11/12 two-step lookups); 1 / 4 / 8
concurrent agents 218 / 483 / 704 t/s in total.

The stress test: a 302662-token prompt with 48 images, then 5 prompts of 30k tokens with 16 images, a video and an image at once,
a 325000-token prompt (3708 t/s) and 4 and 8 concurrent prompts of 50k tokens, while both VL servers got texts and images without a
pause. Peak 15741 MiB (15831 on 2026-12-17), no restarts and no errors in the logs; HyperQwen's container took 12.9 of its 24 GiB,
the VL servers 11.5-15.3 of 20 GiB. All answers were right except those to the longest prompts with images (302662 tokens with 48
images, 253435 with 64), which left out the number in the last image, as on 2026-12-17.

## 2026-12-22: the directory renamed

From `vllm-rtx-a4000-qwen4` to `vllm-rtx-a4000-hyperqwen-qwen4`, and so the name of the Compose project too. The containers of the
old project keep their names reserved, so the next start fails until they are removed. Once, on the computer with the
RTX A4000s, from the root of the repository (this stops the servers, but keeps the volumes):

```sh
docker compose -p vllm-rtx-a4000-qwen4 down
docker compose -p vllm-rtx-a4000-nemochonk down
```

The volume of the compile caches is still named `vllm-rtx-a4000-qwen4-cache`, so that the kernels are not compiled again. The
labels of the benchmark results before this have the old name.

## 2026-12-22: one image with the RTX 3090

The Dockerfile and the patches are in [`../vllm-hyperqwen-qwen4`](../vllm-hyperqwen-qwen4/README.md) now, shared with
[`../vllm-rtx3090-hyperqwen-qwen4`](../vllm-rtx3090-hyperqwen-qwen4/README.md). The tag stays `5db33c8`. `hyperqwen-qwen4-vision.patch` is a part of
`hyperqwen-rvii.patch`. New in the image and off here: the experts and the vision tower on a Radeon VII, and
`AGX_SPEC_STEP_TOKENS`. All other files of vLLM are the same as in the image before. Tested on the RTX A4000s on 2026-12-31 (above); on the
RTX 3090, the settings of this configuration for the n-gram table and the vision tower work
([results](../vllm-rtx3090-hyperqwen-qwen4/changelog.md#2026-12-22-one-image-with-the-rtx-a4000s)).

## 2026-12-19: ports

- The LLM on port 9931 instead of 9932, the embedding model on 9933 instead of 9934, the reranker on 9934 instead of
  9935 (the scheme of `AGENTS.md`).

## 2026-12-18: the threaded reader of the n-gram table

- The disk offload of the n-gram table reads its rows with `ple_rows.py` of `../vllm` (`hyperqwen-qwen4-ple-rows.patch`,
  `VLLM_PLE_DIRECT_IO=1`, buffered through the ZFS ARC: `VLLM_PLE_BUFFERED=1`, new) instead of one `os.preadv` per row
  from Python: `tp2-embedding` chats at 234 instead of 191 t/s (239 with the table in memory), generates at 207-222
  instead of 182-188 t/s with code context (223-233), edits at 491 instead of 398 t/s (491), and reads prompts of code at
  4285-4387 instead of 2062-2225 t/s (4515-4770). The same 10.5 GiB of memory; retrieval 84/88 as before
  ([`README.md`](README.md#the-threaded-reader-2026-12-18)).

## 2026-12-18: the n-gram table on the SSD

- The HyperQwen variants read the PLE n-gram table from the checkpoint's file on the SSD (`QWEN4_LOW_RAM=1`, HyperQwen's
  `LOW_RAM` / `--engram-config.disk_offload=true`) instead of keeping it in 32 GiB of pinned shared memory: the container
  takes 10.4 GiB (11.0 at the peak) instead of 39 GiB of memory that cannot be reclaimed, and its limit is 24 instead
  of 64 GiB (`QWEN4_MEM_LIMIT`). The rows go through the ZFS ARC, which can be reclaimed.
- `tp2-embedding`: chat 191 instead of 239 t/s (-20 %), code context 182-188 instead of 223-233 t/s, edits 398 instead
  of 491 t/s; prompts of code 2060-2220 instead of 4510-4770 t/s (about half); retrieval 84/88. `tp2`: -13 to -17 %,
  prompts -33 to -36 %. Generation loses less than 30 %, the limit set for the default; `QWEN4_LOW_RAM=0
  QWEN4_MEM_LIMIT=64g` restores the table in memory ([`README.md`](README.md#the-n-gram-table-on-the-ssd-2026-12-18)).

## 2026-12-17: Qwen3-VL-Embedding-2B and Qwen3-VL-Reranker-2B, 327680 tokens

- `tp2-embedding` (the default) has Qwen3-VL-Embedding-2B on GPU 1 (port 9934) and Qwen3-VL-Reranker-2B on GPU 0 (port 9935)
  instead of Qwen3-Embedding-4B on both, with their layers, token embeddings and vision towers in RAM (the new
  `v0.35-streamed-tower.patch` of `../vllm`): ~1.0 instead of 1.6-1.9 GiB per GPU. Embeddings 14819 instead of 8403 t/s. With
  PaperQA2, the right chunk is among the first 5 for 92 instead of 81 % of the questions.
- The freed VRAM is KV cache of Qwen4: 1.6 instead of 1.2 GB per GPU, 327680 instead of 262144 tokens of context. Chat 235 t/s, code
  context 222-232 t/s, edits 490 t/s, as before. Peak 15831 MiB under the stress test, ~150 instead of ~10 MiB free.
- Qwen3-Embedding-4B is in the profile `embedding-text` and needs `QWEN4_KVM=1120000000`: with 1.2 GB, its server crashed
  while PaperQA2 indexed papers with images.
- `mm-processor-cache-gb: 0.5` instead of 4 for the two servers, and a RAM limit of 20 instead of 16 GiB: with many images, the
  embedding server's RAM had grown to its limit. With both changes (not measured separately), each server uses ~12.7 GB after
  hundreds to thousands of images, or up to 17.2 GB with its file cache, without restarts.

## 2026-12-17: the vision tower on the GPUs with its weights in RAM

- All variants compute the vision tower on the GPUs (`QWEN4_VISION_DEVICE=stream`, the default) instead of the CPU (`cpu`): an
  image 0.5-1.2 instead of 8-11 s, 16 images 6-11 instead of 117-126 s, videos 1.6-5.1 instead of 24-133 s. The same KV cache,
  context and text speed ([`README.md`](README.md#images-and-videos-2026-12-17)).
- `streamed_vision.py` takes 193 instead of 362 MiB of temporary VRAM for a 1280x960 image, so that it fits next to the embedding
  server; `VLLM_ENCODER_EMPTY_CACHE=1` and, in HyperQwen's image, `VLLM_ENCODER_OUTPUTS_CPU=1` (new in
  `hyperqwen-qwen4-vision.patch`).
- Peak of `tp2-embedding` 15973 MiB on GPU 0 with images, videos, long prompts and embeddings at the same time (~10 MiB free).
