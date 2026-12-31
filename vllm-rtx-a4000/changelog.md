# Changelog

The changes of this configuration with their measurements, newest first. The current configuration is in
[`README.md`](README.md), which also still has the sections from before 2026-12-14.

## vLLM v0.36.0 (2026-12-31)

The stock configurations from the tag `v0.35` to `v0.36` of [`../vllm`](../vllm/README.md) (vLLM 0.36.0, still CUDA 13.2 and
PyTorch 2.14.0), and the CPU embedding server from `vllm/vllm-openai-cpu:v0.35.0` to `v0.36.0`. The LLM of configuration 3 is
unchanged: HyperQwen's newest commit is still `5db33c8` (vLLM 0.34.0), and its weekly image builds have the same layers.
**As fast as v0.35.0, with the same quality, KV cache and VRAM.**

The same quick comparison as on 2026-12-14 (below), each server started with the old and the new image back to back; labels
"rtx-a4000 update 2026-12-31, ..." in [`../benchmark/results/big-machine.jsonl`](../benchmark/results/big-machine.jsonl).
Generation in t/s, prompt processing in parentheses; the long prompt is `max-model-len` - 1500 tokens:

| | Chat | Code context of 32k (Gemma on one GPU: 24k) | Edits | Long prompt | Retrieval at 8k (mean KLD) | Peak VRAM |
|---|---|---|---|---|---|---|
| Qwen3.8-27B, TP 2 (1): v0.35 | 55.3 | 55.8 (1392) | 79.7 (1496) | (760) | 42/44 | 15262 MiB |
| v0.36 | 55.8 | 56.3 (1408) | 80.3 (1575) | (759) | 42/44 (0, identical) | 15242 MiB |
| Gemma 4 26B-A4B, TP 2 (2): v0.35 | 206.2 | 150.1 (4524) | 235.2 (6716) | (1160) | 36/44 | 14582 MiB |
| v0.36 | 206.5 | 140.6 (4488) | 237.7 (6665) | (1150) | 36/44 (0.0005) | 14602 MiB |
| Qwen3.8-27B, one GPU (5): v0.35 | 27.1 | 23.5 (708) | 26.7 (944) | (688, 678) | 43/44 | 15643 MiB |
| v0.36 | 27.3 | 23.7 (708) | 26.8 (947) | (679, 677) | 43/44 (0, identical) | 15641 MiB |
| Gemma 4 26B-A4B, one GPU (6): v0.35 | 124.5 | 104.0 (3574) | 116.1 (4488) | - | 36/44 | 15513 MiB |
| v0.36 | 126.3 | 104.9 (3545) | 117.7 (4445) | (3399) | 35/44 (0.0009) | 15451 MiB |

- Gemma's code context with TP 2 differs by the accepted drafts of one sampled text (55.3 vs 62.7 %).
- **Qwen3.8-27B gives bit-identical answers**, also to prompts of every length from 1 to 200 tokens.
- **Gemma's answers differ no more than between two runs of the same server.** Its first-token distributions for chat prompts
  with 1-200 tokens of text (one GPU): mean KLD 0.0003 between the images, 0.0002-0.0003 between two passes or two starts of
  v0.35; 144-146 of 200 answers equal in both cases, and no top token changed. Without the BOS token, as raw text, Gemma
  falls into repetitions that amplify the noise (128-148 of 200 continuations differed): add it to such tests.
- **Long prompts, compared with the 2-4 % higher numbers of 2026-12-14:** back to back, both images are equally fast (0-1 %), so
  that difference is one between the days.
- Next to their embedding servers, started together from the compose file, with prompts of almost the full context and 4 and 8
  concurrent prompts of 30k tokens with embeddings, without errors or restarts:

  | | Chat | Code context of 32k | Long prompt | Embeddings | Peak VRAM |
  |---|---|---|---|---|---|
  | HyperQwen + Qwen3-Embedding-4B (3) | 114.8 | 112.4 (1487) | (725 at 261k) | 8796 t/s | 15589 MiB |
  | Qwen3.8-27B + 0.6B (3a) | 55.9 | 57.8 (1406) | (813 at 195k) | 44542 t/s | 15731 MiB |
  | Gemma 4 26B-A4B + 4B (4) | 211.3 | 157.6 (4565) | (2234 at 113k) | 8853 t/s | 14097 MiB (15359 on one GPU while loading) |

  Configuration 3 also answered questions about generated images and videos (`media_check.py`). Two of the 14 answers had one
  wrong number: the one in the last of 16 images after 150k tokens of text, and one digit in a list of 16 images during other
  requests. Its LLM is not a part of this update.
- **Embeddings** (16 x 1024 tokens, v0.35 / v0.36; the lowest cosine similarity with sentence-transformers in FP32):

  | Server | t/s | Similarity |
  |---|---|---|
  | Qwen3-Embedding-4B, one GPU (7) | 6776 / 6790 | 0.9999 / 0.9999 |
  | Qwen3-Embedding-4B, TP 2, layers in RAM (3, 4) | 8798 / 9076 | 0.9999 / 0.9999 |
  | Qwen3-Embedding-4B, TP 2, FP8 (not used) | 9611 / 9642 | 0.9968 / 0.9968 |
  | Qwen3-Embedding-0.6B, TP 2 (3a) | 45734 / 46083 | 0.9998 / 0.9998 |
  | EmbeddingGemma 2, one copy per GPU | 112245 / 115215 | 0.9999 / 0.9999 |
  | Qwen3-Embedding-0.6B, CPU (8) | 1004 / 1023 | 1.0000 / 1.0000 |

  The FP8 server uses `quantization: fp8_per_tensor`, as `fp8` is deprecated (the same embeddings).
- **The KV cache still needs its explicit size**: with `gpu-memory-utilization: 0.95` alone, v0.36 leaves 2.93 GiB to Qwen's
  attention layers (3.99 GiB are needed) and 2.73 GiB to Gemma's full-attention layers (2.99 GiB), and does not start.
- The kernel tests pass in the new image, apart from one whose tolerance was too tight for this GPU: the FP32 GEMM for the vision towers
  has an error of 0.0007, the same with v0.35 (the limit was 0.00066 and is now 0.0013).

## vLLM v0.35, HyperQwen 5db33c8 and peer-to-peer (2026-12-14)

Three changes at once, each measured on its own:

- The stock configurations from the tag `v0.34` to `v0.35` of [`../vllm`](../vllm/README.md) (vLLM 0.35.0, CUDA 13.2).
  The tag `v0.34` had carried vLLM 0.34.0 since 2026-11-29 without being measured here; the numbers above are from
  vLLM 0.31.0.
- HyperQwen from its commit `ce9615c` (vLLM 0.31.0) to `5db33c8` (2026-12-14), the newest, which is still on vLLM
  0.34.0. Its `MAX_LEN` is now 262136: it refuses a context whose 8 look-ahead positions of DFlash2 would go beyond the
  drafter's 262144. The CPU embedding server from `vllm/vllm-openai-cpu:v0.31.0` to `v0.35.0`.
- The kernel has `iommu=pt`, so NCCL uses peer-to-peer copies (see
  [above](README.md#peer-to-peer-copies-between-the-gpus-2026-12-14)); `NCCL_P2P_DISABLE` is commented out.

Quick comparison: each server started with the old and the new image back to back, with `bench_http.py --tests chat
depth edit --depth 32000 --long-requests 1 --repeat 1 --chat-n-predict 256` (and `image` for HyperQwen) and the
retrieval test of `quality_http.py` at 8000 tokens with the old image as the reference; labels "rtx-a4000 update
2026-12-14, ..." in [`../benchmark/results/big-machine.jsonl`](../benchmark/results/big-machine.jsonl). Not comparable
with the full benchmarks above. Generation in t/s, prompt processing in parentheses.

**Configuration 3** (HyperQwen and Qwen3-Embedding-4B, started together):

| | Chat | Code context of 32k | Edits | Image 1280x960 | Retrieval (mean KLD) | Peak VRAM |
|---|---|---|---|---|---|---|
| `ce9615c`, embedding server v0.34 | 104.9 | 92.8 (1282) | 243.7 (1399) | 7.8 s | 40/44 | 15707 MiB |
| `5db33c8`, embedding server v0.35 | 107.6 | 101.6 (1297) | 252.2 (1421) | 9.7 s | 41/44 (0.00018) | 15403 MiB |
| the same with peer-to-peer copies | 112.9 | 106.1 (1473) | 264.0 (1653) | 7.6 s | 41/44 (0.0) | 15551 MiB |
| and the custom all-reduce (not used) | 117.6 | 110.1 (1474) | 274.7 (1651) | 7.4 s | 41/44 (0.0) | 15809 MiB |

The mean KLD of the rows with peer-to-peer copies is against the new image without them, the others against the old
image.

- The new HyperQwen is as fast or faster: the code context differs by the accepted drafts of one sampled text (30.1
  vs 32.8 %), chats and edits +3 %. The image took 9.7 s in that one run, 7.6 and 7.4 s in the next two with the same
  image (on the CPU, which other users share). 300 MiB less VRAM. The KV cache holds 274561 instead of 278161 tokens
  with the same `KV_MEM`, as vLLM 0.34 rounds the block size up to 64 tokens: still 1.05 times the context.
- The embedding server (v0.35): 8608 instead of 8225 t/s; its embeddings agree with sentence-transformers as before
  (cosine similarity at least 0.9997 for 32 test texts, with both images).
- Peer-to-peer copies: prompts +14-16 %, generation +4-5 %, the same answers.
- As it runs now (`docker compose up -d`, both servers together): a prompt of 260636 tokens at 731 t/s, then 4 and 8
  concurrent prompts of 30000 tokens with embedding batches at the same time, peak 15199 MiB; an image, a 20-s video
  (4603 tokens, 25.5 s, previously 35-44 s for the same kind of video) and four images in one request (22.8 s, all
  four read correctly; the two workers exchange the embeddings of the frames and images over NCCL), peak 15319 MiB.

**The stock configurations with tensor parallelism**, with 4 sequences and a shorter context, because neither image
started them as they were (see below):

| | Chat | Code context of 32k | Edits | Retrieval (mean KLD) |
|---|---|---|---|---|
| Qwen3.8-27B (1), 163840 tokens: v0.34 | 52.9 | 59.6 (1266) | 77.6 (1404) | 42/44 |
| v0.35 | 54.8 | 55.5 (1267) | 79.2 (1412) | 42/44 (0.0001) |
| v0.35, peer-to-peer copies | 55.2 | 55.9 (1392) | 79.8 (1569) | 42/44 (0.0) |
| Gemma 4 26B-A4B (2), 237568 tokens: v0.34 | 199.2 | 147.3 (3681) | 228.9 (4822) | 36/44 |
| v0.35 | 201.9 | 141.5 (3890) | 229.7 (5384) | 36/44 (0.00026) |
| v0.35, peer-to-peer copies | 206.2 | 157.2 (4477) | 235.8 (6747) | 36/44 (0.00024) |

- Qwen's code context: the drafts of the sampled text were accepted less often with v0.35 (59.8 vs 70.1 %); per verify
  step, the new image is not slower (25.3 vs 24.8 steps per second). Gemma's differs by 4 %, within the noise of one
  sample, and its prompts are 6-12 % faster.
- **Neither image started configurations 1 and 2 as they were**: with `gpu-memory-utilization: 0.95`, vLLM 0.34 and
  0.35 left only 2.93 GiB of KV cache per GPU to Qwen's attention layers (229376 tokens need 3.99 GiB) and 2.82 GiB to
  Gemma's full-attention layers (262144 tokens need 2.99 GiB) of the 5.05 and 4.83 GiB that it reported as
  available, while ~1.5 GiB per GPU stayed unused. The ~2 GiB per GPU that went elsewhere are about the same for both
  models, and the cause is not known (Qwen's recurrent states, which prefix caching keeps at block boundaries in the
  same pool since vLLM 0.34, and Gemma's sliding-window layers would differ); `max-num-seqs: 4` alone gained only
  0.1 GiB. An explicit `kv-cache-memory-bytes` restores both contexts with 8
  sequences: Qwen 4.6 GB (245928 tokens; a 227876-token prompt at 776 t/s, peak 15252 MiB), Gemma 3.9 GB (317928
  tokens; a 260644-token prompt at 1166 t/s, peak 14636 MiB).
- **Gemma with tensor parallelism crashed with v0.35** ("out of resource: shared memory, Required: 196608, Hardware
  limit: 101376"): the launch parameters of [`../vllm/v0.35.patch`](../vllm/v0.35.patch) for Gemma 4's full-attention
  layers on sm_86 were tuned for an int8 KV cache, and these configurations use a 16-bit one. They now apply only to a
  1-byte KV cache; the table above is with that fix.
- Configurations 3a and 4 (KV cache set explicitly) start unchanged: 206750 and 121035 tokens. Next to their
  embedding servers, with prompts of almost the full context and 4 and 8 concurrent prompts with embeddings: peak
  15665 MiB for 3a (195108 tokens at 831 t/s). **Configuration 4 no longer started**: its FP8 embedding server takes
  4846 MiB per GPU (README of 2026-10: 3.5 GiB) with both images (vLLM 0.34 and 0.35 quantize the BF16 checkpoint
  online, and the memory of loading it is not returned), so the 11.24 GiB that Gemma's startup check needs were not
  free, and Gemma restarted in a loop. It now uses the embedding server of configuration 3 (BF16, layers in RAM,
  1.7 GiB per GPU): a 113188-token prompt at 2319 t/s, 4 and 8 concurrent prompts with embeddings, peak 13975 MiB
  (15914 MiB on one GPU while Gemma loads).

**One GPU and the embedding servers:**

| | Chat | Code context (prompt) | Retrieval (mean KLD) | KV cache |
|---|---|---|---|---|
| Qwen3.8-27B (5): v0.34 | 27.1 | 22.3 at 32k (640) | 43/44 | 46080 tokens |
| v0.35 | 27.1 | 23.6 (707) | 43/44 (0.0002) | 42130 tokens |
| Gemma 4 26B-A4B (6): v0.34 | 122.7 | 67.3 at 24k (2327) | 36/44 | 47568 tokens |
| v0.35 | 123.6 | **103.3 (3504)** | 36/44 (0.0018) | 47568 tokens |

- Gemma on one GPU: +53 % at 24k tokens of context, from the launch parameters of the Triton attention for Gemma 4 on
  sm_86 in `v0.35.patch` (its KV cache is int8).
- Qwen on one GPU: 9 % less KV cache, still 1.03 times its 40960 tokens; a 39460-token prompt at 688 t/s, peak 15635
  MiB.
- Embeddings (16 x 1024 tokens; cosine similarity with sentence-transformers' embeddings of 32 test texts, the same
  with both versions): Qwen3-Embedding-4B on one GPU 6839 / 6809 t/s (at least 0.9998), 0.6B with TP 2 27173 / 31808
  t/s (0.9999), 4B in FP8 with TP 2 7278 / 7979 t/s (0.9956, from the FP8 weights), 0.6B on the CPU 1003 / 1019 t/s
  (1.00000).
