# vLLM on the Radeon VII

vLLM for the Radeon VII (gfx906, 16 GB HBM2) on agx-z2e, as an alternative to
[`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii) on the same GPU and port (9932). Only one of the two fits on the
GPU at a time. The image is [`aiinfos/vllm-gfx906-mobydick`](https://github.com/ai-infos/vllm-gfx906-mobydick)
(vLLM v0.30.0 with ROCm 7.14 and custom gfx906 kernels; still its latest version on 2026-12-10) with a few fixes
([`Dockerfile`](Dockerfile), [`vllm-gfx906.patch`](vllm-gfx906.patch)) and, since 2026-12-10,
[our own gfx906 kernels](#gemma-4-kernels-mtp-and-131072-tokens-2026-12-10) ([`agx_gfx906`](agx_gfx906),
[`kernels.patch`](kernels.patch)), built by
[`../.github/workflows/deploy-docker-vllm-radeon-vii.yml`](../.github/workflows/deploy-docker-vllm-radeon-vii.yml).
**Since 2027-01-01, the image is vLLM v0.36.0** (our base image [`../vllm-gfx906`](../vllm-gfx906), of KIntegrated's
fork), tagged `vllm-gfx906:latest` and `vllm-gfx906:v0.36`. Qwen3.8 has the same context and answers as with v0.33.0 and is as fast
([below](#vllm-v0360-2027-01-01)). **Gemma 4 and Phai-A1 have not been tested with it**, as their checkpoints were not on the
computer; the tag `v0.33` is the last image that Gemma 4 was tested with.
The model is selected in [`docker-compose.yml`](docker-compose.yml). There are three configurations, all with an int8 KV
cache, prefix caching, and images and videos with the vision tower on the CPU, which takes no VRAM and no context
([images and videos](#images-and-videos-2026-10-29)); the first two with the language model entirely on the GPU and
8 GiB of CPU KV offloading (2026-10-14):

| Configuration | Model | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|---|
| [`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml) (default) | Gemma 4 26B-A4B QAT, int4 bit-exact with Google's Q4_0 (built locally, see below), [int4 MTP drafter, 3 drafted tokens](#gemma-4-kernels-mtp-and-131072-tokens-2026-12-10) | 131072 | 15982 MiB of 16368 | 16.7 GiB (8 GiB of it the KV offloading, 1.4 GiB the embedding) | chat 177 t/s; 151/145/128/101 t/s at 6.4k/16k/36.5k/100k tokens of context; code edits 210 t/s | 1435/1329/1136/781 t/s at 6.4k/16k/36.5k/100k, 686 t/s for 129.5k | better than [`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii) in everything but images (2026-12-10); an image ~9 s, a video 6 frames |
| [`config-qwen3.8-27b.yaml`](config-qwen3.8-27b.yaml) | Qwen3.8-27B GPTQ int4 with int4 embedding and lm_head | 33792 | 16246 MiB of 16368 | 11.6 GiB (8 GiB of it the KV offloading, 0.6 GiB the embedding) | 44 t/s, chat 43 t/s; 37/30/25 t/s at 6.4k/16k/28k | 240/179/136 t/s at 6.4k/16k/28k, 125 t/s for 32.3k | faster than llama.cpp up to ~28k tokens of context, which fits more context; an image ~30 s (llama.cpp: ~14 s), a video ~2000 tokens |
| [`config-phai-a1-35b-1m-262k.yaml`](config-phai-a1-35b-1m-262k.yaml) | [Phai-A1-35B-1M](#phai-a1-35b-1m-2026-11-22) W4A16 (built locally), 7.2 GiB of the experts in RAM, no MTP | 262144 | 15281 MiB | ~20 GiB (7.2 GiB experts) | chat 36 t/s; 35/32/28 t/s at 6.4k/16k/36.5k | 298/265/212 t/s at 6.4k/16k/36.5k; a 260k prompt did not finish in an hour | [`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii) is better: 50 t/s, 300 t/s for 260k. Measured on v0.30.0; not tested on v0.33.0 or v0.36.0 (its int8 layers now have their own kernels, [8-bit weights](#vllm-v0330-2026-12-12-and-2026-12-13)) |

**Compared with the llama.cpp presets on this GPU:**

- **Gemma: vLLM is better since 2026-12-10.** It fits 1.5 times the context (131072 vs 86016), generates 42-61 %
  faster (chat 177 vs 125 t/s, 151/145/128 vs 107/95/80 t/s at 6.4k/16k/36.5k tokens of context) and processes prompts
  12-13 % faster (1435/1329/1136 vs 1281/1190/1008 t/s); a conversation that returns after others continues in 0.8 s.
  llama.cpp encodes images faster (6.8 vs 9 s).
- **Qwen: vLLM is faster for short and medium contexts, llama.cpp for long ones.** vLLM generates 45 % faster in chat
  (43.2 vs 29.9 t/s, without speculative decoding vs llama.cpp's MTP), 31 % faster at 6.4k tokens of context, 10 %
  faster at 16k and as fast at 28-30k (24.7 vs 24.3 t/s). llama.cpp fits 1.4 times the context (47104) and processes
  long prompts up to 1.7 times as fast.

The reasons for Qwen, and for Gemma before [2026-12-10](#gemma-4-kernels-mtp-and-131072-tokens-2026-12-10):

1. **Memory.** Qwen's weights take as much as llama.cpp's GGUF (13.25 vs 13.27 GiB), Gemma's 0.8 GiB more (14.04 GiB:
   the embedding and the lm_head are untied, and the MoE kernel needs 0.36 GiB of zero points). vLLM's runtime
   (HIP kernels, activations and scratch buffers, CUDA graphs, and the recurrent state or the sliding-window cache for
   a whole prefill chunk) takes another 1.0-1.35 GiB, so only 0.9-1.3 GiB are left for the KV cache. The int8 cache
   needs ~20 KiB per token for Gemma (like llama.cpp's q8_0) and ~33 KiB for Qwen (llama.cpp: 44 KiB).
2. **Attention.** The fast custom gfx906 flash attention of the image supports only head sizes up to 256 and only an
   fp16 KV cache. Gemma 4 has global layers with head size 512, so vLLM uses Triton attention for all of its layers,
   and an fp16 KV cache for Qwen fits only ~11k tokens. Triton attention on gfx906 (no matrix cores) slows down much
   more with the context length than llama.cpp's flash attention, in prompt processing above all: at 32k tokens of
   context, Gemma's 5 global layers take ~2 s per 512-token chunk.
3. **Speculative decoding** (MTP) does not fit next to a useful context: Qwen's MTP head is another 15-28 % faster
   (51-56 t/s in chat) but leaves 4.6-9k tokens of context, and Gemma's separate MTP drafter (0.8 GB) does not fit at
   all.

Returning to a long conversation is faster with vLLM, as prefix cache blocks evicted from the GPU are kept in RAM
(Gemma: 0.2 s instead of 27 s for a 15000-token prompt).

The benchmark tools are in [`../agx_ai/benchmark`](../agx_ai/benchmark) (`bench_http.py` supports vLLM); the commands
are at the end.

## Hardware

| | |
|---|---|
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-38-generic) |
| CPU | AMD Ryzen Threadripper 3970X (32 cores, 64 threads) |
| RAM | 128 GB DDR4-2666 (8 x 16 GB Kingston 9965745-002.A00G unbuffered DIMMs, ECC), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | AMD Radeon VII, used only for this server (the RTX 3090 in the same machine runs [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090)) |
| GPU architecture | GCN 5.1 (Vega 20, gfx906), 60 CUs, PCIe 3.0 x16 |
| VRAM | 16 GB HBM2 (16368 MiB) |

## Setup

```sh
# Gemma: build the checkpoint (downloads Google's 14.4 GB Q4_0 GGUF and ~2.5 GB of the unquantized QAT checkpoint;
# ~10 min on the CPU and ~30 GB of RAM). The script is a command in the NVIDIA image of ../vllm; this image runs it
# from ../vllm instead.
docker run --rm -v "$PWD/../agx_ai/vllm":/src:ro -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub \
    -v ~/.cache/vllm-models:/out --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-gfx906:latest \
    /src/repack/gemma4_qat.py --embed-bits 16 --lm-head-bits 4 \
    --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-embed16-head4
# Gemma's MTP drafter in int4 with the lm_head's rows of the 28928 most frequent tokens (97 MiB; downloads 0.8 GB)
docker run --rm -v "$PWD/..":/work:ro -w /work \
    -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out --entrypoint python3 \
    ghcr.io/agenttix/agx-ai/vllm-gfx906:latest -m agx_ai.vllm.quantize.gemma4_assistant \
    --repo google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant --draft-vocab vllm/gemma4_draft_vocab.txt:65536 \
    --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-assistant-v
# Qwen: download the checkpoint (14.8 GB) into the Hugging Face cache
docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub --entrypoint hf \
    ghcr.io/agenttix/agx-ai/vllm-gfx906:latest download JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB --revision mtp-int8
docker compose -f ../llama-cpp-radeon-vii/docker-compose.yml stop
docker compose up -d
```

The image is built from the repository's root context too (`streamed_tower.py`):
`docker build --build-context patches=agx_ai/vllm/patches -t ghcr.io/agenttix/agx-ai/vllm-gfx906:v0.36 vllm-radeon-vii`.
Since 2026-12-18 it has `weights-in-ram.patch` for the variant of
[`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding/README.md#weights-in-ram-next-to-mistral-5-nano-2026-12-18)
with the weights in RAM: Qwen3-VL's vision tower and token embedding in pinned RAM (`VLLM_STREAM_VISION_TOWER=1`,
`VLLM_EMBED_TOKENS_UVA=1`, off by default) and pinned RAM of exactly each weight's size for vLLM's prefetch offloading
(PyTorch's allocator rounds up to the next power of two).
From 2026-12-19, `score-order.patch` kept the order of the images and texts in `/rerank` and `/score`, which vLLM does itself since v0.35
([details](../vllm-radeon-vii-embedding/README.md#several-images-per-input-2026-12-19)).

The first start of a configuration compiles its kernels in a temporary server and takes 6-9 min
([why](#first-starts-damaged-the-weights-2026-12-10)); later starts take ~1.5-3 min (the compile caches are in the
`vllm-cache` volume). The model ids, the port and the API key (`LLAMA_API_KEY` of
[`../llama-cpp/llama-cpp.env`](../llama-cpp/README.md)) are the same as for llama.cpp, so clients such as
LiteLLM work with either server, as long as the prompts fit in the context of the one that runs.

## vLLM v0.36.0 (2027-01-01)

KIntegrated's branch `gfx906/v0.36.0`, still with PyTorch 2.13.0 and ROCm 7.14. The patches were ported with a three-way merge of each
file. What changed in them:

- **KV blocks of 16 tokens again.** v0.36.0 makes them 64 tokens long, which `agx_gfx906/attn16.py` declined, so that Triton's
  attention ran without a message: Qwen3-VL-Embedding-2B at 4930 instead of 5510 t/s, the reranker at 4930 instead of 5750 t/s.
- Qwen3.5/3.8 has a model of its own for AMD GPUs now (`models/qwen3_5/amd`): the quantized embedding and the CPU vision tower moved
  there, and the hook for the encoder's inputs to `v1/worker/gpu/mm/encoder_runner.py` (the V1 model runner is gone).
- The CPU vision towers normalize the pixels themselves, as the processor now passes raw ones. Qwen3.8 answers images and videos right; Gemma's tower was not tested.
- Dropped, as vLLM does it itself: the offloading of the embedding (`cpu-offload-params: embed_tokens`) and `score-order.patch`.

**The embedding model and the reranker are as fast as with v0.33.0, with the same results and RAM**
([numbers](../vllm-radeon-vii-embedding/changelog.md#2027-01-01-vllm-v0360)), and the kernel tests pass (`test_attn16.py`,
`test_encoder_attn.py`, `test_gemv8.py`, `test_prefill_tiles.py`).

**Qwen3.8-27B keeps its 33792 tokens of context**, after two fixes:

- **The switch `VLLM_GDN_PREFILL_CHECKPOINTS=0`** ([`vllm-gfx906.patch`](vllm-gfx906.patch), set in
  [`docker-compose.yml`](docker-compose.yml)). v0.36.0 saves the recurrent states of the Gated DeltaNet layers inside a prefill chunk also on
  AMD GPUs (v0.33.0: only with FlashInfer), and reserves a third state per layer for it: 1.54 instead of 1.37 GiB of KV cache for
  33792 tokens, or 28800 tokens in the same memory. Without it, the last chunk of a prompt is split at the block boundary, as before.
- **The embedding goes to RAM before the layers are created** ([`kernels.patch`](kernels.patch), for Qwen3.5/3.8 and Gemma 4). v0.36.0 offloads
  the embedding itself (`cpu-offload-params: embed_tokens`), but after creating the whole model on the GPU. That leaves a hole of 0.6 GiB in
  the allocator's memory, which `empty_cache()` cannot release as it is off on gfx906, and the capture of the CUDA graphs ran out of memory.

One quick run each, back to back (`bench_http.py --tests chat depth image`, `quality_http.py --tests retrieval --depth 8000`):

| Qwen3.8-27B | v0.33.0 | v0.36.0 |
|---|---|---|
| KV cache | 34998 tokens | 34998 tokens |
| Chat | 42.7 t/s | 43.8 t/s |
| Depth 6.4k: prompt / generation | 237.9 / 36.6 t/s | 247.9 / 38.2 t/s |
| Depth 16k: prompt / generation | 178.1 / 30.0 t/s | 191.4 / 32.0 t/s |
| Image of 1280x960 | 27.3 s | 28.0 s |
| Retrieval | 41/44 | 41/44, 44/44 answers identical, mean KLD 0.0004 |
| Peak VRAM | 16122 MiB | 16246 MiB of 16368 |

The peak is the same with a 32300-token prompt (137.9 t/s), an image and a video. **The KV offloading works with the V2 model runner**, the only
one left, which crashed with it until v0.33.0 (`VLLM_USE_V2_MODEL_RUNNER=0` now stops the start): a conversation of 8030 tokens that
others had evicted from the GPU continued after 1.6 s instead of 33.8 s, with the same answer.

## vLLM v0.33.0 (2026-12-12 and 2026-12-13)

aiinfos' fork stopped at v0.30.0, so the image now builds on our own base image [`../vllm-gfx906`](../vllm-gfx906):
vLLM v0.33.0 of [KIntegrated/vllm-gfx906-mobydick](https://github.com/KIntegrated/vllm-gfx906-mobydick) with the same
PyTorch 2.13, ROCm 7.14 and Triton 3.8.0, built from source by its own workflow. The three patches were ported with a three-way merge; the fork
already has three of our earlier fixes (the quantized MTP embedding of Qwen, `_seq_lens_cpu` of the Triton attention,
the video loader). Four new problems of v0.33.0 on this GPU:

1. **Corrupted weights (Qwen3.8 answered NaN).** vLLM v0.33.0 sets `max_split_size_mb:20` while it loads the model
   and runs the profile, so that the profile's estimate of the KV cache stays exact. PyTorch then never splits a free
   block larger than 20 MiB: each repacked weight of exllama got new memory, the allocator's cache grew by ~180 MB per
   layer until the GPU was full, and PyTorch released its cached `expandable_segments` memory. From that layer on
   (layer 17), all quantized weights differed from v0.30.0's and their scales were NaN (checksums of all 1497
   tensors). Emptying the cache after each layer (`torch.cuda.empty_cache()`) corrupted them too, so releasing
   expandable-segment memory while other memory of the same segment is in use is itself unsafe on ROCm 7.14 with this
   driver. Fix ([`vllm-gfx906.patch`](vllm-gfx906.patch)): no split limit on gfx906; the configurations set
   `kv-cache-memory-bytes`, so the estimate it protects is not used. The weights are then identical to v0.30.0's.
2. **Changed answers of Qwen3.8 (retrieval 35/44 instead of 41/44, mean KLD 0.073).** The fork leaves the output
   buffer of the Gated DeltaNet layers uninitialized in decode steps on gfx906 (`GFX906_GDN_EMPTY_CORE_OUT`, a
   ~3 µs/layer shortcut). With the zero fill (`ENV GFX906_GDN_EMPTY_CORE_OUT=0` in the [`Dockerfile`](Dockerfile)),
   all 44 answers are identical to v0.30.0's and the mean KLD is 0.0006.
3. **Gemma 4's MTP drafter drafted nothing useful with more than one token, in 8 of 12 starts.** The acceptance was
   0 % for the whole run of a server (chat 42 instead of 168 t/s), or a memory fault ended it (`index_copy_` of the
   reduced draft vocabulary); the other starts drafted, but differently from each other. The same configuration without
   `expandable_segments` drafted in 5 of 5 starts, always the same tokens: the cause is the one of problem 1, as vLLM
   v0.33.0 empties PyTorch's cache (`empty_cache()`) several times during its startup (after the profile run, the
   KV cache allocation and the CUDA graphs), and each release of `expandable_segments` memory can corrupt other memory
   of the same segment. Fix ([`vllm-gfx906.patch`](vllm-gfx906.patch)): `empty_cache()` does nothing on gfx906 with
   `expandable_segments` (5 of 5 starts drafted). The memory stays in PyTorch's cache for vLLM's later allocations,
   which costs Qwen3.8 ~440 MiB more at the peak (16111-16125 instead of 15685 MiB of 16368, with a full-context
   prompt of 32292 tokens) and Gemma 4 nothing (15901-15953 vs 15917-15955 MiB). (The debugging went first through
   the drafting code: the attention metadata of the drafting steps, the slot mapping and the draft vocabulary were
   right in the bad starts too, and an extra synchronization or copy of the hidden states seemed to help, by chance.)
4. **Gemma 4 generated 33 % slower (chat 115 instead of 166-173 t/s, 92-100 instead of 125-132 t/s at 32k), and
   Qwen3.8 5-8 % slower.** Only with top-k sampling (Gemma's default top-k 64, Qwen's 20): greedy decoding, temperature
   alone and top-p alone were as fast as on v0.30.0 (Gemma, 256 tokens: 166-185 t/s on both), top-k 64 alone 109-118
   instead of 161-167 t/s. The fork's sort-free top-k for k <= 64 (`VLLM_GFX906_SORT_FREE_SMALL_K`, on by default) uses `torch.topk` over the vocabulary and syncs with the host twice per step instead of vLLM's Triton top-k.
   Fix: `ENV VLLM_GFX906_SORT_FREE_SMALL_K=0` in the [`Dockerfile`](Dockerfile) (top-k 64: 159-165 t/s).

Also fixed: the fork's sort-free top-k sampler raised on an empty batch, which the rejection sampler passes in a step
without drafted tokens, and killed the engine at Gemma's first request.

Also for [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding) (2026-12-13): symmetric 8-bit GPTQ weights are
dequantized in PyTorch and multiplied with `torch.matmul` (fp32 sums) instead of exllama's kernels, which sum in fp16.
Exllama's kernel for up to 50 tokens overflowed with the int8 Qwen3-Embedding-4B (NaN embeddings for all texts of up to
50 tokens), and for more tokens exllama multiplies the dequantized weights with `hipblasHgemm`, whose fp16 sums gave a
relative error of 1.3e-2 instead of 1e-3 (in a test with random 8-bit weights; the dequantized weights themselves were
exact). The int4 models use the same `hipblasHgemm` path for their prompt chunks (relative error 0.5-1.7e-2 in
the same test with random int4 weights of their shapes, 2.8e-4 with fp32 sums), but fp32 sums there changed nothing
measurable (2026-12-14, an overlay that dequantized the int4 weights of prompt chunks of more than 50 tokens in PyTorch
for `torch.matmul`; one run each, retrieval at 8k tokens against the quick run of 2026-12-13):

| Model | Prompt sums | Prompt 6.4k / 28-32k | Retrieval | Answers identical | Mean KLD |
|---|---|---|---|---|---|
| Qwen3.8-27B | exllama (fp16) | 239 / 136 t/s | 41/44 | 44/44 | 0.00044 |
| Qwen3.8-27B | fp32 | 206 / 125 t/s | 41/44 | 44/44 | 0.00035 |
| Gemma 4 26B-A4B | exllama (fp16) | 1429 / 1111 t/s | 35/44 | 42/44 | 0.0037 |
| Gemma 4 26B-A4B | fp32 | 1005 / 875 t/s | 35/44 | 39/44 | 0.0054 |

The differences are within the noise of a run with MTP (the same image differed by a KLD of 0.0037 from its run of the
day before), and the prompts were 9-30 % slower, so exllama's path stays. (Qwen3.8's decode fell to 1.9 t/s with the
overlay, as its branch on the token count was inside the torch-compiled code; this does not matter for the result.)
This path dequantized the whole matrix on every call, also for one token: 160-490 us per layer of 2-16 MiB at 1-3
tokens instead of exllama's 20-40 us (2026-12-14, eager launches), which would have slowed down the decode steps of
Phai-A1, whose dense layers are int8.

**int8 kernels (2026-12-14).** The 8-bit weights now stay in GPTQ's layout (`[K / 4, N]` int32) for two kernels of
[`agx_gfx906/gemv.hip`](agx_gfx906/gemv.hip), behind the custom op `w8_linear` of
[`agx_gfx906/gemv.py`](agx_gfx906/gemv.py) (which chooses at run time, so torch.compile does not trace a branch on the
token count) and `VLLM_GFX906_GEMV4`:
- `gemv8_kernel` for 1-5 tokens, built like `agx_gemv4` (K in segments for ~500 waves, the last one adding up the
  partial sums): `v_perm` turns each pair of bytes into exact FP16 values (`0x64` as the exponent byte, minus 1152),
  `v_dot2_f32_f16` sums them in FP32, and the scale of the group (any multiple of 32; Phai-A1 has 128) multiplies each
  chunk of 32 values. One chunk per loop iteration was the fastest (2 and 4: up to 30 % slower).
- `dequant8_kernel` for more tokens: the FP16 matrix in one pass (3 PyTorch kernels before), bit-identical to the
  PyTorch dequantization, then `torch.matmul` as before.

Relative error against FP64 2.6-5.4e-4 for 1-64 tokens (also with `VLLM_GFX906_GEMV4=0`, the PyTorch path), also with activation channels at 1000 (exllama's 8-bit kernel:
NaN). Time per call in HIP graphs over 40 distinct matrices ([`test_gemv8.py`](test_gemv8.py); the torch column is the
path before):

| Shape (K x N, group) | 1 token: gemv8 / exllama / torch | 5 tokens: gemv8 / exllama / torch | 64 tokens: dequant8 + matmul / torch |
|---|---|---|---|
| 2048 x 4096, 128 | 16 / 25 / 360 us | 19 / 45 / 360 us | 164 / 388 us |
| 2048 x 8192, 128 | 24 / 28 / 628 us | 30 / 49 / 628 us | 264 / 686 us |
| 4096 x 2048, 128 | 16 / 29 / 398 us | 21 / 50 / 398 us | 230 / 450 us |
| 2560 x 9728, 32 | 34 / 39 / 907 us | 45 / 55 / 899 us | 396 / 1012 us |
| 9728 x 2560, 32 | 36 / 55 / 1939 us | 43 / 74 / 1939 us | 1294 / 1940 us |

End to end on the rebuilt image against the v0.33 image, one quick run each back to back with the Qwen4 services
stopped: the int8 Qwen3-Embedding-4B gave the same embeddings for 8 short texts, 6 of them of 2-5 tokens (the GEMV) and 2
of 6-7 tokens (cosine similarity 0.999999-1.000000 to the old path) and 2024 t/s for texts of 500 tokens on both (100 MiB less at the peak, 7279 vs
7379 MiB); Gemma 4 chatted at 167.4 vs 169.4 t/s (acceptance 58.8 vs 58.5 %) and Qwen3.8 at 42.8 vs 42.7 t/s with the
same peak VRAM (their int4 layers use the same files, unchanged). No model on agx-z2e decodes through int8 layers now:
Phai-A1's speed with the kernels is untested, as its checkpoint is no longer here (TODO.md).

Quick comparison with all four fixes (one run each, back to back on 2026-12-13, `--tests chat depth --repeat 1
--chat-n-predict 256 --long-requests 1`, retrieval at 8k tokens with speculative decoding on):

| Model | Image | Chat | Prompt / generation at 28-32k tokens | Peak VRAM | Retrieval |
|---|---|---|---|---|---|
| Gemma 4 26B-A4B | v0.30.0 | 174.5 t/s (acceptance 60.7 %) | 1169 / 138.5 t/s | 15917 MiB | 35/44 |
| Gemma 4 26B-A4B | v0.33.0 | 169.6 t/s (acceptance 58.6 %) | 1172 / 139.4 t/s | 15901 MiB | 35/44, 42/44 answers identical, mean KLD 0.0040 |
| Qwen3.8-27B | v0.30.0 | 40.0, 41.1 t/s | 132.4 / 24.3, 21.5 t/s | 15685 MiB | 41/44 |
| Qwen3.8-27B | v0.33.0 | 42.9, 41.9 t/s | 133.0 / 24.7, 24.6 t/s | 16125 MiB | 41/44, 44/44 identical, mean KLD 0.0006 |

Gemma 4's acceptance over five starts of each image before fix 4: 55-60 % on both (v0.30.0: 1169-1183 of 2058-2115
drafted tokens accepted, v0.33.0: 1176-1182 of 2073-2079). The KV caches have the same number of tokens (Gemma
133459, Qwen 34998). Each new problem showed only with real requests: the speed benchmark of Qwen3.8 ran at full speed
on NaN weights, so check the answers ([`../agx_ai/benchmark/quality_http.py`](../agx_ai/benchmark/quality_http.py))
before the speed, and problem 3 depended on the start, so start a server several times.

The final image, started once more from each production YAML (2026-12-13): Gemma 4 processed a 129500-token prompt at
677 t/s (686 before), chatted at 166 t/s with 57.5 % acceptance and answered the same before and after it, with a peak
of 16100 MiB; Qwen3.8 processed 32292 tokens at 125 t/s and chatted at 42.8 t/s, peak 16130 MiB. Gemma's starts on
v0.33.0 log one `expandable_segments: memory mapping failed` when the KV offloading allocates its buffers at the limit
of the GPU, after which PyTorch frees cached memory itself; all 6 such starts drafted and answered right (TODO.md).

The Qwen4 services of [`../vllm-rtx3090/qwen4.md`](../vllm-rtx3090/qwen4.md) (the Radeon VII expert worker, whose binary is
identical as the image has the same hipcc, and the vision service) and Flash-Next's worker also run on it.

The embedding models of [`../vllm-radeon-vii-embedding`](../vllm-radeon-vii-embedding) use the v0.33 image.

**Embedding kernels (2026-12-14).** [`agx_gfx906/encoder_attn.py`](agx_gfx906/encoder_attn.py) computes the
bidirectional attention of embedding models (`ENCODER_ONLY` layers of the Triton backend) with PyTorch's SDPA instead of
Triton's prefill kernel, and [`agx_gfx906/rocblas_tuned.py`](agx_gfx906/rocblas_tuned.py) runs FP16 linear layers of at
least 2048 tokens with the fastest rocBLAS solution of their shape (opt-in: `VLLM_GFX906_ROCBLAS_TUNE=1`). EmbeddingGemma 2:
13421 -> 28585 t/s with the same embeddings
([`../vllm-radeon-vii-embedding/README.md`](../vllm-radeon-vii-embedding/README.md#kernels-2026-12-14)). The models of
this directory are decoders and do not set the variable, so they do not use either.

**Prefill tiles of the unified attention (2026-12-14).** `kernels.patch` launches Triton's unified attention for prompt
chunks on gfx906 with 16 query tokens per program instead of 4, in two stages, when a KV head serves 4 query heads of
128 and the KV cache is FP16: 2.0-2.3x faster attention, Qwen3-Embedding-4B 2030-2047 -> 2191-2199 t/s
([`test_prefill_tiles.py`](test_prefill_tiles.py),
[`../vllm-radeon-vii-embedding/README.md`](../vllm-radeon-vii-embedding/README.md#kernels-2026-12-14)). The models of
this directory have an int8 KV cache, so they keep the old tiles.

**FP16 attention of prompt chunks in HIP (2026-12-14).** [`agx_gfx906/attn16.hip`](agx_gfx906/attn16.hip) computes the
causal attention of prompt chunks over an FP16 cache with heads of 128 (block size 16, no window, any number of
sequences) like the int8 prefill kernel of `attn.hip`, with `v_dot2_f32_f16`: 2.7-2.9x faster than the tuned tiles
above, the same error against an FP32 reference ([`test_attn16.py`](test_attn16.py)), Qwen3-Embedding-4B 2175-2197 ->
2316-2330 t/s. It reads K from a copy with the keys of a head side by side: in vLLM's cache they are 4 KiB apart, which
made the kernel 26 % slower at 8k tokens of context ([`../vllm-radeon-vii-embedding/README.md`](../vllm-radeon-vii-embedding/README.md#kernels-2026-12-14)).
`kernels.patch` calls it before the tiles; `VLLM_GFX906_ATTN16=0` turns it off. The models of this directory have an
int8 KV cache and are not affected.

## Gemma 4: kernels, MTP and 131072 tokens (2026-12-10)

Until now, llama.cpp was better for Gemma 4 26B-A4B on this GPU: vLLM fit 47104 tokens without the MTP drafter, and its
attention slowed down with the context. Now vLLM is faster everywhere and fits more. Generation in t/s, prompt processing
in parentheses (`bench_http.py`; llama.cpp: b12230, 2026-11-12):

| | vLLM before | + attention kernels | + MTP 2 | + linear kernels | **final: MTP 3, ctx 131072** | llama.cpp |
|---|---|---|---|---|---|---|
| Context | 47104 | 47104 | 86016 | 86016 | **131072** | 86016 |
| Chat | 106 | 108 | 129 | 173 | **177** | 125 |
| 6.4k tokens | 69 (804) | 101 (1545) | 117 (1437) | 155 (1439) | **151 (1435)** | 107 (1281) |
| 16k | 58 (532) | 98 (1446) | 112 (1332) | 145 (1333) | **145 (1329)** | 95 (1190) |
| 32-36.5k | 45 (342) | 93 (1296) | 104 (1138) | 134 (1138) | **128 (1136)** | 80 (1008) |
| 100k | - | - | - | - | **101 (781)** | - |
| Code edit | - | - | 144 | 192 | **210** | - |
| Full context | (263 at 45.6k) | | | | **(686 at 129.5k)** | (748 at 84.5k) |
| Peak VRAM | 16280 MiB | 15806 MiB | 15439 MiB | 15347 MiB | **15982 MiB** | 16291 MiB |

**Attention kernels** ([`agx_gfx906/attn.hip`](agx_gfx906/attn.hip)). gfx906 has no matrix cores, so Triton's
`tl.dot` ran at ~1 TMAC/s on it, but `v_dot4` multiplies int8 values at up to 27 TMAC/s, and the KV cache is int8 already.

- Prefill: a wave holds 64 query rows, one per lane, and broadcasts the keys and values from scalar registers, so that no
  sum runs over the lanes. A 480-token chunk at 32k tokens of context takes 31-36 ms per global layer instead of ~417 ms
  (512 tokens) with Triton, and 0.65 instead of 6.3 ms per sliding-window layer.
- The prompt chunk is 480 instead of 512 tokens: that is 120 workgroups per layer, twice the 60 CUs.
- Decoding: the keys are split into segments for 240-720 waves; 0.26 ms per global layer at 36k tokens for one token and
  0.5 ms for three.
- What mattered for the compiler: an explicit workgroup size with `amdgpu_waves_per_eu`, without which it limited itself to
  64 registers and spilled; small tiles (16 keys in decoding: twice as fast as 32, which spilled); and folding sums at once
  instead of keeping 64 of them.

**Linear kernels** ([`agx_gfx906/gemv.hip`](agx_gfx906/gemv.hip)). With MTP, a step of three tokens took twice as long as one
of one token. The profile (torch profiler, 18 ms per step) showed the dense int4 layers first (6.8 ms, 120 calls of
exllama's kernel at ~42 us each, for matrices that the memory could deliver in ~8 us), then the experts (3.2 ms) and the
router's 128 x 2816 matrix (1.6 ms in Triton's matmul). Times per call in a graph:

| Matrix (K x N) | exllama, 1 token | ours | exllama, 3 tokens | ours |
|---|---|---|---|---|
| 2816 x 4224 (gate and up) | 25.6 us | 17.0 us | 43.4 us | 21.0 us |
| 2112 x 2816 (down) | 19.4 us | 12.4 us | 39.2 us | 14.7 us |
| 4096 x 2816 (attention output) | 24.5 us | 17.0 us | 44.6 us | 20.6 us |
| Router, FP16 | 122 us | 10.7 us | 120 us | 12.3 us |

The results are also closer to the exact product (relative error 2e-4 instead of 6e-4).

**Memory.** With the drafter and 86016 tokens, the first attempts ran out of memory. Found with PyTorch's memory history
(`torch.cuda.memory._record_memory_history`):

| Change | VRAM |
|---|---|
| The KV cache of the 5 global layers was padded to twice its size (the fix of [`../vllm/v0.34.patch`](../vllm/v0.34.patch)) | 86391 instead of 47104 tokens in the same 1.28 GB |
| Embedding in pinned RAM (`cpu-offload-params: [embed_tokens]`), there in FP16 instead of int4 | -0.37 GiB |
| Drafter in int4 ([`quantize/gemma4_assistant.py`](../agx_ai/vllm/quantize/gemma4_assistant.py)), without its own embedding | -0.6 GiB |
| Its lm_head for the 28928 most frequent tokens ([`draft_vocab.py`](../agx_ai/vllm/draft_vocab.py)): exllama's scratch buffer for 262144 | -0.5 GiB at the peak |
| RoPE values computed for the current tokens instead of tables for all positions (`VLLM_ROPE_ON_DEMAND`, on by default; since 2026-12-15 also in `get_cos_sin`, whose missing table crashed the vision towers of Qwen2-VL, Qwen2.5-VL and Qwen3-VL at startup: the same image embeddings as with the table, cosine similarity 1.000000) | -0.25 GiB |
| Buffers of Triton's 128 decoding segments, unused with our kernels | -0.25 GiB |
| `HSA_SCRATCH_SINGLE_LIMIT` = 32 MiB: less scratch memory kept by ROCm | -0.11 GiB for Gemma, but +60 MiB at the peak for Qwen3.8-27B; not used |
| Triton's autotuner clears the cache with 32 instead of 256 MiB | needed for the first start |

**The drafter garbled the first answer.** With MTP, the first answer after a start had hyphens and underscores for spaces
("The-long and-the-unco-"), and with the KV offloading every answer to the same prompt. vLLM v0.30 fills the scales of the
int8 KV cache with 1.0 at the first forward pass of each attention layer. The drafter's layers share the target's cache, so
its first draft, after the first prompt, reset the scales of six layers. v0.35 no longer fills them; `kernels.patch` removes
it here. Speed and draft acceptance looked plausible all the time: read the text too.

**Quality.** `quality_http --tests retrieval --logprobs 20` without MTP at 9k and 33k tokens of context, compared with the
image's kernels (Triton attention, exllama; `VLLM_GFX906_ATTN_I8=0 VLLM_GFX906_GEMV4=0`):

| Run | Correct | Answers identical | Mean KLD | 99 % KLD | Changed top tokens | Time |
|---|---|---|---|---|---|---|
| Image's kernels (reference) | 73/88 (64/64 single, 9/24 two-step) | - | - | - | - | 265 s |
| The same again (noise floor: the experts' sums are not deterministic) | 73/88 | 84/88 | 0.0026 | 0.089 | 4 of 594 | 264 s |
| **Our kernels** | 73/88 | 84/88 | 0.0034 | 0.089 | 4 of 596 | 85 s |

Against an FP32 reference, the attention's output differs by ~1.5 % in prefill (Q rounded to int8) and ~0.4 % in decoding.

**Draft length.** 3 drafted tokens against 2, with 131072 and 86016 tokens of context: chat 176 vs 173, 6.4k 153 vs 155,
36.5k 129 vs 134, code edits 212 vs 192 t/s.

Not done: kernels for the experts (3.2 ms of the 18 ms step; the image's own gfx906 kernels), the sorting of the experts and
the other small launches (~3 ms), more than one sequence at a time (the attention kernels take one), and Qwen3.8-27B, whose
6 query heads per KV head the attention kernels do not support (its linear layers have group size 128, gemv.hip 32).

## Checkpoints (2026-10-09)

vLLM v0.30.0 no longer loads GGUF files, so the GGUFs of the llama.cpp presets cannot be used. The checkpoints are
in the same Hugging Face cache (`~/.cache/huggingface/hub`) where possible, and in `~/.cache/vllm-models` (mounted as
`/models`) when built locally.

### Gemma 4 26B-A4B QAT

Google's quantization-aware training (QAT) targets ggml's Q4_0: int4 with an fp16 scale per block of 32 weights,
symmetric. That is exactly compressed-tensors' int4 `pack-quantized` format with group size 32, which vLLM runs with
its exllama and gfx906 W4A16 MoE kernels, so Google's own Q4_0 GGUF can be converted without any rounding.

The int4 checkpoints of this model on Hugging Face are not on Google's grid. For
[`cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4`](https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4)
(int4, group size 32, made with an MSE observer), compared block by block with Google's GGUF (64 rows of two
attention matrices):

| | `self_attn.q_proj` of layer 0 | `self_attn.o_proj` of layer 5 |
|---|---|---|
| int4 values equal | 61 % | 71 % |
| scales equal | 0.2 % | 0.5 % |
| mean relative difference of the dequantized weights | 12.7 % | 5.5 % |

Its experts correlate with Google's at only 0.98-0.99. Its dense MLP is unquantized fp16 (the QAT weights), and
ggml's Q4_0 rounding (`d = max / -8`, `q = trunc(x / d + 8.5)`) applied to it reproduces Google's GGUF bit for bit, so
the GGUF is the exact QAT target. Besides, that checkpoint is 17.2 GB, with the dense MLP, the embedding and the vision
tower in fp16, and does not fit.

[`../agx_ai/vllm/repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py) therefore builds the checkpoint from Google's two QAT
repositories: every linear weight of the language model (attention, dense MLP, experts) from the Q4_0 GGUF, and the
norms, routers, embedding and vision tower from the unquantized QAT checkpoint (downloaded with HTTP range requests,
~2.5 GB of 52 GB). The embedding and the lm_head are untied, because vLLM cannot use a quantized embedding as the
lm_head, and both are quantized to int4 with group size 32 (round-to-nearest; the GGUF has them in Q6_K). The vision
tower stays fp16 and is not loaded (`language-model-only`).

| Variant | Size of the language model | Result |
|---|---|---|
| Embedding fp16, lm_head int8 | 15.0 GiB | runs out of memory while loading (15.62 GiB allocated) |
| Embedding and lm_head int4, group size 32 (until 2026-12-10) | 13.7 GiB | 14.04 GiB on the GPU after loading |
| **Embedding FP16 in RAM, lm_head int4 (current)** | 15.7 GiB with the vision tower | 13.35 GiB on the GPU after loading, 13.5 GiB with the drafter |

The extra 0.36 GiB on the GPU are zero points, which the gfx906 W4A16 MoE kernel needs even for symmetric weights.

### Qwen3.8-27B

[`JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB`](https://huggingface.co/JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB):
GPTQ int4 with group size 128 (calibrated on ultrachat), and int4 embedding and lm_head (round-to-nearest), 13.25 GiB on
the GPU without the vision tower. Its model card reports a mean KL divergence of 0.04 against BF16. The usual int4
checkpoints of this model are 19-21 GB, as they keep the embedding and the lm_head (2.4 GiB each) in BF16; none of them
fit. The `mtp-int8` revision has the MTP head in int8 (0.4 GiB instead of 0.8).

## Optimizations from the other configurations (2026-10-14)

The configurations of [`../vllm-rtx3090`](../vllm-rtx3090), [`../vllm-rtx3070`](../vllm-rtx3070) and
[`../vllm`](../vllm) (vLLM 0.31 on NVIDIA) found several improvements since the measurements below. Tested here:

| Change | Result | Used |
|---|---|---|
| `hf-overrides` with `max_position_embeddings` = the context (from Gemma 4 31B on the RTX 3090) | The rotary embedding caches are no longer allocated for 262144 positions: 0.33 GiB more for the KV cache with Gemma (two caches, head sizes 256 and 512), 0.11 GiB with Qwen | yes: Gemma 34816 -> 47104 tokens of context, Qwen 30720 -> 33792, at the same peak VRAM |
| More split-KV segments in decoding (`VLLM_TRITON_ATTN_NUM_PAR_SOFTMAX_SEGMENTS`, default 16) | See below; the image's own comment suggests 64-128 for gfx906 | yes, 128 |
| Split-KV kernel for the verification batches of speculative decoding (the Triton fix of [`../vllm/v0.34.patch`](../vllm/v0.34.patch)) | Already in this image (vLLM 0.30 with the gfx906 fork's changes) for the int8 cache | - |
| Larger query blocks in prefill (the sm_86 tuning of [`../vllm/v0.34.patch`](../vllm/v0.34.patch)), tuned for gfx906 | See below: faster in isolation, but not in the server | no |
| `int4_per_token_head` KV cache (from Gemma 4 31B on the RTX 3090) | Gemma fits 81920 tokens of context, but its kernels are 2-3 times as slow on gfx906 | no |
| Gemma's MTP drafter, Gemma's int8 embedding | Do not fit in 16 GB | no |

**Split-KV segments.** With one sequence, the decode kernel runs one program per KV head and segment: with the
default of 16 segments, 32 programs for Gemma's global layers (2 KV heads) and 64 for Qwen (4 KV heads), on 60 CUs.
More segments fill the GPU at long contexts; the extra buffers are a few MB (+20-40 MiB at the peak). Generation
in t/s:

| Segments | Gemma chat | Gemma 6.4k / 16k / 32k | Qwen chat | Qwen 6.4k / 16k / 28k |
|---|---|---|---|---|
| 16 (before) | 109.6 | 60.7 / 43.1 / 30.9 | 43.5 | 34.6 / 25.6 / 19.4 |
| 64 | 108.3 | 72.8 / 56.6 / 40.8 | 43.3 | 37.3 / 29.5 / 23.9 |
| **128 (current)** | 105.3-105.8 | 68.9-69.3 / 57.4-57.6 / 45.0-45.1 | 43.3 | 37.0 / 30.2 / 24.8 |

128 segments are 4 % slower than 16 in Gemma's short chats and 13-46 % faster from 6.4k tokens of context on.

**Prefill tuning.** A microbenchmark of the Triton attention kernels with the configurations' shapes
([`triton_attention_bench.py`](triton_attention_bench.py): one 512-token chunk at the end of the context, random
caches) found faster launch parameters for gfx906: 32 query rows per block
and a KV tile of 32 (the image uses 16 and 16). In isolation, Gemma's attention took 15 % less time per chunk at 32k
tokens of context (global layers 417 -> 361 ms, sliding-window layers 6.3 -> 4.4 ms), and Qwen's 30-50 % less with
its block size of 1552. In the server, Gemma processed a 32k prompt more slowly (308-312 instead of 342 t/s, every
variant of the two parameters), and one of the three requests of a depth test generated no tokens; Qwen was 7-19 %
faster (213 instead of 179 t/s at 16k), but needed 70 MiB more VRAM at the peak. The change was dropped. A larger
query block does not help on gfx906 as it does on sm_86: without matrix cores, the kernel is limited by its
arithmetic (~1.3 TFLOPS for Gemma's global layers), not by reading the KV cache.

**int4 KV cache** (`int4_per_token_head`, with a Hadamard rotation): ~12 KB per token instead of ~27 KB for Gemma, so
81920 tokens of context fit in about the same memory. But its kernel has no gfx906 tuning: Gemma generated 37 instead
of 106 t/s in chat and 14 instead of 45 t/s at 32k tokens of context, processed prompts at half the speed (176 instead
of 342 t/s at 32k), and a prompt of 80400 tokens did not finish in 15 minutes. Its split-KV kernel also does not
handle the verification batches of speculative decoding.

## llm-compressor in the image (2026-12-10)

The image includes llm-compressor 0.15.0, for the checkpoint scripts of
[`../agx_ai/vllm/quantize`](../agx_ai/vllm/quantize) that use it, e.g. from this directory:

```sh
docker run --rm --device /dev/dri --device /dev/kfd --group-add video -v "$PWD/..":/work:ro -w /work \
    -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/.cache/vllm-models:/models --entrypoint python3 \
    ghcr.io/agenttix/agx-ai/vllm-gfx906:latest -m agx_ai.vllm.quantize.qwen35_dense_w4a16 MODEL /models/OUTPUT
```

- It pins compressed-tensors 0.20.1, while vLLM 0.30 pins 0.17.0, and no release of llm-compressor matches the latter.
  vLLM works with 0.20.1: Gemma 4 26B-A4B generated 175 t/s in chat and 155/145 t/s at 6.4k/16k tokens of context
  (prompts 1431/1325 t/s), and Qwen3.8-27B 42 t/s and 36/30 t/s (prompts 239/179 t/s), as before.
- The Triton kernels of both packages call CUDA's libdevice, which does not compile for AMD GPUs. The
  [`Dockerfile`](Dockerfile) replaces it by Triton's generic one. Tested with a small random checkpoint: 0.6 % of the
  int4 values differ from those of the CPU, by one step, with the same error. A real checkpoint has not been quantized
  with it yet.

## First starts damaged the weights (2026-12-10)

With an empty compile cache, Qwen3.8-27B crashed at its first request (`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`) or
answered only "!!!!". Checksums showed that 75 of its 1497 tensors had changed during the startup: the first 55 MiB of
the embedding and one 2 MiB page of small tensors. Later starts worked. Two bugs of ROCm 7.14 or the amdgpu driver (Linux
7.0) caused it together, both reproduced without vLLM:

1. **Scratch memory leaks.** Whenever a kernel needs more scratch memory than all before it, ROCm allocates a new block.
   `hipMemGetInfo` counts the old one as free, but the driver (`mem_info_vram_used` in sysfs) frees it only when the
   process exits. Triton's autotuner tries hundreds of kernels with up to 3.6 KiB of scratch per thread, which leaked
   ~1 GB. The `HSA_*SCRATCH*` settings did not help.
2. **The driver wipes memory when the VRAM is almost full.** With less than ~18 MiB free, pages mapped with `hipMemMap`
   (PyTorch's `expandable_segments`) are replaced by zeros without an error. Memory of `hipMalloc` is not affected, but
   without `expandable_segments`, Qwen does not fit.

The fixes:

- [`vllm_serve_warm.py`](vllm_serve_warm.py) (`vllm-serve-warm` in the image, used by
  [`docker-compose.yml`](docker-compose.yml)) runs the first start of a configuration twice: a temporary server compiles
  the kernels, and its leaked memory is freed with it. For Qwen, the log says that this server failed: it runs out of
  memory after the kernels have been compiled, which is fine.
- [`vram_guard.c`](vram_guard.c) (preloaded) refuses allocations that would leave less than 48 MiB (`VRAM_GUARD_MIB`) by
  the driver's count, so that a full GPU causes an out-of-memory error instead of wrong answers.
- [`cu_switch.c`](cu_switch.c) (in the image, preloaded only where configured: `CU_SWITCH_SHM`, `CU_SWITCH_BUSY`) sets
  the compute-unit mask of the process's queues at run time by a neighbour's load: the embedding pair of
  [`../vllm-radeon-vii-embedding/docker-compose.ram.yml`](../vllm-radeon-vii-embedding/README.md#weights-in-ram-next-to-mistral-5-nano-2026-12-18)
  uses 40 of the 60 units while Mistral 5 Nano generates, all of them otherwise. Without its variables it does nothing.
- Qwen's embedding is in RAM (`cpu-offload-params`, as for Gemma), as it had only ~65 MiB of headroom: -0.6 GiB of VRAM
  at the same speed. The context could be larger now, which has not been tried.

| | First start | Second start | Chat | Prompt of the full context | Peak VRAM |
|---|---|---|---|---|---|
| Qwen3.8-27B | 523 s | 76 s | 41.7 t/s | 125 t/s (32292 tokens) | 15681 MiB |
| Gemma 4 26B-A4B | 362 s | 86 s | 171 t/s | 677 t/s (129500 tokens) | 15996 MiB |

After the fix, all tensors of Qwen are the same as in the reference. Phai-A1 was not tested with it.

## Fixes in the image

[`vllm-gfx906.patch`](vllm-gfx906.patch), applied by the [`Dockerfile`](Dockerfile):

- **The exllama GEMM wastes up to 2.4 GiB.** `ops.gptq_gemm` allocates a K x N fp16 scratch buffer for dequantizing
  on every call, even when it does not use it (fewer than 50 rows). For the lm_head of a large vocabulary that is
  2.4 GiB (Qwen, 248320 x 5120) or 1.4 GiB (Gemma) of peak memory, which vLLM's profiling then subtracts from the KV
  cache: Qwen failed to start (`OOM ... trying to allocate 2543845376 bytes`). Measured in isolation, the scratch
  buffer is allocated for 1-64 rows alike, while the lm_head takes 0.83 ms for one row, i.e. the kernel does not
  dequantize. The patch splits matrices whose scratch buffer would exceed 512 MiB (the lm_heads) into column chunks.
  Each chunk costs one more kernel launch, ~18 us per forward pass on gfx906 (Qwen's lm_head in 39 chunks of 64 MiB:
  1.56 instead of 0.83 ms), so the chunks are as large as the largest scratch buffer that another layer needs anyway
  (Qwen: 340 MiB for the MLP, i.e. 7 chunks; Gemma: the minimum of 64 MiB, 23 chunks). A first version that chunked
  every matrix above 64 MiB, including Qwen's MLP projections in all 64 layers, cost ~15 ms per token: Qwen generated
  26.1 instead of 43.5 t/s in chat. The image's Triton W4A16 kernel, which has no scratch buffer, is no alternative:
  it is 10 times slower on gfx906 (10.6 vs 0.84 ms for Qwen's lm_head, 0.87 vs 0.07 ms for an MLP projection).
- **Qwen's MTP head with a quantized embedding.** The MTP module did not pass the quantization config to its
  embedding, like the patch of the checkpoint's model card (the main model already had the fix).
- **Triton attention crashed** with `'CommonAttentionMetadata' object has no attribute '_seq_lens_cpu'` (a field that
  this build of vLLM removed). The patch passes `None`, so that the Triton kernels are used instead of the optional
  torch SDPA paths.
- **CPU KV offloading with `expandable_segments`.** vLLM rejects the combination for all KV connectors, because RDMA
  connectors register GPU memory that the VMM allocator could remap. The native CPU offloading only copies with device
  pointers, and the KV cache is allocated once and never freed, so the patch exempts it. The alternative,
  `enable-cumem-allocator`, makes the engine exit without an error message after loading the weights.
- **Videos of checkpoints without a video preprocessor config** (Gemma 4) failed with `unhashable type: 'dict'`: vLLM
  looks up the video processor of the model type in transformers, whose mapping is `{backend: class name}` since
  transformers 5.19. The patch takes the class name.

[`cpu-vision.patch`](cpu-vision.patch) and the modules it imports run the vision towers on the CPU, see
[images and videos](#images-and-videos-2026-10-29).

Settings of the image:

- **`ROCPROFILER_REGISTER_ENABLED=0`: no busy CPU core while idle** (2026-12-20). Every PyTorch process on ROCm 7.14 kept a
  core at 100 % from its first use of the GPU to its end. PyTorch's profiler library (Kineto) registers with ROCm's profiler
  (`rocprofiler-sdk`) at each start, also if nothing is profiled. The profiler then leaves handlers on signals without an
  interrupt in the event loop of the HSA runtime (`Runtime::AsyncEventsLoop`), which polls without a pause as long as there
  is one. Known upstream: [ROCm/rocm-systems#12674](https://github.com/ROCm/rocm-systems/issues/12674); a fix
  ([#15086](https://github.com/ROCm/rocm-systems/pull/15086)) was
  [reverted](https://github.com/ROCm/rocm-systems/pull/16248), as it delayed the handlers. Measurements with the embedding
  pair: [`../vllm-radeon-vii-embedding/changelog.md`](../vllm-radeon-vii-embedding/changelog.md).
  **For the torch profiler, set it to 1** (`DOCKER_ARGS="-e ROCPROFILER_REGISTER_ENABLED=1"` for a test server):
  without it, a profile has no GPU kernels.

## Images and videos (2026-10-29)

Both checkpoints have their vision towers (Gemma 1.1 GiB, Qwen 0.86 GiB in 16 bits), but on the GPU they and their
activations would cost ~1-2 GiB of the 0.9-1.3 GiB of the KV cache, so the configurations were text only
(`language-model-only`). Now the towers run on the CPU, in FP32 with 32 threads, as in
[`../vllm-rtx3090-hyperqwen`](../vllm-rtx3090-hyperqwen/README.md#images-and-videos):

- [`cpu_vision_gemma4.py`](cpu_vision_gemma4.py) builds transformers' Gemma 4 vision model (the same module that
  vLLM uses on the GPU) on the CPU and encodes images and video frames with it; vLLM's embedder projects its output
  on the GPU (1152 values per token).
- [`cpu_vision_qwen.py`](cpu_vision_qwen.py) is the Qwen3-VL tower of HyperQwen's configuration, with the output in
  the model's FP16.
- [`cpu-vision.patch`](cpu-vision.patch) creates them in `gemma4_mm.py` and `qwen3_5.py` (with
  `GEMMA4_VISION_DEVICE=cpu` and `QWEN38_VISION_DEVICE=cpu`, set in [`docker-compose.yml`](docker-compose.yml)), and
  makes vLLM's V1 model runner leave the pixel values of such a model on the CPU.
- [`cpu_onednn.py`](cpu_onednn.py): the PyTorch of the image has no MKL or other BLAS library, so its CPU matrix
  multiplications fall back to a single-threaded loop (~7 GFLOP/s). A Gemma image took 925 s. The module computes the
  linear layers with oneDNN, which the build has (~100 times as fast: 0.035 instead of 3.3 s for a 2520 x 1152 x 4304
  product), and the attention one head at a time with oneDNN instead of SDPA (1.9 times as fast). A Gemma image then
  took 12.5 s, with the same output (largest difference 0.002 of values up to 945).
- The configurations allow up to 64 images per request (as agent sessions collect screenshots) and 1 video, and skip
  vLLM's encoder profiling, which would take minutes on the CPU.

**The Gemma checkpoint lacked the vision tower's linear weights.** The pattern of
[`../agx_ai/vllm/repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py) for the linear weights that come from the GGUF
(`.layers.N.self_attn.q_proj.` etc.) also matched those of the vision tower, which therefore were neither fetched
nor written, and with `language-model-only` no one noticed. vLLM loaded the tower with uninitialized weights: Gemma
answered that it saw no image. The script now matches only the language model, and `--vision-only` adds the 189
missing tensors to an existing checkpoint as `vision.safetensors` (see [setup](#setup)). The other configurations
with these checkpoints are text only.

**Gemma's videos have at most 6 frames.** vLLM processes Gemma 4's images and videos with bidirectional attention,
so each one has to fit in a single prefill chunk (`max-num-batched-tokens`, 512 here; larger chunks need more VRAM),
and a frame takes 78 tokens. The limit is `"num_frames": 6` in `limit-mm-per-prompt` and in `media-io-kwargs` (468
tokens). Images take 280 tokens. Qwen's images and videos are chunked like text: images are scaled down to
1 megapixel (~1000 tokens), videos sampled at 2 frames per second, at most 64 frames and 4.2 megapixels over all
frames (~2000 tokens). With 12.6 megapixels (~4600 tokens, the limit of HyperQwen's configuration), the VRAM peak
rose to 16340 MiB, 55 MiB over that of the longest text prompt; with 4.2 megapixels it is 16295 MiB.

Measured with generated test media (greedy, without thinking; all answers correct unless noted):

| Model | Input | Prompt tokens | Time of the request | VRAM peak |
|---|---|---|---|---|
| Gemma | 1280x960 image with text and three shapes | 297 | 8.0 s (an image again: 0.1 s, from the caches) | 16230 MiB |
| Gemma | 16 1280x960 images, each with its number | 4320 | 106 s | 16230 MiB |
| Gemma | 46k tokens of code and the image | 46286 | 179 s | 16230 MiB |
| Gemma | 20-s 640x360 video (a red square moving to the right, "ALPHA" and then "OMEGA") | 480 | 13 s | 16230 MiB |
| Gemma | the same in 1080p, 30 s | 480 | 11 s | 16230 MiB |
| Qwen | the image | 1001 | 31.8 s | 16258 MiB |
| Qwen | 16 images | 15614 | 447 s | |
| Qwen | the 640x360 video, 4.2 megapixels | 2022 | 24 s | 16295 MiB |
| Qwen | the 1080p video, 4.2 megapixels | 2272 | 28.5 s | 16295 MiB |
| Qwen | 26k tokens of code and the 1080p video, 12.6 megapixels | 31989 | 300 s | 16342 MiB |

Gemma's answers about the videos had the text right, but with 6 frames the square's movement partly wrong. The
peaks of the text-only stress tests are 16280 (Gemma) and 16285 MiB (Qwen), so neither context had to be reduced.
Qwen's tower is ~4 times as slow per image as in HyperQwen's image (7.5 s for the same image), which has MKL;
llama.cpp's encoder on the CPU takes ~14 s for it ([`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii/README.md)).

## Memory (2026-10-09, before the changes of 2026-10-14)

The KV cache gets what remains of the 15.98 GiB that PyTorch sees after the weights, vLLM's runtime and the
activations. Findings, with Qwen unless noted:

| Setting | Effect |
|---|---|
| CUDA graphs: the default 51 batch sizes up to 512 (Qwen3.5-0.8B) / sizes 1-8 / only `FULL_DECODE_ONLY` with size 1-2 | 5.89 / 0.83 / 0.11-0.26 GiB |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 840 MiB less VRAM after startup with the same KV cache (16129 -> 15289 MiB), the fragmentation of PyTorch's allocator |
| `gpu-memory-utilization` (0.97-0.99) with profiling | 0.5-0.6 GiB of KV cache; profiling counts ~1.1 GiB of non-PyTorch memory and 0.6-0.9 GiB of activations |
| `kv-cache-memory-bytes` set explicitly, stress-tested with full-context prompts | 1.30 GiB of KV cache for Qwen, 0.88 GiB for Gemma (which has 0.8 GiB more weights) |
| `max-num-batched-tokens` 512 instead of 2048 | smaller activation peak during prompt processing |
| `max-num-seqs` 1 | one recurrent state (Qwen, 0.32 GiB) and one sliding-window cache (Gemma, ~0.4 GiB) |
| `language-model-only` | no vision tower (Qwen 0.9 GiB, Gemma 1.1 GiB) |
| `cpu-offload-params: [embed_tokens]` | no effect: the UVA offloader only covers the decoder layers |

## KV cache and attention backend (2026-10-09)

Qwen3.8-27B has 16 full-attention layers with a KV cache (4 KV heads of 256) and 48 Gated DeltaNet layers with a
fixed-size recurrent state. An fp16 cache needs 64 KiB per token, int8 or fp8 ~33 KiB, plus 0.32 GiB for the
recurrent state. The custom gfx906 flash attention (`CUSTOM`) only supports an fp16 cache; quantized caches need
`TRITON_ATTN`. Qwen without MTP, each at the largest context that fits, generation in t/s, prompt processing in
parentheses:

| KV cache, backend | Context | Chat | Depth 6.4k | Depth 16k | Depth 28-30k | Prompt of ctx - 1.5k tokens | Peak VRAM |
|---|---|---|---|---|---|---|---|
| fp16, `CUSTOM` | 11264 | 40.1 | 37.4 (261) | - | - | (256) | 16114 MiB |
| **int8 per token and head, `TRITON_ATTN` (current)** | 30720 | 43.5 | 34.6 (238) | 25.6 (178) | 19.4 (135) | (133) | 16286 MiB |
| llama.cpp `UD-IQ4_XS`, q8_0, MTP (for comparison) | 47104 | 29.9 | 28.1 (249) | 27.3 (240) | 24.3 (225) | (211) | 16298 MiB |

The fp16 cache with the custom kernel is 8-10 % faster at 6.4k tokens of context but fits only a third of the
context (it also allocates gather buffers that grow with the context). fp8 (e4m3) was as fast as int8 per token and
head (measured before the chunking fix), and int8 is the format closest to llama.cpp's q8_0, whose quality was within
the noise for this model (see [`../llama-cpp-radeon-vii/README.md`](../llama-cpp-radeon-vii/README.md)); vLLM's int8
cache was not tested for quality. Triton attention loses much more speed with the context length than llama.cpp's
flash attention: from 6.4k to 28k tokens of context, generation drops by 44 % (llama.cpp: 14 % to 30k).

Gemma 4 26B-A4B has 25 sliding-window layers (head size 256, window 1024) and 5 global ones (head size 512). vLLM
forces `TRITON_ATTN` for all layers of a model with mixed head sizes. Patching that out (in a test image), so that the
sliding-window layers use `CUSTOM`, needs an fp16 cache for them: with all layers fp16, 8k tokens of context, chat was
73 t/s instead of 111 and the depth test at 6.4k the same (60 t/s), so the patch was dropped. Mixing an fp16 cache for
the sliding-window layers (`kv-cache-dtype-skip-layers: [sliding_window]`) with int8 for the global ones made vLLM
need 4 times the memory per token. All layers therefore use Triton with the int8 cache, ~20 KiB per token plus ~0.4 GiB
for the sliding windows.

## Context size (2026-10-09, before the changes of 2026-10-14)

Each configuration was started with `kv-cache-memory-bytes` and `max-model-len` set to the largest context that the
KV cache holds, and then stress-tested with the full benchmark below, including a prompt of ctx-size - 1500 tokens;
peak VRAM from `amd-smi`:

| Model | `kv-cache-memory-bytes` | Context | VRAM after startup | Peak VRAM |
|---|---|---|---|---|
| Gemma | 600000000 | 16384 | 15841 MiB | 15923 MiB |
| **Gemma (current)** | 950000000 | 34816 | 16181 MiB | 16263 MiB (16282 MiB in the production container) |
| **Qwen (current)** | 1400000000 | 30720 | 16145 MiB | 16286 MiB |
| Qwen, fp16 cache | 1150000000 | 11264 | 15933 MiB | 16114 MiB |

Both configurations have ~80 MiB of headroom at the peak, like the llama.cpp presets (70 MiB); if vLLM ever runs out
of memory, lower `kv-cache-memory-bytes` and `max-model-len` together (~2.9k tokens per 0.1 GB for Qwen, ~5k for
Gemma). Before the chunking fix, which leaves Qwen's 340 MiB MLP scratch buffer unchunked, Qwen fit 40960 tokens.

## Speed (2026-10-09, before the changes of 2026-10-14)

The current configurations, measured with the full command below (Gemma in the production container, Qwen on a test
server with the same image, configuration and environment), with the llama.cpp presets for comparison (from
[`../llama-cpp-radeon-vii/README.md`](../llama-cpp-radeon-vii/README.md), with MTP). Generation in t/s, prompt
processing in parentheses:

| Test | Gemma (34816) | llama.cpp Gemma (88064) | Qwen (30720) | llama.cpp Qwen (47104) |
|---|---|---|---|---|
| Generation, 256 tokens (repeated text, temperature 0) | 113.0 | 124.2 | 44.3 | 34.7 |
| Prompt of ctx - 1500 tokens | (333) | (761 at 86564) | (133) | (211 at 45604) |
| Chat, 6 requests | 109.0 | 113.7 | 43.5 | 29.9 |
| Code context of 6.4k tokens | 60.5 (802) | 101.1 (1260) | 34.6 (238) | 28.1 (249) |
| Code context of 16k tokens | 42.9 (531) | 90.5 (1180) | 25.6 (178) | 27.3 (240) |
| Code context of 28-36.5k tokens | 30.8 (342) at 32k | 77.9 (1008) at 36.5k | 19.4 (135) at 28k | 24.3 (225) at 30k |

Without speculative decoding, vLLM generates as fast as (Gemma) or faster than (Qwen) llama.cpp with MTP in short
chats. vLLM's dense int4 GEMMs (exllama) are faster than llama.cpp's for Qwen, but its attention slows down much more
with the context length, and its prompt processing is slower.

## MTP for Qwen (2026-10-09)

Speculative decoding with Qwen's own MTP head (`mtp-int8` revision, 0.4 GiB), int8 cache, `TRITON_ATTN`. The MTP
head, its attention layer and the recurrent states of the drafted positions leave much less room for the context:

| Drafted tokens | Context | Generation, 256 tokens (acceptance) | Chat (acceptance) | Depth 6.4k (acceptance) | Peak VRAM |
|---|---|---|---|---|---|
| none (current) | 30720 | 44.3 | 43.5 | 34.6 (238) | 16286 MiB |
| 1 | 9216 | 56.6 (84 %) | 51.2 (72 %) | 39.9 (232) (72 %) | 16273 MiB |
| 2 | 4608 (4704 fit) | 72.1 (80 %) | 55.8 (54 %) | - | 16195 MiB |

MTP is another 15-28 % faster, but 4.6-9k tokens of context are too little for agents. The settings for one drafted
token are at the end of [`config-qwen3.8-27b.yaml`](config-qwen3.8-27b.yaml).

For Gemma, MTP needs Google's separate drafter
([`gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant),
0.8 GB in fp16), which does not fit next to the main model; it was not tried.

## Prefix caching and CPU KV offloading (2026-10-09)

Automatic prefix caching is on: a request that starts with the same tokens as an earlier one reuses its KV cache. With
one sequence and ~31-35k tokens of KV cache, only one or two long conversations fit on the GPU, so
`kv-offloading-size: 8` keeps the blocks evicted from the GPU in 8 GiB of pinned RAM (vLLM's native CPU offloading).
Test: three different 15000-token code contexts, then the same three again (with the GPU cache alone, each evicts the
next):

| Model | First time | Again, GPU cache only | Again, with CPU offloading |
|---|---|---|---|
| Gemma | 27.4 s | 27.4 s | **0.2 s** |
| Qwen (before the chunking fix) | 85 s | (not measured; all misses as with Gemma) | **8.9 s** |

For Qwen, the recurrent states of the Gated DeltaNet layers are only checkpointed at some positions, so part of the
prompt is processed again. Until v0.33.0, the V2 model runner crashed with offloading (`Memory Fault Error ... kernel:
_gather_block_tables_kernel`), so the V1 runner was used (`VLLM_USE_V2_MODEL_RUNNER=0`); it was as fast (Gemma: chat 109.1
vs 111.5 t/s, the depth tests within 1 %). The offloading takes no GPU memory and no CPU time while idle.

## DiffusionGemma (2026-11-20)

[DiffusionGemma 26B-A4B](https://huggingface.co/google/diffusiongemma-26B-A4B-it), Google's block-diffusion variant
of Gemma 4 26B-A4B, does not fit in the 16 GB with vLLM, so there is no configuration for it. The smallest checkpoint,
[cyankiwi's AWQ int4](https://huggingface.co/cyankiwi/diffusiongemma-26B-A4B-it-AWQ-INT4), takes 15.36 GiB on the GPU
without the vision tower (on the RTX 3090, see
[`../vllm-rtx3090`](../vllm-rtx3090/README.md#diffusiongemma)): the dense MLPs, the self-conditioning MLP and the tied
embedding/lm_head (1.4 GiB) are fp16. vLLM's runtime on this GPU takes another 1.0-1.35 GiB (see above). Quantizing
the dense MLPs to int4 would save ~0.8 GiB, not enough for a KV cache. The self-conditioning of the denoising
multiplies the previous step's token probabilities by the embedding matrix, so a quantized embedding like that of the
Gemma 4 checkpoints would need changes to vLLM's model code. Not tried in the image.

DiffusionGemma runs on this GPU with the llama.cpp of a draft pull request, with the experts of 10 layers in RAM, at
17 t/s in chat: see [`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii/README.md#diffusiongemma-2026-11-20).


## Phai-A1-35B-1M (2026-11-22)

[`config-phai-a1-35b-1m-262k.yaml`](config-phai-a1-35b-1m-262k.yaml) runs the W4A16 checkpoint of
[`../vllm-rtx3090`](../vllm-rtx3090/README.md#phai-a1-35b-1m) (int4 experts, int8 dense layers, int4 embedding,
18.1 GiB) with 262144 tokens of context: 7.2 GiB of the routed experts are in pinned RAM, which the GPU reads over
PCIe 3.0 (UVA, `offload-backend: uva`), and the model takes 10.9 GiB of VRAM. Images and videos run with the vision
tower on the CPU: `cpu-vision.patch` now builds it for the MoE model too (`_build_visual` in `qwen3_5.py`, as in
`../vllm/v0.34.patch`). Results (`bench_http.py`, without MTP):

| Test | Result |
|---|---|
| Chat, 6 requests | 36.3 t/s |
| Depth 6.4k / 16k / 36.5k | 34.5 / 32.2 / 28.0 t/s; prompt 298 / 265 / 212 t/s |
| Edit after 2.3k tokens | 35.4 t/s, prompt 310 t/s |
| Full-context prompt (260644 tokens) | did not finish: no progress after the first ~13k tokens in an hour (GPU at 100 %) |
| Image 1280x960 (991 tokens) | 29 s (the 640x360 test image: 3.1 s, correct) |
| Video, 20 s 640x360 (2028 tokens) | 24 s, correct |
| Peak VRAM | 15281 MiB |

- **MTP crashed the GPU with prefix caching**: with 2 drafts, the first request ended in a hardware exception in an
  `index_put` kernel after the Mamba state copy of prefix caching (`precopy_mamba_align_fused_kernel`). Without
  prefix caching, MTP 2 ran, but chats were slower (27.9 vs 36.3 t/s: each verification step reads more experts
  over PCIe), only code edits faster (41.9 vs 35.4 t/s).
- Prompt processing is slow, as the MoE kernels read the experts in RAM over PCIe 3.0 for every tile.

**llama.cpp is clearly better** for this model on this GPU
([`../llama-cpp-radeon-vii`](../llama-cpp-radeon-vii/README.md#262144-tokens-of-context-2026-11-22), the same context
with the experts of 22 layers computed by the CPU): chat 50 vs 36 t/s, 51 vs 28 t/s at 36.5k tokens, prompts 2.8-3.6
times as fast, and the full 260k-token prompt in 14.5 min.

## Other findings

- `bench_http.py` and `quality_http.py` now support vLLM, and `vllm/test_server.py` starts test
  servers (see [`../agx_ai/benchmark/README.md`](../agx_ai/benchmark/README.md)). vLLM's speeds are timed on the client from
  streamed responses.
- The first start takes ~6 min, mostly compiling Triton kernels (210 s of "profiling/warmup") and `torch.compile`
  (90-110 s). With the caches in the `vllm-cache` volume, later starts take 1.5-3 min.
- The weights load in 13-15 s from the page cache.

## Commands

```sh
cd ../benchmark
# Serving speed: generation, a prompt of ctx-size - 1500 tokens, chat, depth
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9932 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth --prompt-tokens 129500 --depth 6400 16000 36500 100000 --repeat 1 --chat-n-predict 256 \
    --server-config ../vllm-radeon-vii/config-gemma-4-26b-a4b-qat.yaml --label "..."
# The same for Qwen (config-qwen3.8-27b.yaml)
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9932 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth --prompt-tokens 32300 --depth 6400 16000 28000 --repeat 1 --chat-n-predict 256 \
    --server-config ../vllm-radeon-vii/config-qwen3.8-27b.yaml --label "..."
# A configuration variant on a test server (stop the production container first)
docker compose -f ../vllm-radeon-vii/docker-compose.yml stop
GPUS=amd DOCKER_ARGS="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_GDN_PREFILL_CHECKPOINTS=0 \
    -e VLLM_TRITON_ATTN_NUM_PAR_SOFTMAX_SEGMENTS=128" \
    uv run -m agx_ai.benchmark.vllm.test_server ghcr.io/agenttix/agx-ai/vllm-gfx906:latest /tmp/config-variant.yaml \
    ../llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9935 --env-file ../llama-cpp/llama-cpp.env --no-embedding \
    --tests chat depth --repeat 1 --depth 6400 16000 --server-config /tmp/config-variant.yaml --label "..."
docker rm -f vllm-test && docker compose -f ../vllm-radeon-vii/docker-compose.yml start
```
