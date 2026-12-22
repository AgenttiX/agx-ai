# Changelog: vLLM on the ThinkPad T480

Major changes and their results. The earlier history (since 2026-11-30) is in the [README](README.md), section by
section with dates.

## 2026-12-22

- Full benchmark with all changes of the day: chat 15.5 t/s, 14.7 / 14.5 / 14.1 / 13.3 t/s at 6.4k / 32k / 100k / 255k
  tokens, prompts 129-141 t/s up to 32k, 131.5 t/s at 100k and 113.8 t/s at 255k, edits 14.5 t/s, peak VRAM 1941 MiB
  ([README](README.md#the-full-benchmark-of-2026-12-22)). The changes of the day need a new image.
- The container is limited to 26 GiB of RAM ([README](README.md#the-ram-limit-2026-12-22)).
- **The routing of a decode token in one kernel** (the router's GEMV, the top-k and the hand-off to the CPU's experts;
  `VLLM_DP4A_CPU_MOE_ROUTE`, default 1): with the chunks below, edits and generation at 32k tokens +2-3 %, chat unchanged
  ([README](README.md#the-decode-routing-in-one-kernel-2026-12-22)). Not adopted: routers in int8 (another set of experts
  in 8 % of the cases), a row-blocked CPU attention and another top-k and top-p kernel (no gain)
  ([README](README.md#decode-candidates-not-adopted-2026-12-22)).
- **Prefill chunks of 4352 instead of 3264 tokens** (`max-num-batched-tokens` of
  [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml)): 32k-token prompts 130-131 instead of 126.5-127
  t/s in an alternating comparison. The VRAM for them comes from tensors that a chunk kept without needing them, the QSA
  selection and two projections in slices (`VLLM_QWEN4_SLICE_ROWS=1088`), the RoPE table in RAM
  (`VLLM_ROPE_CACHE_IN_RAM=1`, now without its cost in decode) and the MoE's workspace shared by the layers' other parts:
  the same results, and ~34 instead of 15-17 MiB left ([README](README.md#vram-for-4352-token-prefill-chunks-2026-12-22)).
- The streamed vision tower on kernels of its own (`cc_gemm_bf16w` and `cc_attn_fp32` in
  [`cc_gemm.cu`](../vllm/patches/cc_gemm.cu), FP32 as before) and with its weights in BF16 in RAM: a 1-megapixel image in
  8.2 instead of 13.2 s, at most 118 instead of 148 MiB of VRAM, 0.85 instead of 1.7 GB of RAM, the same error against
  the CPU tower (1.6e-5); in the server an image 18.0 s (22.5) and a 20-s video 69.9 s (81.1) to the first token
  ([README](README.md#the-streamed-towers-kernels-2026-12-22)).
- The image of `6adeecd` (the streamed vision tower, the CPU attention's row scales): an image 22.5 s and a 20-s video
  81.1 s to the first token, peak VRAM 1981 MiB, as with the mounted files
  ([README](README.md#the-image-of-the-evening-of-2026-12-21)).

## 2026-12-21 (evening): the image, the streamed vision tower, the CPU attention's row scales

- The image of `ee9d418` (the NVFP4 default): `agx-ai start`, 255k-token depth test 115.2 / 13.0 t/s, peak VRAM 1979
  MiB, as with the mounted files ([README](README.md#the-image-of-2026-12-21)).
- The vision tower on the GPU with its FP32 weights streamed from pinned RAM (`QWEN38_VISION_DEVICE=stream`, new in
  `cpu_vision.py`, the CPU tower as its fallback): a 1-megapixel image in 13.2 s instead of 23 s, at most 148 MiB of
  VRAM, outputs within 2e-5 of the CPU's; in the server, an image 22.9-24.1 s to the first token (was 33-35 s), a
  20-s video 82-91 s (was 164 s), all answers right. The tower allocates from a memory pool of its own: in PyTorch's
  main pool, its freed tensors left a video's next prefill chunk out of memory, which stopped the engine
  ([README](README.md#the-streamed-vision-tower-2026-12-21)).
- The CPU attention over NVFP4 rows decodes each row's scales once: bit-identical, 0.278 -> 0.255 ms in a harness,
  0.42-0.445 -> 0.39-0.42 ms per layer in the server ([README](README.md#the-cpu-attentions-nvfp4-rows-2026-12-21)).
- Not adopted: 8 x 4 dense GEMM tiles (register-bound: one block per SM, 25-30 % slower; at 128 registers as fast as
  4 x 4), double-buffered GEMM loads (no gain), the CUDA-core attention in the streamed tower (6 % faster, 80 times
  the error) ([README](README.md#the-prefill-gemms-2026-12-21-not-adopted)).
- Full benchmark of the evening: chat 15.0 t/s, 13.8 / 13.7 / 13.8 t/s at 6.4k / 32k / 100k tokens, prompts 129-136
  t/s, edits 14.2 t/s, peak VRAM 1985 MiB: 1-6 % below the morning's, but an A/B (A B B A) of the same evening found
  the image and the new files equal within the spread (generation 16.2-16.3, chat 15.0-15.2, edits 13.9-14.1 t/s, one
  slower run of the new files) ([README](README.md#the-full-benchmark-of-the-evening-of-2026-12-21)).
- Measured with the changed files mounted into the image of `ee9d418`; the image needs a rebuild (until then, the
  image's `cpu_vision.py` does not know `QWEN38_VISION_DEVICE=stream`).

## 2026-12-21: the NVFP4 configuration as the default, with images and video and FP8 indexer keys

- [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml) is the default of
  [docker-compose.yml](docker-compose.yml) (`agx-ai start`), with images (up to 2 per request, 1 megapixel each) and
  video (1 per request): the vision tower on the CPU in FP32, its attention on the GPU
  (`QWEN38_VISION_GPU_ATTENTION=1`, new in `cpu_vision.py`): a 1-megapixel image 33-35 s to the first token (tower on
  the CPU alone: 38.5 s), a 20-s video ~2.5 min ([README](README.md#the-default-with-images-and-video-2026-12-21)).
  `../litellm/config.yaml` lists the model with image and video input.
- The indexer's keys in FP8 (`indexer_kv_dtype: fp8`, written from PyTorch below sm_89 and read by the CUDA-core
  prefill scores and the CPU decode): 278091 instead of 267185 KV tokens; retrieval 41/44 and 37/44, mean KLD 0.032
  against FP8 ([README](README.md#fp8-indexer-keys-and-the-cpus-indexer-scores-2026-12-21)).
- The CPU decode's indexer scores were bound by the core, not by the RAM: two keys per pass, 0.43 -> 0.26 ms per layer
  at 100k tokens in a harness.
- Full benchmark: chat 15.5 t/s, 14.4 / 14.6 / 13.7 t/s at 6.4k / 32k / 100k tokens (+1.5-5 % at 32k-100k), 13.0 t/s at
  255k (12.3); prompts 135 t/s (6.4k-32k), 130.8 t/s at 100k (+4-6 %, partly the newer image); edits 14.4 t/s; peak VRAM 1981
  MiB ([README](README.md#the-full-benchmark-of-2026-12-21)).
- Not adopted: two bit-identical changes to the prefill's dp4a GEMMs, which are bound by instruction issue (2-10 %
  slower; [README](README.md#the-prefill-gemms-2026-12-21-not-adopted)).
- Measured with the changed files mounted into the image of 2026-12-20; the image needs a rebuild.

## 2026-12-20: an NVFP4 KV cache for Qwen4-35B-A3B, 262144 tokens

- [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml): the QSA layers' K/V in Qwen4's QAT NVFP4
  format, with new CUDA-core (prefill attention, store) and AVX2 (CPU decode attention) kernels in
  [`../vllm/v0.35-offload.patch`](../vllm/v0.35-offload.patch), [`../vllm/patches/qsa_cc.cu`](../vllm/patches/qsa_cc.cu)
  and [`../vllm/patches/dp4a_w4a8_cpu.cpp`](../vllm/patches/dp4a_w4a8_cpu.cpp)
  ([README](README.md#nvfp4-kv-cache-2026-12-20)).
- 267185 KV tokens in 1.85 GB of pinned RAM (FP8: 144179 in 1.7 GB): 262144 tokens of context instead of 131072.
- Chat 15.4 t/s (FP8 15.3), 14.4 / 13.9 / 13.5 / 12.3 t/s after 6.4k / 32k / 100k / 255k tokens; prompts 128-129
  t/s up to 32k, 126.0 t/s at 100k (FP8 118.2), 109.9 t/s at 255k. Peak VRAM 1979 MiB as with FP8.
- Retrieval 39/44 at 9.4k tokens (as FP8), 38/44 at 61k; mean KLD 0.039 against FP8 (noise floor 0.013-0.019).
- Tested with the patched files mounted into the image of 2026-12-14; the image needs a rebuild.
