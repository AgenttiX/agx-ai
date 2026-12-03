# vLLM on the ThinkPad T480 (GeForce MX150, Pascal)

vLLM v0.34.0 built for the NVIDIA GeForce MX150 (2 GB, Pascal GP108, sm_61) of the ThinkPad T480, with the patches
of the generic image ([`../vllm`](../vllm/README.md)), for Qwen3.6-35B-A3B
([`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml), the default), Gemma 4 26B-A4B QAT
([`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml)) and E2B QAT
([`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml)).

| Model | Context | VRAM | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| `google/gemma-4-26b-a4b-qat`: Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head, experts in RAM, no MTP | 16384 | 1941 MiB peak (whole GPU) | 16.1 GiB (12.4 GiB of it the pinned experts and embedding) + 4 GiB of CPU KV cache | **11.1 t/s** (generation test), chat **10.1 t/s**, 8.6-8.8 t/s at 6.4k tokens | 78.3 t/s (4k-token prompt), 72.2 t/s (6.4k), 64.8 t/s (14.8k) | Decode: the experts on the CPU (4 threads); prefill: the experts copied to the GPU over PCIe. A conversation evicted from the GPU comes back from RAM in 2.4 s instead of 84 s (6k tokens). **Generates 1.5-1.9 times as fast as llama.cpp** ([`../llama-cpp-t480`](../llama-cpp-t480/README.md): 7.4 t/s, chat 5.4 t/s), which processes 4k-token prompts ~6 % faster (83 t/s) and holds 26624 tokens |
| `google/gemma-4-e2b-qat`: Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP 2, fast prefill of the KV-shared layers | 65536 | 1923 MiB peak | 9.4 GiB (2.7 GiB of it the pinned embeddings, 3.5 GiB the vision and audio towers on the CPU) + 2 GiB of CPU KV cache | chat **34.0 t/s**, **27.3 / 21.4 / 16.6 t/s** at 6.4k / 16k / 32k tokens | **658-691 t/s (4k), 578-580 t/s (6.4k), 399-401 t/s (16k); before the drafter change of 2026-12-03: 241 t/s (32k), 142-144 t/s (64k)** | The KV-shared layers skip the prompt tokens ([below](#fast-prefill-of-the-kv-shared-layers-2026-12-02)). Images (10.6 s for 1280x960), audio and video with the vision and audio towers on the CPU ([below](#images-audio-and-video-2026-12-02)). A conversation evicted from the GPU comes back from RAM in 0.7 s instead of 62 s (12k tokens). Prompt processing as fast as llama.cpp (658 t/s at 4k, 344 at 16k), which holds 32768 tokens; vLLM generates 15-30 % faster (llama.cpp with MTP: chat 26.6 t/s, 22.7 / 19.0 t/s at 6.4k / 16k), [below](#vllm-or-llamacpp) |
| `qwen/qwen3.6-35b-a3b`: Qwen3.6-35B-A3B, int4 (group 32) from BF16 for the dp4a kernels, experts in RAM, no MTP | 24576 | 1943 MiB peak | 21.3 GB (17.4 GiB of it the pinned experts and embedding) + 2 GiB of CPU KV cache | chat **13.0-13.1 t/s**, 11.0 / 9.9 t/s at 6.4k / 14k tokens | 117 t/s (2.3k), 100-103 t/s (6.4k), 92-98 t/s (14k), 82 t/s (23k) | Decode: the experts on the CPU; prefill: the experts copied over PCIe, the Gated DeltaNet layers with the recurrent kernel of `vllm.patch`. A conversation evicted from the GPU comes back from RAM in 8.7 s instead of 68 s (8k tokens). **Generates 1.8 times as fast as llama.cpp** ([`../llama-cpp-t480`](../llama-cpp-t480/README.md#qwen36-35b-a3b-2026-12-01): chat 7.2 t/s), processes prompts 1.0-1.25 times as fast, and holds as many tokens (24576; 16384 with faster prompts, [below](#context-2026-12-03)) |

This is the production configuration of this laptop since 2026-12-01 (Qwen3.6-35B-A3B by default, Gemma 4 26B-A4B
as the alternative), as it generates both 1.5-1.9 times as fast as [`../llama-cpp-t480`](../llama-cpp-t480/README.md),
which holds more context for 26B-A4B (26624 instead of 16384 tokens) and takes images with these two models. vLLM's Gemma 4 E2B
configuration takes images, audio and video. vLLM and llama.cpp use the same port (9931), so
only one of them runs at a time.

- [Dockerfile](Dockerfile): vLLM built from source for Pascal, with [pascal.patch](pascal.patch),
  [triton-pascal.patch](triton-pascal.patch) and the patches of the generic image. Published as
  `ghcr.io/agenttix/agx-ai/vllm-pascal` by [`../.github/workflows/deploy-docker-vllm-pascal.yml`](../.github/workflows/deploy-docker-vllm-pascal.yml).
- [docker-compose.yml](docker-compose.yml): the container, and the selection of the configuration
- [config-gemma-4-26b-a4b-qat.yaml](config-gemma-4-26b-a4b-qat.yaml), [config-gemma-4-e2b-qat.yaml](config-gemma-4-e2b-qat.yaml),
  [config-qwen3.6-35b-a3b.yaml](config-qwen3.6-35b-a3b.yaml): the models and their settings

## Hardware

- ThinkPad T480, Kubuntu 26.04.1 LTS
- CPU: Intel Core i7-8550U (4 cores, 8 threads, Kaby Lake R; AVX2 and F16C, no AVX-512 or AVX-VNNI), no NPU
- RAM: 32 GB DDR4-2400, dual channel
- iGPU: Intel UHD Graphics 620 (Gen 9.5), which drives the display
- dGPU: NVIDIA GeForce MX150, Pascal GP108 (compute capability 6.1), 384 CUDA cores at up to 1911 MHz, 2 GB GDDR5
  (64-bit, 48 GB/s), PCIe 3.0 x4, driver 580.196.11 (CUDA 13.0, the last driver branch with Pascal support). The
  driver reports no power limit. No display is connected to it, so all of its memory is available: CUDA reports
  1.95 GiB in total and 1.88 GiB free at startup.

## Setup

```sh
docker compose -f ../llama-cpp-t480/docker-compose.yml stop
docker compose up -d
```

The first start compiles the CUDA-core kernels of `vllm.patch` for sm_61 (~3 min) and keeps them in the `vllm-cache`
volume; later starts take ~1.5 min (E2B) or ~3.5 min (26B-A4B, which reads 14.7 GiB). The checkpoints must be built
first ([E2B](#checkpoint), [26B-A4B](#checkpoint-1)). For E2B, the MTP drafter
`google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant` is loaded from the Hugging Face cache (`HF_HUB_OFFLINE=1`), so
download it once with `hf download google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant`.

### Checkpoint

Google's int4 QAT checkpoint in compressed-tensors format with the BF16 embedding and per-layer embedding (PLE)
quantized to int8 and the lm_head to int4 by
[`../agx_ai/vllm/quantize_gemma4_ct_embedding.py`](../agx_ai/vllm/quantize_gemma4_ct_embedding.py) (4.68 GiB, ~1.5 min):

```sh
hf download google/gemma-4-E2B-it-qat-w4a16-ct
docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/models \
    -e HF_HUB_OFFLINE=1 --entrypoint quantize_gemma4_ct_embedding.py ghcr.io/agenttix/agx-ai/vllm-pascal:latest \
    --repo google/gemma-4-E2B-it-qat-w4a16-ct --embed-bits 8 --lm-head-bits 4 --ple-bits 8 \
    --out /models/gemma-4-E2B-it-qat-w4a16-ct-embed8-head4-ple8
```

On the GPU (1.19 GiB): the linear layers (0.96 GiB) and the lm_head (0.21 GiB). In pinned RAM (UVA): the embedding
(0.38 GiB), the PLE (2.22 GiB) and the lm_head of the MTP drafter (0.13 GiB). The vision and audio encoders run on
the CPU ([below](#images-audio-and-video-2026-12-02)).

## vLLM on Pascal (2026-11-30)

The latest official release (v0.34.0) cannot run on Pascal: its wheels and images are built with CUDA 13
(`libcudart.so.13`), which can no longer compile for Pascal, and its PyTorch (2.14.0+cu130) has kernels only for
sm_75 and newer (`no kernel image is available for execution on the device` on the MX150). The
[installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) offers no CUDA 12 wheels for
v0.34.0 either. So the [Dockerfile](Dockerfile) builds it:

- **PyTorch 2.14.0 (the version that vLLM v0.34.0 requires) from the CUDA 12.6 index**, whose kernels include sm_60
  (which runs on sm_61). cuBLAS FP16 GEMMs compute in FP32 on Pascal (1.06 TFLOPS for 2048 x 2048 x 2048, FP32
  0.95), so PyTorch's own FP16 operations are not slowed down by Pascal's FP16 rate.
- **vLLM v0.34.0 from its release source with CUDA 12.6 for sm_61**: its CMakeLists.txt accepts only 7.0 and newer
  with CUDA < 12.8, so 6.0 and 6.1 are added; the kernels for newer GPUs (Marlin, CUTLASS, FlashAttention, FP8, ...)
  are left out by vLLM's own per-kernel checks. Two kernel files use sm_70+ instructions unconditionally
  ([pascal.patch](pascal.patch)): the acquire/release accesses of decode context parallelism (multi-GPU, never used
  here) and the 16-bit `atomicAdd` of the `moe_wna16` GEMM. The CUDA 12 variants of `nvidia-cutlass-dsl` and
  `humming-kernels` replace the CUDA 13 ones. The build took ~1.8 h on this laptop (4 jobs) and 85 min on GitHub's
  runner, 64 min of it for the FlashAttention 3 kernels that only Hopper GPUs use (for sm_61 they have no GPU code at
  all), so `_vllm_fa3_C` is left out of the build since 2026-12-03 (vLLM imports it in a `try` block).
- **Triton 3.8 works on sm_61, but its atomics did not compile**: Triton puts a memory-order qualifier (`acq_rel` by
  default) on every atomic, which PTX supports only from sm_70 on (`Feature '.acq_rel' requires .target sm_70 or
  higher`), so any vLLM Triton kernel with atomics failed (e.g. the penalties of the sampler).
  [triton-pascal.patch](triton-pascal.patch) rewrites them in the PTX for sm_6x: plain atomics (and volatile loads and
  stores) with `membar` fences before (release) and after (acquire) them. Checked with `atomic_add`, `or`, `max`,
  `cas` and `xchg`.
- **No `torch.compile`**: PyTorch's compiler (Inductor) does not support GPUs older than sm_70. The configuration
  uses `"mode": 0` (no compilation) with CUDA graphs for the decode steps (`FULL_DECODE_ONLY`).
- **vLLM refused the compressed-tensors checkpoints** (minimum capability 7.0, and 7.5 for the W4A16 scheme, which
  only Marlin needs). `vllm.patch` lowers both to 6.0, as the kernel is chosen by vLLM's kernel selection, which
  checks each kernel's own minimum (dp4a sm_61, exllama sm_60, Marlin sm_75).

The smoke test with Qwen3-0.6B in FP16 (no patches needed): 28.0 t/s generation (the memory bandwidth for its 1.2 GB
of weights), prompt processing 486 t/s.

### The kernels of the generic image on Pascal

The CUDA-core kernels of `vllm.patch` (written for the T550, Turing without tensor cores) compile for the detected GPU
and use `dp4a`, which Pascal (sm_61) has. Two changes for Pascal, both in
[`../vllm/patches/attn_i8.cu`](../vllm/patches/attn_i8.cu) and inactive on newer GPUs:

- **P V in FP32 instead of half2**: the GeForce Pascal GPUs run FP16 arithmetic at 1/64 of the FP32 rate. The
  prefill attention of a head-size-512 layer (512 queries over 2048 keys, 8 query heads per KV head): 54.7 instead of
  435.8 ms; head size 256 with a 512-token window: 6.2 instead of 66.3 ms.
- **Tiles of 16 keys for head size 512** when the GPU has less shared memory per block than the 55.75 KiB of the
  32-key tiles (Pascal: 48 KiB): 37.4 KiB.

Both were checked against an FP32 reference (relative error 0.7-0.8 %, from the int8 Q, as before). The dp4a GEMM
only stores half2 and computes in FP32, so it needed no change.

### Memory: what had to move off the GPU

E2B's weights are 1.19 GiB on the GPU, but loading needed more than the 1.88 GiB free at first:

1. **The PLE was created on the GPU** (2.2 GiB in int8) and only then offloaded. `vllm.patch` now creates the
   embeddings that `cpu-offload-params` lists directly in pinned host memory when the UVA backend is used
   (`creates_on_host` of the offloader), so they never touch the GPU.
2. **The int8 lm_head (exllama)** needs 2-3 times its 384 MiB on the GPU while its weights are repacked and split
   into column chunks, and its kernel computes in FP16. The int4 lm_head runs on the dp4a kernel instead and takes
   half the memory ([below](#lm_head)).
3. **The RoPE tables** had one row per position for all 131072 positions of Gemma 4 (140 MiB), and the MTP drafter
   computed its own in FP32 (256 MiB at once), which ran out of memory; `hf-overrides` does not reach the drafter.
   `vllm.patch` now caps the tables of the plain RoPE types (and Gemma 4's proportional one) at `max-model-len`.
4. **The drafter's lm_head** (262144 x 256, 128 MiB) is in pinned RAM (`lm_head` in `cpu-offload-params`, which only
   the drafter passes to the offloader): it uses only the rows of the 32 selected token clusters (~4096 rows) per
   draft step, so this cost ~3 % of the generation speed (chat 33.9 vs. 35.1 t/s, 26.4 vs. 27.4 t/s at 6.4k tokens,
   within the noise) for 140 MiB less peak memory, ~35k tokens of context.

### lm_head

Retrieval at 4k and 12k tokens (`quality_http --tests retrieval --depth 4000 12000`, no MTP), the int4 lm_head against
the int8 one (the reference, which ran with the MLPs in pinned RAM to load at all):

| lm_head | Retrieval | Mean KLD | 99 % KLD | Changed top tokens |
|---|---|---|---|---|
| int8 (reference) | 78/88 | - | - | - |
| int4 | 79/88 | 0.00015 | 0.0027 | 1 of 599 |
| int4, prefill chunks of 512 instead of 1024 (noise floor) | 79/88 | 0.0 | 0.0 | 0 |

The noise floor is exactly zero (the prefill chunk size does not change the numerics here), so the int4 lm_head is a
measurable but very small change; the retrieval answers differ in 1 of 88.

### Settings

Measured with `bench_http` (single requests, chat = 6 requests of up to 512 tokens):

| Variant | Chat | Gen. 6.4k | Prompt processing | Peak VRAM | Context |
|---|---|---|---|---|---|
| No MTP, prefill chunks of 1024, 150 MB of KV | 25.6 t/s | 22.0 t/s | 232 t/s (8k), 111 t/s (30k) | 1859 MiB (1699 with the RoPE cap) | 32768 |
| MTP 2 (drafter on the GPU) | 35.1 t/s | 27.4 t/s | 106 t/s (30k) | 1937 MiB | 32768 |
| MTP 2, drafter lm_head in RAM | 33.9 t/s | 26.4 t/s | 106 t/s (30k) | 1797 MiB | 32768 |
| ... prefill chunks of 512 | 33.8 t/s | - | 104 t/s (30k) | 1737 MiB | 32768 (40.5k tokens in 150 MB) |
| ... prefill chunks of 2048 | - | - | - | - | did not fit in 150 MB of KV |
| **... 300 MB of KV (final)** | **33.8 t/s** | **26.3 t/s** | 217 t/s (6.4k), 60 t/s (64k) | 1917 MiB | **65536** (88k tokens in 300 MB) |

- **MTP 2** pays off on Pascal too: +32 % chat, +20 % at 6.4k tokens (acceptance ~47 %).
- **Prefill chunks of 512 tokens**: as fast as 1024, 60 MiB less peak memory, and the sliding-window layers reserve
  less KV cache.
- **Context**: the final configuration peaks at 1917 MiB with a 64000-token prompt, 80 MiB below the 1997 MiB of the
  GPU, which drives no display. The RoPE tables grow with `max-model-len` too (~1.6 MiB per 1k tokens).
- **CUDA graphs** for 1-3 tokens (one token plus up to two drafts).

### Where the prefill time goes

The torch profiler over a 6080-token prompt (12 chunks of 512 tokens, 24.8 s of GPU time):

| Kernel | Time | Share |
|---|---|---|
| dp4a GEMM (linear layers) | 11.5 s | 46 % |
| CUDA-core attention, head size 512 (7 full-attention layers, 16-key tiles) | 7.95 s | 32 % |
| CUDA-core attention, head size 256 (sliding window) | 2.26 s | 9 % |
| Quantization of the activations to int8 | 0.75 s | 3 % |
| Embedding and PLE lookups in pinned RAM (dequantizing gather) | 0.72 s | 3 % |
| Everything else (norms, activations, RoPE, sampling) | ~1.6 s | 7 % |

The dp4a GEMM reaches 1.7-2.2 TOPS for E2B's shapes with 512 rows, of the ~5.4 TOPS of `dp4a` on the MX150 (384
cores at the 1.67-1.80 GHz it runs at under load); the head-size-512 attention ~0.3 TFLOPS. llama.cpp's kernels do
better on this GPU ([below](#vllm-or-llamacpp)). Replacing the GEMM's int-to-float conversion (a quarter-rate
instruction on Pascal) by an exact integer add and float subtraction made it ~4 % slower, so it is not the
bottleneck. The attention became 1.3 times as fast since ([below](#prefill-kernels-2026-12-01)).

## vLLM or llama.cpp?

Gemma 4 E2B QAT on the same GPU with llama.cpp b12843 (`server-cuda-b12843`, Unsloth's UD-Q4_K_XL, the per-layer
embedding on the CPU, all other weights on the GPU, flash attention, ubatch 512, 32768 tokens of context):

| | vLLM (this configuration) | llama.cpp, MTP 2 | llama.cpp, no MTP |
|---|---|---|---|
| Chat | **34.0 t/s** | 26.8 t/s | 22.1 t/s |
| Generation at 6.4k / 16k tokens of context | **27.3 / 21.4 t/s** | 22.7 / 19.0 t/s | 19.4 / 17.2 t/s |
| Edit (copying a file with a change) | **44.7 t/s** | 33.3 t/s | 20.4 t/s |
| Prompt processing at 4k / 6.4k / 16k / 30-32k tokens | **658-691 / 578-580 / 399-401** / 241 t/s | 658 / 511 / 344 / 230 t/s | 659 / 517 / 344 / 237 t/s |
| Peak VRAM / context | 1923 MiB / **65536** | 1691 MiB / 32768 | 1595 MiB / 32768 |
| Images, audio, video | all three, towers on the CPU (a 1280x960 image 10.6 s, [below](#images-audio-and-video-2026-12-02)) | images, encoder on the CPU (not measured) | |

vLLM generates 15-30 % faster (its MTP drafter and CUDA graphs) and holds twice the context; both process prompts
about as fast since vLLM's fast prefill of the KV-shared layers (2026-12-02,
[below](#fast-prefill-of-the-kv-shared-layers-2026-12-02)). Until then, llama.cpp processed them 2.1-2.3 times as
fast (vLLM: 287 / 231 / 164 / ~115 t/s), mostly because it skipped the KV-shared layers for the prompt tokens, not
because of its kernels. Conversations that come back after other long prompts are fast with vLLM's CPU KV cache
([below](#cpu-kv-cache-offloading-2026-11-30)).

Qwen3.6-35B-A3B with llama.cpp b12843 on the same laptop ([`../llama-cpp-t480`](../llama-cpp-t480/README.md#qwen36-35b-a3b-2026-12-01):
bartowski's IQ4_XS, FFNs, embedding and output matrices in RAM, ubatch 2048, 24576 tokens of context):

| | vLLM (this configuration) | llama.cpp |
|---|---|---|
| Chat | **13.0-13.1 t/s** ([below](#decode-speed-cpu-kv-cache-huge-pages-and-threads-2026-12-02)) | 7.2 t/s |
| Generation at 6.4k / 14k tokens of context | **11.0 / 9.9 t/s** | 6.8 / 6.6 t/s |
| Edit (copying a file with a change) | **11.9 t/s** | 6.9 t/s |
| Prompt processing at 2.3k / 6.4k / 14k tokens | **117 / 100-103 / 92-98 t/s** | 94 / 98 / 87 t/s |
| Retrieval at 13k tokens | 39/44 | 41/44 |
| Peak VRAM / context | 1943 MiB / 24576 | 1864 MiB / 24576 |

Both run the experts on the CPU for decode and copy them over PCIe for prefill; vLLM's decode is faster with its CPU
kernels and CUDA graphs, and its prefill with chunks of 3264 tokens and its CUDA-core kernels. With Unsloth's
UD-Q4_K_XL (Q8_0 attention), llama.cpp reached only chat 6.5 t/s and 51-54 t/s for prompts.

## Gemma 4 26B-A4B QAT

The configuration of the T550 ([`../vllm-t550`](../vllm-t550/README.md#gemma-4-26b-a4b-qat-2026-11-28)) on 2 GB:
the experts (11.2 GiB) and the embedding in pinned RAM; decode computes the 8 selected experts of each layer on the
CPU straight from RAM (`VLLM_DP4A_CPU_MOE=1`, AVX2), prefill copies the experts of each layer to the GPU over PCIe
3.0 x4 for the dp4a MoE GEMM.

### Checkpoint

Built by [`../agx_ai/vllm/repack_gemma4_qat.py`](../agx_ai/vllm/repack_gemma4_qat.py) (14.69 GiB, ~23 min with the
download of Google's 14.4 GB GGUF, which can be deleted afterwards): all linear weights bit-exact from Google's QAT
Q4_0 GGUF, the embedding and the lm_head in int4:

```sh
docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint repack_gemma4_qat.py ghcr.io/agenttix/agx-ai/vllm-pascal:latest \
    --embed-bits 4 --lm-head-bits 4 --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-embed4-head4
```

On the GPU: attention (0.58 GiB), the dense MLP and the routers (0.29 GiB) and the lm_head (0.39 GiB), 1.3 GiB in
total. The int4 lm_head (262144 x 2816) did not fit on the GPU twice while it was repacked into the dp4a layout, so
`vllm.patch` repacks matrices larger than 64 MiB in host memory after freeing their GPU copy.

### Settings (2026-11-30)

| Variant | Generation | Chat | Gen. 6.4k | Prompt processing | Peak VRAM |
|---|---|---|---|---|---|
| 4 CPU expert threads (the configuration) | 10.6-11.2 t/s | **10.1-10.2 t/s** | 8.6 t/s | 74.6 t/s (4k), 68-69 t/s (6.4k), 61.5 t/s (14.8k) | 1933 MiB |
| 6 threads | 10.7 t/s | 9.8 t/s | 8.7 t/s | 68 t/s (6.4k) | |
| 8 threads (all hardware threads) | 10.4 t/s | 9.3 t/s | 8.1 t/s | 68 t/s (6.4k) | |

- **4 CPU threads**, one per core, generate fastest; vLLM's own threads need the rest.
- **Context**: 350 MB of int8 KV cache hold 16966 tokens: the 25 sliding-window layers reserve their window and one
  prefill chunk (~165 MB), the 5 full-attention layers take ~8 KB per token. 330 MB held 15488 tokens. The peak is
  1933 MiB with a 14800-token prompt, 64 MiB below the 1997 MiB of the GPU.
- **Prefill chunks of 512 tokens and no async scheduling**: each prefill chunk copies all experts over PCIe (11.2 GiB,
  ~3.5 s), so larger chunks would process prompts faster, but each sliding-window layer reserves one chunk (two with
  async scheduling) of KV cache, which costs context: ~55 MB, ~6.5k tokens, per 512 tokens.
- RAM: 16.1 GiB for the container, of which 12.4 GiB are the pinned experts and embedding.

## CPU KV-cache offloading (2026-11-30)

Prompt processing is slow on this GPU, so a conversation that other prompts have pushed out of the GPU's KV cache
(an agent resumed after others have worked on the server) took a minute or more to process again. With
`kv-offloading-size` and `kv-offloading-backend: native`, vLLM keeps the evicted prefix-cache blocks in pinned RAM
and loads them back ([`../agx_ai/benchmark/vllm/prefix_return.py`](../agx_ai/benchmark/vllm/prefix_return.py): the
conversation, the same again, other prompts that evict it, the conversation again; greedy answers compared with the
first):

| Model | Conversation | Evicted by | Cold | Again (GPU cache) | After eviction (CPU cache) | Same answer | Loaded |
|---|---|---|---|---|---|---|---|
| E2B | 12027 tokens | 2 x 50000 tokens | 62.3 s | 0.56 s | **0.67 s** | yes | 40 MB (3.3 KB per token) |
| 26B-A4B | 6031 tokens | 2 x 12000 tokens | 83.9 s | 2.37 s | **2.42 s** | yes | 169 MB (28 KB per token) |

- **No cost on the GPU or in prefill speed**: the startup memory and the KV cache size were unchanged (88275 and
  16966 tokens), and the cold prompts ran at the usual speed (E2B 193 t/s for 12k tokens, 26B-A4B 72 t/s for 6k).
  The Gemma 4 offloading fix of `vllm.patch` (MTP drafter and sliding-window groups) works here too.
- **Size**: 2 GiB for E2B (~650k tokens) and 4 GiB for 26B-A4B (~150k tokens), a few full-context conversations each.
  The region is a shared-memory file (`/dev/shm`, 4.29 GB for 4 GiB), on top of the RAM in the summary table.
- 26B-A4B returns in 2.4 s rather than 0.7 s because the last, partial block of the prompt and the first token run
  through all experts (copied over PCIe), like the GPU-cache hit.

## Prefill kernels (2026-12-01)

The head-size-512 attention and the dp4a GEMM took 32 % and 46 % of E2B's prefill
([above](#where-the-prefill-time-goes)). Microbenchmarks in a container on the idle GPU (`torch.utils.cpp_extension`,
the kernels against an FP32 reference; synthetic int8 K/V in vLLM's row layout, scattered pages, 8 query heads per KV
head).

**Attention: two blocks per SM.** The general (prefill) variant of
[`../vllm/patches/attn_i8.cu`](../vllm/patches/attn_i8.cu) ran one block of 8 warps per SM, whose three barriers per
16-key tile left the SM idle. Pascal's 96 KiB of shared memory per SM hold two of its blocks (37.4 KiB for head size
512, 45.8 KiB for 256), so it is now compiled for two (at most 128 registers per thread, no spills); GPUs with more
shared memory per block (the T550) keep their variant. The outputs are bit-identical:

| Prefill chunk of 512 tokens | Before | Two blocks per SM |
|---|---|---|
| Head size 512, 4k / 8k / 16k / 32k tokens of context | 111 / 200 / 407 / 818 ms | **88 / 155 / 313 / 630 ms** |
| Head size 256, 512-token window (E2B) | 5.93 ms | **4.56 ms** |
| Head size 256, 1024-token window, 16 query / 8 KV heads (26B-A4B) | 22.2 ms | **17.2 ms** |
| Head size 512, 16 query / 2 KV heads (26B-A4B), 8k | 402 ms | **302 ms** |

In the server (the E2B configuration with CPU KV offloading, `bench_http --tests prompt depth`; two runs with the new
kernel):

| E2B | Before | Two blocks per SM |
|---|---|---|
| Prompt of 4096 tokens | 279 t/s | 286-315 t/s |
| Prompt processing at 6.4k / 16k / 32k tokens | 220 / 150 / 98 t/s | **237-251 / 168-171 / 114-115 t/s** (+8-14 / +12-14 / +16-18 %) |
| Generation at 6.4k / 16k / 32k tokens | 26.5 / 20.2 / 15.1 t/s | **27.7-28.5 / 21.7-22.0 / 16.8-16.9 t/s** |

Generation gains too: the verification of the MTP drafts (3 tokens x 8 heads) runs on the general variant.

| 26B-A4B (with CPU KV offloading) | Before | Two blocks per SM |
|---|---|---|
| Prompt of 4096 tokens | 76.1 t/s | **78.3 t/s** |
| Prompt processing at 6.4k / 14.8k tokens | 69.5 / 60.7 t/s | **72.2 / 64.8 t/s** (+4 / +7 %) |
| Generation at 6.4k / 14.8k tokens | 8.8 / 8.0 t/s | 8.7 / 7.9 t/s (decode is unchanged) |

26B-A4B's prefill is dominated by copying its experts over PCIe, so it gains less. Both models: the same peak memory
(E2B 1908 MiB, 26B-A4B 1906 MiB for the server process), and the outputs of the old and new kernel are bit-identical
(prefill and MTP verification shapes of both models).

Where the time of the head-size-512 kernel goes (8k tokens of context, 155 ms): without P V it took 88 ms, without
Q K^T 115 ms, so P V ~65 ms, Q K^T ~38 ms, and ~50 ms for the K/V tile loads, the softmax and the barriers. Each block
holds only 4 tokens (32 query rows), so it reads all keys of the context for 4 tokens.

Rejected:

- **P V with dp4a** (P with the V scale folded in, as uint8 with a scale per row and tile; V transposed to 4 keys per
  word with byte permutes): 164 instead of 155 ms at 8k, and a larger error (0.95 instead of 0.87 %). The FP32 FMAs of
  P V are not the limit.
- **dp4a GEMM variants** (`bench_gemm`: E2B's and 26B-A4B's shapes with 512 rows; all with the same error):

  | GEMM kernel | TOPS (all shapes) |
  |---|---|
  | The current one: 64 x 64 tile, 4 x 4 outputs per thread, int4 weights unpacked in the inner loop | **2.00-2.04** |
  | Weights unpacked to int8 in shared memory once per tile (no nibble masks or -8 correction in the loop), 4 x 8 outputs per thread | 1.95 |
  | The same, 4 x 4 | 1.76 |
  | Warps over the rows and lanes over the columns (each activation load is a broadcast to the warp), 8 x 4 | 2.04 |
  | The same, 16 x 2 / 8 x 2 / 4 x 2 / 8 x 1 | 1.74 / 2.00 / 1.50 / 1.29 |
  | 8 x 4 with the next stage's loads in flight, 32-bit offsets and a 3-operation int4-to-int8 conversion | 1.86 (spills at 128 registers), 1.80 with one block per SM |
  | 8 x 4 with the integer sum started at the bits of 2^23 + 2^22 (one FADD instead of a quarter-rate I2F) | 1.93 |
  | 8 x 4 without global loads after the first stage (compute only, wrong results) | 2.46 |

  The compute-only ceiling is 2.46 TOPS: per 8 dp4a, each output needs a float conversion and two FP32 operations for
  the scales of the block of 32 (weights and activations), and the global loads cost another ~20 %. The MoE GEMM with
  the weights unpacked in shared memory: w13 6 % slower, w2 15 % faster, ~1 % overall (26B-A4B's shapes, 32 rows per
  expert).

## Fast prefill of the KV-shared layers (2026-12-02)

**Why llama.cpp processed E2B's prompts 2.1-2.5 times as fast.** Split into a part per token and a part that grows
with the context (the benchmarks' prompts of 4k-32k tokens), vLLM took ~2.7 ms per prompt token plus ~0.37 ms per
1k tokens of context, llama.cpp ~1.1 ms plus ~0.21 ms. E2B's linear layers need ~1.88 G multiply-adds per token;
at vLLM's 2.0 TOPS that alone is 1.9 ms, so llama.cpp would have needed 3.4+ TOPS of the MX150's ~5.4 for the
same work. It does less work instead: the last 20 of E2B's 35 layers (`num_kv_shared_layers`) read the KV cache of
earlier layers and write none of their own, so in a prefill only the token that is sampled needs them, and
llama.cpp drops the other prompt tokens before the first of them (`prune_shared` in `src/models/gemma4.cpp`). These
layers hold ~68 % of the linear layers' work (their MLPs are double-wide, 12288) and 4 of the 7 full-attention
layers. (Nsight Systems 2025.3 records no kernels on Pascal, so neither engine could be traced.)

vLLM has the same optimization (`kv-sharing-fast-prefill`, YOCO-style; Gemma 4's model splits into a self-decoder
for all tokens and a cross-decoder for the tokens that need logits), off by default. It refuses it with speculative
decoding that uses the target's hidden states, which includes Gemma 4's MTP. But Gemma 4's drafter is Q-only: it
reads the target's KV cache and writes none, and after a prefill it uses only the hidden state of each request's
last token, a logits position, which the cross-decoder computes exactly (verification steps compute all of their
tokens). So `vllm.patch` allows the combination for Gemma 4's MTP.

Without MTP (the drafter's prompt pass is not needed then):

| E2B, no MTP | Regular prefill (2026-11-30) | Fast prefill |
|---|---|---|
| Prompt of 4096 tokens | ~280 t/s | **788 t/s** |
| Prompt processing at 6.4k / 16k / 32k tokens | 234 / 158 / ~110 t/s | **622 / 423 / 280 t/s** |
| Generation at 6.4k / 16k / 32k tokens | 22.0 / 18.7 / - t/s | 21.6 / 18.2 / 14.3 t/s |
| Peak VRAM | | 1805 MiB |

With MTP 2 (the configuration), alternating in the same thermal state (the laptop was warmer than in the earlier
measurements, so both are below the summary table's generation numbers):

| E2B, MTP 2 | Regular prefill (2 runs) | Fast prefill (2 runs) |
|---|---|---|
| Prompt of 4096 tokens | 240-250 t/s | **642-645 t/s** (677 t/s in an earlier, cooler run) |
| Prompt processing at 6.4k / 16k tokens | 196-197 / 146-149 t/s | **472-489 / 345-347 t/s** |
| Edit: prompt of 2.4k tokens | 220-233 t/s | **578-613 t/s** |
| Chat | 30.7-31.0 t/s | 31.1-31.2 t/s |
| Generation at 6.4k / 16k tokens | 25.1-25.5 / 19.8 t/s | 24.9-25.1 / 19.7-19.8 t/s |
| Edit: generation | 40.9-41.1 t/s | 40.5-41.0 t/s |
| Draft acceptance (chat, 6.4k, 16k, edit) | 47.5 / 46.1 / 41.9 / 94.3 % | the same |
| Peak VRAM | 1919 MiB | 1923 MiB |

- **Prompt processing 2.4-2.6 times as fast**, as fast as llama.cpp ([above](#vllm-or-llamacpp)); 32k tokens 241 t/s
  (112-115 before), 64000 tokens 144 t/s (70 before), with a peak of 1919 MiB (the same as before) and the same KV
  cache (88275 tokens).
- **Generation and the drafts are unchanged:** the identical draft acceptance shows that the drafter gets the same
  hidden states.
- **The drafter's pass over the prompt** cost ~15 % of the shorter prefill (788 vs. 677 t/s for 4096 tokens without
  and with MTP): the Q-only drafter still ran over all prompt tokens, although only the last one is used. Since
  2026-12-03 it runs only there ([below](#the-drafters-prompt-pass-2026-12-03)).
- **Quality** (without MTP, `quality_http --tests retrieval --depth 4000 12000 --logprobs 20`, against the regular
  prefill with the same chunks): retrieval answers identical (88/88, 79/88 correct), mean KLD 2.5e-5 (99 %: 0.00087),
  no changed top tokens. The cross-decoder's attention runs the general kernel for fewer queries, so the results are
  not bit-identical, but the difference is a sixth of the int4 lm_head's (0.00015).
- **Only E2B** of the three models has KV-shared layers (26B-A4B and Qwen3.6-35B-A3B have none).

### The drafter's prompt pass (2026-12-03)

vLLM ran Gemma 4's MTP drafter over every prompt chunk: over each chunk that drafts nothing (all but the prompt's
last) only "to keep the drafter KV in sync", and over the whole last chunk to sample from its last token. The Gemma 4
drafter is Q-only: it writes no KV cache, and of a chunk only the last token's output is used. `vllm.patch`
(`v1/worker/gpu/spec_decode/gemma4/speculator.py`) now skips the drafter for the chunks that draft nothing and runs
it for the last chunk on each request's last token alone, as one decode step over the target's KV cache
(`VLLM_GEMMA4_MTP_FULL_PREFILL=1` restores vLLM's behaviour). A first version only did the latter and gained nothing
measurable, as the chunks before the last were the cost.

| E2B, MTP 2, towers on the CPU (alternating, 2 runs each) | Drafter over all prompt tokens | Last token only |
|---|---|---|
| Prompt of 4096 tokens | 629-633 t/s | **658-691 t/s** |
| Prompt processing at 6.4k / 16k tokens | 528-536 / 359-361 t/s | **578-580 / 399-401 t/s** |
| Edit: prompt of 2.4k tokens | 655-668 t/s | **701-713 t/s** |
| Chat, generation at 6.4k / 16k, edit | 34.3 / 27.0-27.1 / 20.9-21.0 / 44.3-44.9 t/s | 34.3 / 27.1-27.2 / 20.7-21.0 / 44.8 t/s |
| Draft acceptance (chat, 6.4k, 16k, edit) | 47.5 / 46.1 / 41.9 / 94.3 % | the same |
| Peak VRAM | 1921 MiB | 1921 MiB |

Prompts 4-11 % faster (the more chunks, the more), generation and drafts unchanged (identical acceptance: the drafter gets the same hidden state
and sees the same KV cache), images and audio as before.

## Images, audio and video (2026-12-02)

E2B's vision and audio towers (0.47B parameters, 0.9 GiB in 16 bits) do not fit next to the model on the GPU, so the
configuration was text only (`language-model-only`). Now they run on the CPU in FP32, with the generic image's
`GEMMA4_VISION_DEVICE=cpu` ([`../agx_ai/vllm/patches/cpu_vision_gemma4.py`](../agx_ai/vllm/patches/cpu_vision_gemma4.py)
and `gemma4_mm.py` in [`../vllm/vllm.patch`](../vllm/vllm.patch), new): transformers' towers, the same modules that
vLLM runs on the GPU, are built on the CPU, compute there through vLLM's own encode code, and only their output goes
to the GPU, to the embedders. The image now also has vLLM's `audio` extra (av, scipy, soundfile, soxr), which the
official image has; without it, audio requests failed ("Please install vllm[audio]").

Tests (`mmtest.py`-style requests, temperature 0, without thinking):

| Input | Time | Prompt tokens | Answer |
|---|---|---|---|
| Image 640x480, a red and a blue rectangle | 10.7-11.2 s | 289 | Colours right, positions only "horizontally" (they are diagonal) |
| Image 1280x960 (`bench_http.py --tests image`) | 10.6 s prompt, 11.6 s in all | 284 | |
| Speech, 1.4 s ("Front center") | 0.6-0.7 s | 52 | "front center" |
| Music, 30 s | 6.4-6.9 s | 768 | A plausible description |
| Video, 4 s: red, then blue (6 frames) | 13.4 s | 456 | Red at 00:00, blue at 00:03 (correct) |

The vision tower's threads (`GEMMA4_VISION_THREADS`), 1280x960 image: **4: 10.6 s**, 8: 11.4 s, 2: 15.5 s.

Against the text-only configuration (same image, alternating, two rounds each):

| | Text only | With the towers on the CPU |
|---|---|---|
| Chat | 34.2-34.5 t/s | 34.3-34.6 t/s |
| Generation at 6.4k / 16k tokens | 27.2-27.3 / 20.9-21.1 t/s | 27.1-27.2 / 21.0 t/s |
| Prompt processing at 4k / 6.4k / 16k tokens | 688-692 / 544-546 / 362-367 t/s | 641-648 / 542-547 / 362-364 t/s |
| 64000-token prompt | | 142 t/s |
| KV cache, peak VRAM | 88275 tokens, 1923 MiB | 88275 tokens, 1921 MiB (also with the 64k prompt) |
| RAM (the container's anonymous memory) | 6.4 GB | 10.1 GB |

- **No VRAM and the same speed**, except ~0.4 s more for a 4k-token request (the 4k prompt test; the longer prompts
  do not show it), probably vLLM's multimodal input processing, which text requests also go through.
- 30 s of audio (768 tokens) worked with prefill chunks of 512 tokens. A video is limited to 6 frames, as Gemma 4
  needs it in one chunk (~78 tokens per frame).
- llama.cpp ([`../llama-cpp-t480`](../llama-cpp-t480/README.md)) runs E2B's vision encoder on the CPU too
  (`no-mmproj-offload`; its image time was not measured).

## Qwen3.6-35B-A3B

[`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml): Qwen's hybrid MoE model (40 layers: 30 Gated DeltaNet
and 10 full-attention layers with a gated output; 256 routed experts of which 8 per token, plus one shared expert;
3B active parameters) like 26B-A4B above: the experts (17.1 GiB) and the embedding (0.27 GiB) in pinned RAM, decode
with the selected experts on the CPU (`VLLM_DP4A_CPU_MOE=1`, 4 threads), prefill with all experts of a layer copied
to the GPU over PCIe. Everything else, 1.05 GiB, is on the GPU in int4.

### Checkpoint

The dp4a kernels take symmetric int4 with a scale per 32 values (llama.cpp's q4_0), which no published checkpoint of
this model has (the AWQ ones are asymmetric, the GPTQ ones have groups of 128 and keep the Gated DeltaNet projections
in BF16, too large for 2 GB). [`../agx_ai/vllm/quantize_qwen35_moe_dp4a.py`](../agx_ai/vllm/quantize_qwen35_moe_dp4a.py)
writes that format from the BF16 checkpoint without calibration: every linear weight (also the MTP layer), the
lm_head and the embedding in int4 with group size 32, each group with the scale of least squared error (as
`--rounding mse` of `repack_gemma4_qat.py`); the routers, the shared-expert gates, `in_proj_a`/`in_proj_b`, the norms
and the vision tower unchanged. The official checkpoint stores each layer's experts as fused 3D tensors, which
llm-compressor's `model_free_ptq` does not split, so the script writes them per expert, the layout of vLLM's
compressed-tensors MoE loader. It downloads the 72 GB of BF16 shards one at a time and deletes each one after
quantizing it on the GPU, so the disk needs only the 19.5 GiB of the result (~65 min, bound by a 20 MB/s download):

```sh
docker run --rm --gpus all -v ~/.cache/vllm-models:/models -v $PWD:/work -w /work -e PYTHONPATH=/work \
    --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest -m agx_ai.vllm.quantize_qwen35_moe_dp4a \
    Qwen/Qwen3.6-35B-A3B /models/Qwen3.6-35B-A3B-int4-g32
```

### What vLLM v0.34.0 needed (2026-12-01)

In `vllm.patch` and the generic image, for all GPUs unless noted:

- **The previous Qwen3.5 implementation on GPUs older than sm_75**: since v0.34.0, `vllm.models.qwen3_5` uses a new
  NVIDIA-only implementation (`models/qwen3_5/nvidia/model.py`, eager with breakable CUDA graphs and fused kernels),
  which calls FlashInfer kernels (`gemma_rmsnorm`) that need sm_75 ("FlashInfer requires GPUs with sm75 or higher").
  Pascal now gets the previous one (`model_executor/models/qwen3_5.py`), which the other platforms still use.
- **The quantized embedding and the CPU vision tower in the new implementation too**: `vllm.patch` passed the
  quantization config to the embedding (int4 embeddings of `quantize_qwen35_moe_w4a16.py`) and built the CPU vision
  tower (`QWEN38_VISION_DEVICE=cpu`) only in the previous file, which v0.34.0 no longer uses on NVIDIA GPUs; the new
  one created a 1 GiB FP16 embedding. Both files now have them, as does the new MTP module.
- **The embedding created in pinned RAM** with `cpu-offload-params: [embed_tokens]` and UVA (as Gemma 4 does), so that
  it never has to fit on the GPU; it stayed on the GPU before, and with it the last layers' experts did not fit there
  for the moment between their creation and their offloading.
- **The Gated DeltaNet prefill on CUDA cores** ([below](#gated-deltanet-prefill)).
- **64-row MoE tiles on Pascal** ([below](#prefill-chunks-and-moe-tiles)).
- The lm_head is no `Linear` module in vLLM, so it needs a config group of its own in the checkpoint
  (`re:.*lm_head$`, like `re:.*embed_tokens$`), else vLLM creates it unquantized.

### Gated DeltaNet prefill

vLLM runs the prefill of the Gated DeltaNet layers with FLA's chunked algorithm (`chunk_gated_delta_rule`, Triton),
built from `tl.dot`, which Triton compiles to slow FMA loops on GPUs without tensor cores: on the MX150 its state
recurrence kernel (`chunk_gated_delta_rule_fwd_kernel_h`, 74 % of the time) reached ~18 GFLOPS, and autotuning the
kernels took ~12 min on the first start. The recurrence itself is cheap (about 3 x 128 x 128 FMAs per token and value
head) and parallel over the 32 heads and the 128 value columns of each head's state, so
[`../vllm/patches/gdn_rec.cu`](../vllm/patches/gdn_rec.cu) runs it token by token with the state in FP32 registers:
each column split over 4 threads of 32 keys, two warp shuffles per dot product, q and k staged in shared memory, and
the decay applied lazily (the registers hold S / c with c the product of the decays, folded back below 1e-20).
`VLLM_GDN_RECURRENT_PREFILL=1` makes the FLA backend of vLLM's `ChunkGatedDeltaRule` call it (FP16, head sizes 128,
already normalized q and k), and it writes its output straight into the layer's output buffer, as FlashInfer does.

Microbenchmark (`chunk_gated_delta_rule` against an FP32 reference recurrence, Qwen3.6's 16 key and 32 value heads,
3 sequences of 100, 1 and 299 tokens with random initial states):

| Kernel | Error of the output | Error of the final state | 30 layers, 2048 tokens | 30 layers, 8192 tokens |
|---|---|---|---|---|
| FLA chunked (Triton) | 4.3e-4 | 1.5e-4 | 8.91 s (230 t/s) | 35.9 s (228 t/s) |
| Recurrent (`gdn_rec.cu`) | **2.1e-4** | **8e-8** | **0.68 s** (3030 t/s) | **2.22 s** (3690 t/s) |

In the server, the 30 layers took 1.0 s for a 3150-token prompt (3130 t/s). The recurrent kernel is also more exact:
FLA rounds the state to FP16 for its matrix products. With FLA, the Gated DeltaNet layers alone would have limited
prompts to ~230 t/s, and the whole model to ~75 t/s.

### Prefill chunks and MoE tiles

A prefill chunk copies all 17.1 GiB of experts over PCIe 3.0 x4 (5.8 s at 3.1 GB/s), so larger chunks are faster,
but with prefix caching vLLM cuts the chunks at the 1088-token blocks of the hybrid KV cache (`mamba-cache-mode:
align`, in which the Gated DeltaNet states are checkpointed per block): `max-num-batched-tokens: 2048` gave chunks of
1088 tokens. A profile of a 3150-token prompt (2176 + 974 tokens):

- the copies of the experts, overlapped with the expert GEMMs, 5.8 s per chunk;
- the expert GEMMs: with 256 experts, a 2176-token chunk gives each expert ~68 rows, so the 128-row tiles that the
  heuristic of `dp4a_w4a8.py` chose (tuned for Gemma's 128 experts) were half padding and took 9.7 s, more than the
  copies. 64-row tiles took 6.3 s; per padded row, they were also faster on Pascal (1.17 vs. 0.85 TOPS), so Pascal
  now takes them up to 256 rows per expert;
- the dense dp4a GEMMs 1.5 ms per token (~1.9 TOPS), the attention 0.6 ms per token at ~3k tokens, the Gated
  DeltaNet layers 0.3 ms, the rest (norms, convolutions, activations) ~1 ms.

| Prefill chunk | MoE tiles | Prompt 14.8k | Code 6.4k | Edit (2.3k) | Peak VRAM |
|---|---|---|---|---|---|
| 1088 (`max-num-batched-tokens: 2048`) | 64 | 87.2 t/s | 97.9 t/s | 83.0 t/s | 1759 MiB |
| 3264 | 128 (heuristic) | 96.2 t/s | 103.1 t/s | | 1955 MiB |
| **3264** | **64** | **110.5-113.0 t/s** | **119.5-120.8 t/s** | 98.1 t/s | 1943-1967 MiB |
| 4352 | 64 | out of memory in a Gated DeltaNet layer; with a third of the KV cache (6144 tokens): 113.4 t/s at 4.6k | | | 1941 MiB |

### CPU KV-cache offloading

[`../agx_ai/benchmark/vllm/prefix_return.py`](../agx_ai/benchmark/vllm/prefix_return.py) `--tokens 8000 --evict 2
--evict-tokens 7000`:

| `kv-offloading-size` | Cold | Again (GPU cache) | After eviction | Same answer |
|---|---|---|---|---|
| none | 65.7 s | 8.5 s | 68.3 s | yes |
| **2 GiB** | 66.3 s | 8.8 s | **8.7 s** | yes |

A hit costs 8.5-8.8 s rather than Gemma's 0.7-2.4 s: the prefix cache of a hybrid model resumes at the last
1088-token block boundary, and the rest of the prompt (here 414 tokens) goes through all experts, copied over PCIe.
The first measurements (2026-12-01) seemed to show a cost in generation speed (chat 12.2 instead of 13.7 t/s, with a
wide spread); the repeated A/B [below](#decode-speed-cpu-kv-cache-huge-pages-and-threads-2026-12-02) shows none, so
that was interference.

### Decode speed: CPU KV cache, huge pages and threads (2026-12-02)

With the published image of 2026-12-02 (whose experts are on transparent huge pages since `vllm.patch` of
2026-12-01) and the three Qwen fixes that the image lacked mounted (see [`../vllm/vllm.patch`](../vllm/vllm.patch)),
`bench_http.py --tests generation chat`, 18 chats each, two rounds in alternating order. "Compaction" is the CPU time
of the kernel's memory compaction thread (`kcompactd0`) during the run:

| Variant | Generation | Chat | Compaction |
|---|---|---|---|
| No CPU KV cache | 12.5 / 13.4 t/s | 12.7 / 13.0 t/s | 11 / 0.2 s |
| `kv-offloading-size: 1` | 14.0 / 14.2 t/s | 13.0 / 13.1 t/s | 0.1 s |
| **`kv-offloading-size: 2`, 4 expert threads (the configuration)** | **13.4-14.3 t/s** (4 runs) | **13.0-13.1 t/s** | 0-8 s |
| Experts without huge pages (no `MADV_HUGEPAGE`) | 13.4 / 13.0 t/s | 12.6 / 12.8 t/s | 0.2 / 34 s |
| 3 expert threads (`VLLM_DP4A_CPU_MOE_THREADS`) | 13.5 / 12.9 t/s | 12.5 / 12.3 t/s | 0 / 29 s |
| 6 expert threads | 14.3 / 13.1 t/s | 13.1 / 12.7 t/s | 0 / 85 s |

- **The CPU KV cache costs nothing**: 13.0-13.1 t/s with 0, 1 or 2 GiB. The 2 GiB stay.
- **Memory compaction disturbs the runs**: with ~8 GB of the RAM available, the kernel compacts memory to form the
  2 MiB pages of the experts, most of all right after a server that used small pages; the runs with tens of seconds
  of compaction are the slower ones. A production server starts once, after which it settles.
- **Huge pages help a little** (chat 13.0-13.1 vs. 12.6-12.8 t/s without them), and **4 expert threads** stay the
  fastest (3: 12.3-12.5 t/s; 6: no faster).
- The first run without the CPU KV cache also had a stray `clinfo` process at 100 % of a core.

### Quality

`quality_http.py --tests retrieval --depth 12000` (13362 tokens of context, top-20 log-probabilities), against the
configuration:

| Variant | Retrieval | Answers identical | Mean KLD | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|
| The configuration (FP16 Gated DeltaNet states, chunks of 3264) | 39/44 (31/32 single, 8/12 two-step) | | | | |
| Chunks of 2176 (noise floor) | 39/44 | 41/44 | 0.0032 | 0.052 | 3 |
| FP32 states (the model's default), chunks of 2112 (its block size) | 40/44 (31/32, 9/12) | 40/44 | 0.0046 | 0.126 | 4 |

FP16 states differ from the model's FP32 ones a little more than the noise floor (mean KLD 1.4 times, 99 % 2.4
times, one more two-step answer right with FP32). They stay: with FP32, the blocks of the hybrid cache are 2112
tokens long, so the chunks are 2112 instead of 3264 tokens, and 16384 tokens of context need 0.34 instead of 0.3 GB.

### Settings

- **Context**: 0.4 GB of KV cache hold 29660 tokens (int8 attention ~10 KB per token, plus the Gated DeltaNet states
  of each 1088-token block); `max-model-len: 24576` with prefill chunks of 2176 tokens keeps the peak at 1941 MiB with
  a 23000-token prompt ([below](#context-2026-12-03)). FP32 states would leave a third less.
- **No MTP** (its experts would run on the CPU for every draft token, see `../vllm/OPTIMIZATIONS.md`), no vision
  tower (0.9 GiB; the CPU vision tower of `cpu_vision.py` was not tried).
- RAM: 21.3 GB for the container, of which 17.4 GiB are the pinned experts and embedding, plus the 2 GiB of CPU KV
  cache.

### Context (2026-12-03)

Where the VRAM goes during a long prompt, measured in the server with a temporary probe around each layer
(`torch.cuda.max_memory_allocated`) and a memory snapshot with stack traces (`torch.cuda.memory._snapshot`):

| | MiB |
|---|---|
| Weights on the GPU (attention and Gated DeltaNet projections, shared experts, routers, int4 lm_head) | 1088 |
| KV cache (`kv-cache-memory-bytes: 300000000`) | 281 |
| MoE workspace (vLLM's modular kernel, sized for the chunk) | 77 |
| Residual stream and small buffers | ~75 |
| Activations of a Gated DeltaNet layer / a full-attention layer / an MoE layer, 3264-token chunk | +210 / +188 / +129 |
| Allocated at the peak / reserved by PyTorch / `nvidia-smi` (with the CUDA context) | 1709 / 1814 / 1935 |

The peak is the activations of one chunk, in the Gated DeltaNet layers (the fused q/k/v/z projection, 80 MB, stays
alive next to the convolution's output and the q/k/v copies) and, nearly as high, in the full-attention layers (the
q/gate/k/v projection and its copies). Shrinking only one of them gains nothing, and patching both would gain ~50-80
MB. Smaller chunks shrink all three: at 2176 tokens (2 blocks of the hybrid cache), the peak fell by 96 MiB, which
holds 10k more tokens (0.4 GB of KV, 29660 tokens):

| `max-num-batched-tokens`, context | Prompt 2.3k / 6.4k / 14k tokens | Chat | Generation at 14k | Edit | Peak VRAM |
|---|---|---|---|---|---|
| 3264, 16384 (before) | 98 / 121 / 96-111 t/s | 12.4-13.2 t/s (4 runs) | 10.2 t/s | 12.2 t/s | 1943 MiB (14.8k prompt) |
| **2176, 24576** | **117** / 100-103 / 92-98 t/s | 12.8-12.9 t/s (4 of 5 runs; one 11.6) | 9.9-10.3 t/s | 11.6-12.1 t/s | 1941 MiB (23k prompt, 82 t/s) |

Generation is the same within the noise (alternating A/B; in the runs without memory compaction, chat 12.9 vs.
13.1-13.2 t/s, at most 2 % apart; the slowest run of each, 12.4 with 144 s of compaction during the run and 11.6,
are outliers as in [Decode speed](#decode-speed-cpu-kv-cache-huge-pages-and-threads-2026-12-02)); prompts of several chunks are 6-15 % slower, as each chunk copies all
experts over PCIe, and short ones faster (a 2.3k prompt is one chunk either way). As the default model is for agents
and code, the configuration takes the context: 24576 tokens, as much as llama.cpp
([`../llama-cpp-t480`](../llama-cpp-t480/README.md)). Chunks of 1088 tokens would hold ~36k tokens for ~20 % slower
prompts (not tested).

## The Intel iGPU (not used)

Measured on 2026-12-01 with the probe of [`../vllm-t550/igpu`](../vllm-t550/igpu/README.md), to see whether the UHD
620 could help any of the three models. Under Linux, none of the T550's obstacles apply: there is no cap on the pinned
memory, a kernel launch takes 37 µs, and the iGPU does not fall asleep between the layers. The limit here is the
package's power budget (25 W sustained, 29 W short term), which the iGPU shares with the CPU cores.

- **Runtime:** Intel's current OpenCL runtime (`intel-opencl-icd` 26.05) no longer supports Gen 9. The last one that
  does, `intel-opencl-icd-legacy` 24.35.30872.45 (Ubuntu 26.04's package; also the newest tag of Intel's legacy
  branch), works on the host and in the probe's container.
- **The iGPU** (`clpeak`): 419 GFLOPS FP32, 801 GFLOPS FP16, 123 GIOPS int32, 367 GIOPS int16, 138 GIOPS int8, and
  25-30 GB/s of the 38.4 GB/s of the DDR4-2400. Gen 9 has no DP4A, so the probe's kernel uses 16-bit multiply-adds
  (`-DNO_DP4A`), which give the CPU reference's results within 3e-7.

**Decode.** One MoE layer of Gemma 4 26B-A4B for one token (8 experts, 26.8 MB of q4_0 weights read from RAM), on the
CPU (the dp4a CPU kernel of the server, 4 threads, `agx_ai/vllm/bench_dp4a_cpu_moe.py`) and on the iGPU (zero-copy
from host memory):

| Per layer | Alone | With the other one running |
|---|---|---|
| CPU, 8 experts | 1.3-1.5 ms (1.8-1.9 ms sustained over 20 s) | 3.2-3.4 ms (4.5 ms sustained), the iGPU computing back to back |
| iGPU, 8 experts | 1.27-1.43 ms of kernels; 1.6 ms per call back to back, 1.8 ms with 1.7 ms pauses (the GPU's part of a decode layer), ~2.0 ms sustained | 2.2-2.5 ms |
| Split, CPU's 5 experts | 0.9-1.0 ms (1.2 ms sustained) | **1.5-1.7 ms (2.2 ms sustained)** |
| Split, iGPU's 3 experts (1.7 ms pauses) | 0.88-0.99 ms | 1.03-1.17 ms |

A layer split between the two thus takes 1.5-2.2 ms, more than the CPU alone (1.3-1.9 ms): while the iGPU computes,
it runs at 700-900 of its 1150 MHz, and the CPU cores fall from 2.1-3.4 to 1.5-1.6 GHz. Both together read only ~17
GB/s sustained, less than the RAM gives, so the power budget sets the limit, not the RAM. The iGPU also has a fixed
cost of ~0.35 ms per call (its 3 experts took half the time of all 8), which would weigh more in Qwen3.6-35B-A3B's
smaller layers (0.7-0.8 ms on the CPU, 40 layers).

**Prefill** (not measured, estimated): the GPU copies the experts over PCIe, so the iGPU could only take a share of
them, computed in place. Without DP4A, its peak of ~180 G 16-bit multiply-adds per second (at 1150 MHz; 700-900 MHz
under load) would give each 512-token chunk of 26B-A4B a share like the CPU's, which already takes one in these chunks
and would lose its power to the iGPU. Each of Qwen's 3264-token chunks uses every weight ~100 times, so even an
iGPU at half of its peak would take ~10 % of the experts, ~5 % of the prefill, at the cost of a batched OpenCL MoE
GEMM, a third share in the balance of `dp4a_w4a8_cpu.cpp`, and the OpenCL runtime and `/dev/dri` in the container.

**E2B** runs entirely on the MX150, which beats the iGPU in compute and in memory bandwidth (48 GB/s), and a handoff
between them in every layer would cost more than the iGPU could give.

So the iGPU is not used. It still helps by driving the display, which leaves all of the MX150's memory to vLLM.

## Not tried

- Qwen3.6-35B-A3B: the vision tower on the CPU (`QWEN38_VISION_DEVICE=cpu`, ~1.8 GB of RAM in FP32, which is
  nearly all pinned already), MTP, a smaller prefill
  activation peak (splitting the Gated DeltaNet and the attention projections, ~50-80 MB, see
  [Context](#context-2026-12-03)), and 32-row MoE tiles for
  the experts that get few rows.
- Prefill attention with 8 tokens per block for head size 512 (64 query rows instead of 32; Gemma 4's full-attention
  layers), which would halve the K/V traffic per token. Evaluated on 2026-12-03 and left: each thread's FP32 output
  accumulators would double from 64 to 128 values, more than the 128 registers per thread of the two blocks per SM
  that made the kernel 1.3 times as fast on Pascal; it would need one block of 512 threads per SM, the configuration
  that the two blocks replaced. Head size 256 (Qwen3.6-35B-A3B, the sliding-window layers) has 64 rows already.
- 26B-A4B: the vision tower on the CPU as for E2B (`GEMMA4_VISION_DEVICE=cpu`), ~3.5 GiB more RAM next to its 16 GiB.
- More than one sequence at a time (`max-num-seqs`): the KV cache would hold ~1.35 full-context requests (E2B).
- 26B-A4B: MTP (its drafter's VRAM would come from the 16k tokens of context, and each draft token to verify adds its
  experts' work on the CPU), async scheduling or larger prefill chunks with a smaller context.

## Commands

Test server and benchmarks (stop the production container first):

```sh
CACHE_VOLUME=vllm-t480_vllm-cache DOCKER_ARGS="-e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e TRITON_CACHE_DIR=/root/.cache/vllm/triton -e TORCH_EXTENSIONS_DIR=/root/.cache/vllm/torch_extensions \
    -e VLLM_DP4A_W4A8=1 -e VLLM_CUDA_CORE_ATTN=1 -e VLLM_DISABLED_KERNELS=MarlinLinearKernel \
    -e VLLM_EXLLAMA_MAX_SCRATCH_MB=128 -e VLLM_EXLLAMA_ROW_CHUNK=50 \
    -e GEMMA4_VISION_DEVICE=cpu -e GEMMA4_VISION_THREADS=4" \
    uv run -m agx_ai.benchmark.vllm.test_server ghcr.io/agenttix/agx-ai/vllm-pascal:latest \
    vllm-t480/config-gemma-4-e2b-qat.yaml llama-cpp/llama-cpp.env
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --depth 6400 16000 32000 --prompt-tokens 64000 --timeout 3600 \
    --server-config vllm-t480/config-gemma-4-e2b-qat.yaml
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 4000 12000 --label "..."
```

Qwen3.6-35B-A3B needs the CPU experts and the recurrent Gated DeltaNet prefill too (add
`-e VLLM_DP4A_CPU_MOE=1 -e VLLM_GDN_RECURRENT_PREFILL=1` to `DOCKER_ARGS`):

```sh
uv run -m agx_ai.benchmark.bench_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --no-embedding \
    --tests generation prompt chat depth edit --depth 6400 14000 --prompt-tokens 23000 --timeout 3600 \
    --server-config vllm-t480/config-qwen3.6-35b-a3b.yaml
uv run -m agx_ai.benchmark.vllm.prefix_return --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env \
    --tokens 8000 --evict 2 --evict-tokens 7000
uv run -m agx_ai.benchmark.quality_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env \
    --tests retrieval --depth 12000 --label "..."
```

Building the image locally (from the root of the repository, ~1.8 h):

```sh
docker build -f vllm-t480/Dockerfile -t agx-ai/vllm-pascal:test .
```
