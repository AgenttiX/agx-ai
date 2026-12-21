# HyperQwen on the RTX 3090 of agx-z2e

[HyperQwen](https://github.com/syv-ai/HyperQwen) for Qwen3.8-27B on the RTX 3090 of agx-z2e, tuned for agentic coding
with one user and one or a few agents. HyperQwen is a patch series for vLLM 0.34.0, a re-quantized checkpoint and two
drafters (MTP and DFlash2). Its image (commit `5db33c8`, [since 2026-12-15](changelog.md#base-image-of-2026-12-14-tag-5db33c8)) is used with the settings in the `environment` of
[`docker-compose.yml`](docker-compose.yml), the CPU KV offloading of this repository added, and image and video input
with the vision tower on the CPU (see [Images and videos](#images-and-videos)). It replaces the
Qwen3.8-27B configuration of [`../vllm-rtx3090`](../vllm-rtx3090) on the same GPU and port (9931), with the same model
name (`Qwen/Qwen3.8-27B`) and API key, and is faster for one to three agents at once.

## Current configuration

| Model | Context | VRAM (peak) | RAM | Generation | Prompt processing | Notes |
|---|---|---|---|---|---|---|
| Qwen3.8-27B W4A16 (AutoRound, int4 lm_head), DFlash2 drafter (W4A16) + lookup drafting, int8 KV cache, pth-flash-attn | 139264 | 21478 MiB | 38 GiB: 32 GiB CPU KV cache, ~2 GiB embedding, ~4 GiB processes | chat 136 t/s; 128 / 110 / 80 / 71 t/s at 6.4k / 32k / 100k / 136k tokens of context; **290 t/s when copying code** (edits) | 1710 t/s at 6.4k, 1250 t/s at 100k, 1140 t/s at 128k with the [GPU unlock](changelog.md#gpu-unlock) (without: 1220 / 820 / 750 t/s) | up to 4 sequences; an agent's evicted conversation comes back from RAM (25k tokens: 1.8 s instead of 21 s); images and videos with the [vision tower on the Radeon VII](changelog.md#vision-tower-on-the-radeon-vii-2026-11-23) (1 megapixel: ~1.7 s instead of ~7 s on the CPU, which remains the fallback), no VRAM of the RTX 3090 |
| The same with the **[int4 KV cache](#int4-kv-cache-2026-11-23)** on pth-flash-attn ([`docker-compose.int4.yml`](docker-compose.int4.yml), opt-in) | **262128** | 21406 MiB with a 260k-token prompt | as above | chat 129 t/s; 119 / 113 / 80 / 69 t/s at 6.4k / 32k / 100k / 200k (the same as int8 per verify step); edits 307 / 279 t/s | 1854 / 1640 / 1251 / 929 t/s at 6.4k / 32k / 100k / 200k, 803 t/s for a 260k-token prompt | 1.95 times the KV pool in the same VRAM; output measurably less exact than int8 (mean KL divergence 12 times the noise floor, retrieval 121/132 vs 123/132), so not the default |
| [Terminal-RSI-27B](#terminal-rsi-27b) W4A16 (GPTQ by [`quantize_w4a16.py`](../agx_ai/vllm/hyperqwen/quantize_w4a16.py), int8 lm_head), same drafters and settings ([`docker-compose.terminal-rsi.yml`](docker-compose.terminal-rsi.yml)) | 124928 | 21448 MiB | as above | chat 126 t/s; 133 / 130 / 105 t/s at 6.4k / 32k / 100k; edits 243 / 227 t/s | 1830 t/s at 6.4k, 1216 t/s at 100k, 1176 t/s at 123k | the terminal-agent finetune of Qwen3.8-27B; 1.8x as fast as llama.cpp on the same GPU ([`../llama-cpp-rtx3090`](../llama-cpp-rtx3090/README.md)) |

Compared with the Qwen3.8-27B configuration of [`../vllm-rtx3090`](../vllm-rtx3090) as it was before (stock vLLM 0.31
with [`../vllm/v0.34.patch`](../vllm/v0.34.patch), GPTQ int4, MTP 2, Triton attention), measured on the same day with the
same tests: chat 136 vs 86 t/s (+58 %), generation 128 / 110 / 80 vs 80 / 67 / 41 t/s at 6.4k / 32k / 100k tokens of
context (+61 / +64 / +97 %), code edits 290 vs 107 t/s (2.7 times), prompt processing 822 vs 544 t/s at 100k (+51 %).
That configuration now has two of HyperQwen's optimizations too (see
[Combining the optimizations](changelog.md#combining-the-optimizations)): 155648 tokens of context, chat 83 t/s, 83 / 79 / 66 t/s,
edits 112 t/s, prompt processing 812 t/s at 100k. llama.cpp is slower for this model on this GPU (see
[`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md)).

For more than ~3 agents at once, `SPEC=mtp` is better (see [Concurrent agents](changelog.md#concurrent-agents)).

## Hardware

| | |
|---|---|
| Computer | agx-z2e (desktop) |
| OS | Ubuntu 26.04.1 LTS (kernel 7.0.0-38-generic), KDE Plasma desktop (Wayland) on the RTX 3090 |
| CPU | AMD Ryzen Threadripper 3970X (Zen 2, 32 cores, 64 threads) |
| RAM | 128 GB DDR4-2666 in 4 channels (8 x 16 GB unbuffered ECC DIMMs), 125.6 GiB visible to the OS |
| NPU | none |
| GPU | NVIDIA GeForce RTX 3090, which also drives the desktop (1.0-2.7 GiB of VRAM); driver 610.43.02 (CUDA 13.3), power limit 350 W (default), PCIe 4.0 x16 |
| GPU architecture | Ampere (GA102, sm_86) |
| VRAM | 24 GB GDDR6X (24576 MiB) |

The motherboard and the other GPUs are in [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#hardware).

## Setup

```sh
docker compose -f ../vllm-rtx3090/docker-compose.yml stop   # or ../llama-cpp-rtx3090, on the same GPU and port
docker compose run --rm prepare   # once: ~22 GB of downloads and a few minutes of re-quantization on the CPU
docker compose up -d
```

The image `ghcr.io/agenttix/agx-ai/vllm-hyperqwen` is HyperQwen's image with the vision tower on the CPU, built from
the [`Dockerfile`](Dockerfile) of this directory by
[`../.github/workflows/deploy-docker-vllm-rtx3090-hyperqwen.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-hyperqwen.yml);
locally, from the root of the repository (the Python modules are in [`../agx_ai/vllm/hyperqwen`](../agx_ai/vllm/hyperqwen)): `docker build -f vllm-rtx3090-hyperqwen/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-hyperqwen:5db33c8 .` (another base: `--build-arg HYPERQWEN=ghcr.io/syv-ai/hyperqwen@sha256:...`, see [below](changelog.md#base-image-of-2026-12-14-tag-5db33c8)).

`prepare` runs HyperQwen's `docker/prepare.sh` into `~/.cache/vllm-models/hyperqwen`: it downloads
[`dbirks/Qwen3.8-27B-W4A16-AutoRound`](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound) (19.5 GB),
re-quantizes its BF16 lm_head and embedding (2.5 GB each) and its MTP module to int8, and downloads the "fast" variant
(the lm_head and the MTP module in int4 GPTQ, 1 GB, used by default) and the
[DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) re-quantized to W4A16 (1.2 GB). The first start
compiles kernels for ~5 min; later starts take 2-6 min (the caches are in the `cache` volume). The base image is that
of HyperQwen's commit `a174374` (2026-12-11, vLLM 0.34.0), pinned by digest (the earlier ones are in the sections "Base
image of ..." below). The project was called `qwen38-27b-rtx3090` before;
its last image under that name (`ghcr.io/syv-ai/qwen38-27b-rtx3090`) is from 2026-09-17.

The measurements were made on 2026-10-26 with the tools in [`../agx_ai/benchmark`](../agx_ai/benchmark/README.md): `chat`, `depth`
(real Python code as the context and a question about it) and the new `edit` test (a 2.2k-token file output again with
one identifier renamed, without thinking, as a coding agent's edit), all with the server's sampling settings
(temperature 1.0, top-k 20, top-p 0.95). The results are in
[`../benchmark/results/agx-z2e-kubuntu.jsonl`](../benchmark/results/agx-z2e-kubuntu.jsonl) (labels starting with
"z2e HyperQwen", "z2e vllm-rtx3090-hyperqwen" and "z2e vLLM Qwen3.8-27B"). The test servers ran with the
production containers stopped. VRAM figures are those of the vLLM processes, i.e. without the desktop, which used
1.0-1.3 GiB.

## CPU KV offloading

vLLM's native CPU KV offloading (`KV_OFFLOAD_GB`, `--kv-offloading-size`) keeps the prefix cache blocks that are evicted
from the GPU in pinned RAM. HyperQwen's launcher refuses it with `PTH_FA=1` as untested, so the entrypoint of
[`docker-compose.yml`](docker-compose.yml) removes that refusal from the launcher before starting it. Tested with
[`../agx_ai/benchmark/vllm/prefix_return.py`](../agx_ai/benchmark/vllm/prefix_return.py) (a 25030-token conversation, evicted from
the GPU by other prompts, then asked again; greedy). Without a CPU KV cache (HyperQwen's default), an evicted
conversation is computed again, as cold:

| CPU KV cache | Cold | Again (GPU prefix cache) | After 2 x 100k other tokens | After 1 x 120k other tokens |
|---|---|---|---|---|
| 16 GiB | 21.5 s | 1.7 s | 23.1 s: the cache was full (22.9 GB written) | 1.8 s |
| 40 GiB | 21.4 s | 1.7 s | **1.8 s** (0.89 GB loaded) | |

The answers were identical to the cold one in all cases. Each offloaded block carries a snapshot of the recurrent
(Gated DeltaNet) state, so the CPU cache needs ~100 KB per token, ~2.5 times as much as the GPU's int8 cache: 16 GiB
held less than the 225k tokens of the test. The configuration uses 32 GiB (~330k tokens, e.g. three agents with
100k tokens each). It is pinned at startup, as a file in the container's `/dev/shm` (`shm_size: 36gb`). HyperQwen's
compose file uses the host's `/dev/shm` (`ipc: host`), but its launcher deletes the offload files there that no
process of its own container maps, which could include those of another vLLM container with offloading.

As in [`../vllm-rtx3090`](../vllm-rtx3090), the offloading makes no measurable difference to the speed. The launcher
sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` with it (vLLM rejects KV connectors with expandable segments;
[`../vllm/v0.34.patch`](../vllm/v0.34.patch) allows them, HyperQwen does not), with no measurable difference to the VRAM
use either.

## Images and videos

Qwen3.8-27B has a vision tower (the Qwen3-VL architecture: 27 layers, 0.84 GiB in BF16). HyperQwen's launcher serves
the model text-only by default (`--language-model-only`). Its `VISION=1` keeps the tower's weights in pinned RAM, but
copies them to the GPU and runs it there, allows one image per request and no videos; its activations would need
~1 GiB more VRAM for a large image (as measured with Qwen3.8-Flash-Next in
[`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next/changelog.md#measurements-2026-10-13-agx-z2e)), i.e. ~25k tokens
less context. This image runs the tower on the CPU instead, like [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next)
and [`../vllm`](../vllm/README.md), so the KV cache and the context stay the same (146461 tokens, 139264 of context):

- [`cpu_vision.py`](../agx_ai/vllm/hyperqwen/cpu_vision.py): transformers' `Qwen3VLVisionModel` in FP32 on the CPU (the same module as in
  [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next); Qwen3.8 has no deepstack features), installed as
  `vllm/model_executor/models/qwen3_vl_cpu_vision.py`, with `QWEN38_VISION_DEVICE=cpu` and 32 threads
  (`QWEN38_VISION_THREADS`). With tensor parallelism ([`../vllm-rtx-a4000`](../vllm-rtx-a4000/README.md)), the workers
  split the frames of the videos and the images between them and exchange the embeddings (bit-identical results).
  Since vLLM 0.32 (HyperQwen's image of 2026-11-03), the processor sends raw uint8 pixels and the vision tower
  normalizes them (`mm_device_do_normalize`, on by default), so `qwen3_5.py` builds that normalization with CPU
  buffers and the CPU tower applies it before transformers' model. Without it, the tower would see unnormalized pixels.
- [`hyperqwen-vision.patch`](hyperqwen-vision.patch): Qwen3.5/3.8 (`qwen3_5.py`) creates it instead of vLLM's vision
  transformer and sets `mm_encoder_inputs_on_cpu`, and the encoder runner of vLLM's V2 model runner (which DFlash2
  uses) leaves the pixel values of such a model on the CPU, so that only the embeddings are copied to the GPU. The same
  changes as in [`../vllm/v0.34.patch`](../vllm/v0.34.patch) for Qwen3.8-Flash-Next. HyperQwen's `verify.sh`, which the
  container runs at every start, still finds all of its patches.
- [`docker-compose.yml`](docker-compose.yml) sets `VISION=1` (no `--language-model-only`), `VISION_OFFLOAD=0` (the
  launcher's weight offloading is for vLLM's tower) and, in `EXTRA_ARGS`, the limits of
  [`../vllm-rtx3070`](../vllm-rtx3070/README.md), except for the number of images: up to 64 images per request,
  scaled down to 1 megapixel each, and 1 video, sampled at 2 frames per second (vLLM's `qwen3_vl` video loader decodes only those), at most 64 frames and
  12.6 megapixels over all frames (~6000 tokens), and no encoder profiling (it would take minutes on the CPU).

Measured on 2026-10-28 with generated test media (greedy, without thinking; all answers correct):

| Input | Prompt tokens | Time of the request | Answer |
|---|---|---|---|
| 1280x960 image with text and three shapes | 1002 | 7.5 s (again: 1.8 s, from the caches) | the text, each shape's color and position |
| 16 1280x960 images, each with its number (2026-10-29) | 15614 | 115 s (again: 1.4 s) | the 16 numbers in order |
| 20-s 640x360 video, 30 fps: a red square moving from left to right, "ALPHA" in the first half and "OMEGA" in the second | 4602 | 30.5 s | the movement and the change of the text |
| The same in 1080p, 30 s | 5992 | 35-40 s | the same |
| 120k tokens of code and the 1080p video | 125993 | 187 s | the same |

The time is mostly the vision tower on the CPU, as in [`../vllm-rtx3090-flash-next`](../vllm-rtx3090-flash-next). The
container takes ~4 GiB more RAM (42 GiB). The tower takes no VRAM, but processing images and videos raises the VRAM
peak of the server processes from ~21480 to 21634 MiB (after an image 21260 MiB, after a 4602-token video 21632 MiB, no
more with larger videos or 120k tokens of context), ~130 MiB over the 21 GiB of the other configurations of this GPU.
Next to the desktop's 1.3 GiB, 1.6 GiB stayed free; with ~2.2 GiB of desktop, as during some of the tests, ~0.7 GiB.
To stay within 21 GiB, the KV cache could be ~150 MB smaller (~4k tokens less context), or the video limit ~3500
tokens (`videos_kwargs` `max_pixels` ~7 M). 16 images in one request had the same peak (21618 MiB).

The limit of images per request only checks the requests: vLLM's encoder cache and the VRAM peak depend on the size of
the largest image or video, not on their number, and without the encoder profiling nothing is reserved per image. With 4
images, an agent session (OpenCode) failed, including its compaction, once its conversation had more than 4
screenshots. The cost of many images is time: each image that is not in the prefix cache takes ~7 s on the CPU, so a
request whose prefix differs from the earlier ones (e.g. a compaction, if it has a system prompt of its own) computes all of
the conversation's images again (64 images: ~7.5 min), and each image takes ~1000 tokens of context.

The text speed is the same as without vision within the run-to-run variation (back to back on 2026-10-28, a warm
GPU: chat 119.5 vs 119.2 t/s, edits 269 vs 273 t/s, 105.6 / 84.4 vs 110.3 / 90.5 t/s at 6.4k / 32k tokens of context
with a lower draft acceptance in that run, prompt processing within 2 %).

## int4 KV cache (2026-11-23)

[`pthfa-int4/`](pthfa-int4/README.md) extends HyperQwen's pth-flash-attn kernel to read vLLM's
`int4_per_token_head` KV cache (packed int4 after a randomized Hadamard rotation, with a scale and zero point per token
and head), which vLLM itself reads only with its Triton attention (4.5-5.8 times slower on this GPU). The patch is
applied in [`Dockerfile`](Dockerfile); the int8 path is unchanged, and `PTH_KV_DTYPE=int4_per_token_head` selects
int4 ([`docker-compose.int4.yml`](docker-compose.int4.yml)). The DFlash2 drafter's layers use it too.

- **Context:** the same `KV_MEM` (5.95 GB) holds 281001 instead of 143870 tokens, so the context is 262128 tokens
  (the DFlash2 drafter caps it at 262136) instead of 139264. A 259742-token prompt with the 32 GiB CPU KV cache and
  the vision tower peaked at 21406 MiB and was answered correctly.
- **Speed:** the decode attention is 2.2 times as fast as with int8 at 32k-245k tokens, but DFlash2's 8-token verify
  is compute-bound and as fast as with int8, so chats, generation at depth, edits and prompt processing are the same
  within the run-to-run variation; at 200k tokens of context (which int8 does not fit): 71 t/s, 924 t/s of prompt
  processing.
- **Quality** (`quality_http.py --tests retrieval` at 8k / 32k / 100k, greedy, 132 questions):

  | Run | Correct | Same answers as int8 | Mean KLD (99 %, first token) | Changed top tokens |
  |---|---|---|---|---|
  | int8 | 123/132 | | | |
  | int8, another prefill chunk (noise floor) | 122/132 | 130/132 | 0.00023 (0.0065, 0.0010) | 2 |
  | int4 | 121/132 | 127/132 | 0.0028 (0.049, 0.0125) | 5 |

  All single lookups were right in every run; int4 got 25 of the 36 two-step lookups (int8: 27, noise floor: 26).
  The KL divergence is 12 times the noise floor: a small but real loss, which is why int8 stays the default and int4
  is the variant for prompts beyond 139k tokens.
- **The final image with the production settings** (32 GiB CPU KV cache, vision tower on the Radeon VII), int4 vs
  int8 (`--tests chat depth edit image --repeat 2`): chat 129.3 vs 138.3 t/s, 119.3 / 112.9 / 80.1 / 68.7 vs 117.5 /
  116.4 / - / - t/s at 6.4k / 32k / 100k / 200k, edits 307 vs 320 t/s, the same prompt processing; peak 21420 vs
  21428 MiB. The draft acceptance differed by a few points between the runs, as the generated text did.
- The kernel's correctness test ([`test_int4_attn.py`](../agx_ai/vllm/hyperqwen/pthfa_int4/test_int4_attn.py)) passes 20/20 cases
  against an FP64 reference (relative RMS error 3-6e-3, Triton int4 4-19e-3), also in the final image; a CUDA-graph
  replay is bit-identical to the eager launch. Details, kernel timings and commands: [`pthfa-int4/README.md`](pthfa-int4/README.md).

## Terminal-RSI-27B

[Teriminal-RSI/Terminal-RSI-27B](https://huggingface.co/Teriminal-RSI/Terminal-RSI-27B) (the organization's name is
spelled so) is a terminal-agent finetune of Qwen3.8-27B with the same architecture, including the vision tower and the
MTP head. Its published quantizations (2026-11-11) are GGUFs (bartowski, mradermacher, SolsticeAI) and an MLX NVFP4 for
Apple Silicon; there is no vLLM checkpoint, and HyperQwen's `prepare/` extends only a compressed-tensors W4A16 one.
[`quantize_w4a16.py`](../agx_ai/vllm/hyperqwen/quantize_w4a16.py) therefore makes one from the BF16 checkpoint with llm-compressor's GPTQ, in the
format of HyperQwen's base checkpoint: int4, symmetric, group size 128, static activation ordering, on every Linear
layer of the language model except `in_proj_a`/`in_proj_b`, calibrated on 256 chat and code samples of 2048 tokens
(UltraChat and Magicoder). It took 40 min on the RTX 3090 with the model in RAM (19 GB output, the vision tower, lm_head,
embedding and MTP module in BF16). HyperQwen's `prepare` then quantized the lm_head, the embedding and the MTP module to
int8 and built the 40k-row draft head; its "fast" variant (GPTQ int4 lm_head and MTP, calibrated on 300k captured
hidden states of the base model) is specific to the base model and was not rebuilt. The commands are in
[`docker-compose.terminal-rsi.yml`](docker-compose.terminal-rsi.yml).

Measured on 2026-11-11 with the image of this directory (HyperQwen `6ab9bd0`, vLLM 0.32.0) and the GPU unlock, with
`bench_http.py --tests generation prompt chat depth edit --repeat 2 --edit-depth 0 32000` and
`quality_http.py --tests retrieval --depth 9000 33000 61000 76000`:

| Variant | KV cache / context | Chat | Gen. 6.4k / 32k / 100k / 128k | Edit (short / after 32k) | Prompt 6.4k / 100k / full | Peak VRAM |
|---|---|---|---|---|---|---|
| DFlash2, `KV_MEM` 5.95 GB (as for the base model) | 143870 / 139264 | 123.1 | 144.8 / 121.6 / 87.9 / 72.2 | 239.9 / 221.1 | 1811 / 1222 / 1125 | **21984 MiB** (638 MiB free) |
| `SPEC=mtp` (the finetune's MTP head, int8, 3 drafts), `KV_MEM` 5.43 GB | 135822 / 124928 | 92.8 | 118.1 / 107.6 / 65.1 / - | 131.3 / 115.4 | 1804 / 1182 / 1144 | 20646 MiB |
| **DFlash2, `KV_MEM` 5.43 GB (chosen)** | 128755 / 124928 | **126.2** | **133.3 / 129.6 / 104.6** / - | **242.9 / 227.4** | 1831 / 1216 / 1176 | **21448 MiB** |

- **DFlash2 works with the finetune.** Its drafter was trained on the base model, but accepts the finetune's tokens
  even better (35-45 % instead of 26-33 % of the drafted tokens; the finetune often answers in a fixed JSON format).
  The finetune's own MTP head is much slower: chat -26 %, edits -46 %.
- **The int8 lm_head costs 526 MiB** at the peak compared with the base model's int4 one. With the base model's KV
  cache, only 638 MiB of the GPU stayed free next to the desktop, so the KV cache is 0.52 GB smaller: 124928 instead
  of 139264 tokens of context, with the same peak as the base model (21448 vs 21458-21500 MiB). A round-to-nearest
  int4 lm_head would cost +1.5 % perplexity by HyperQwen's measurement; the calibrated one needs its drafter pipeline
  (~4 h of captured hidden states).
- **Quality:** 164/176 retrieval answers (all 128 single lookups, 36/48 two-step lookups), against 166/176 for the
  base Qwen3.8-27B (llama.cpp `UD-Q4_K_M`) and 166/176 for this model's IQ4_XS GGUF in llama.cpp. Text answers (8/8)
  and image input with the vision tower on the CPU work.

## Other notes

- **Tool calls** work with the `qwen3_coder` parser, as in [`../vllm-rtx3090`](../vllm-rtx3090); HyperQwen also sets
  `--tool-strict-level parameter`. HyperQwen's `prepare` makes the chat template accept tool-call arguments as JSON
  arrays (some clients send them) and the reasoning efforts `minimal`/`high`/`max` (mapped to the template's levels).
- **Killing the container** (`docker rm -f`) leaves a zombie process for a minute or two while the 32 GiB of pinned RAM
  is released; `docker compose stop` (graceful) does not.
- HyperQwen requires the API key on every path except `/health`, `/ping`, `/load` and `/version`, so `/metrics`
  and `/tokenize` need the key too (unlike stock vLLM).
- Speculative decoding (MTP and DFlash2) does not change the sampled distribution. The int8 KV cache, the
  pth-flash-attn kernel and the FP16 recurrent state are HyperQwen's defaults for this mode on an RTX 3090; HyperQwen
  measured GSM8K 0.96 and perplexity unchanged with them. Not measured here.
