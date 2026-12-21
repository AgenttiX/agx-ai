# vLLM image for Qwen3.8-Flash-Next with image and video input

`ghcr.io/agenttix/agx-ai/vllm-flash-next`: the single-RTX-3090 runtime of Qwen3.8-Flash-Next by
[DominikBucko/qwen38-flash-next-3090](https://github.com/DominikBucko/qwen38-flash-next-3090) (its
[v0.1.0 release image](https://github.com/DominikBucko/qwen38-flash-next-3090/releases/tag/v0.1.0), pinned by digest),
with image and video input added. Built by
[`../.github/workflows/deploy-docker-vllm-rtx3090-flash-next.yml`](../.github/workflows/deploy-docker-vllm-rtx3090-flash-next.yml);
locally, from the root of the repository (the build context, as the Python modules are in
[`../agx_ai/vllm/flash_next`](../agx_ai/vllm/flash_next)):

```sh
docker build -f vllm-rtx3090-flash-next/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-flash-next:latest .
```

[`docker-compose.yml`](docker-compose.yml) runs it on the RTX 3090 of agx-z2e (`uv run agx-ai start vllm-rtx3090-flash-next`, which pulls the
latest images and stops [`../vllm-rtx3090`](../vllm-rtx3090), [`../llama-cpp-rtx3090`](../llama-cpp-rtx3090) and the other
configurations of the RTX 3090 and the Radeon VII; the reservation of the 1 GiB huge pages of the expert arena is
disabled so that it starts without root, see [`HOST_TUNING.md`](HOST_TUNING.md#1-gib-huge-pages-for-the-expert-arena));
its settings and the measurements behind them are in
[`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#qwen38-flash-next). [`../vllm-rtx3070`](../vllm-rtx3070) runs this image
on an 8 GB RTX 3070 too (without MTP, with an int4 lm_head and one hot expert per layer), and also the model with
stock vLLM, with a variant of `cpu_vision.py` ([`../agx_ai/vllm/patches/cpu_vision.py`](../agx_ai/vllm/patches/cpu_vision.py)) and the same encoder runner change in [`../vllm/v0.34.patch`](../vllm/v0.34.patch). The runtime serves the model text-only
(`--language-model-only`), although its model code supports images and videos. This image adds image and video
input and a faster CPU expert kernel:

- [`cpu_vision.py`](../agx_ai/vllm/flash_next/cpu_vision.py): the vision tower (Qwen3-VL architecture, 27 layers, 0.84 GiB in BF16) on the CPU,
  with transformers' `Qwen3VLVisionModel` in FP32. The vision tower takes no VRAM, and the text-only speed is
  unchanged. Selected with `QWEN38_VISION_DEVICE=cpu`, which the serve script sets; with `QWEN38_VISION_DEVICE=gpu`,
  vLLM's own vision transformer is used.
- [`vllm-mm.patch`](vllm-mm.patch) (vLLM):
  - the encoder runner leaves the inputs of the vision tower (the pixel values) on the CPU when the model asks for it
    (`mm_encoder_inputs_on_cpu`), so that they never take VRAM; only the embeddings are copied to the GPU, in BF16
    (5 KiB per token). Otherwise, the FP32 pixel values would be copied to the GPU (6 KiB per patch, ~150 MB for a
    1080p video) and back,
  - the Qwen3-VL processor takes a separate pixel budget for videos (`video_max_pixels`, over all frames), as
    `max_pixels` would otherwise limit both the images and each whole video.
- [`flash-next.patch`](flash-next.patch):
  - the model creates the CPU vision tower instead of vLLM's and sets `mm_encoder_inputs_on_cpu`,
  - the serve script enables image and video input (`QWEN38_VISION=1`, the default; `0` = text only as before):
    - images: at most `QWEN38_VISION_MAX_IMAGES` per request (default 4), scaled down to `QWEN38_VISION_MAX_PIXELS`
      (default 1048576 pixels),
    - videos: at most `QWEN38_VISION_MAX_VIDEOS` per request (default 1), sampled at 2 frames per second with vLLM's
      `qwen3_vl` video loader (only the sampled frames are decoded), at most `QWEN38_VISION_VIDEO_MAX_FRAMES` frames
      (default 64, longer videos are sampled more sparsely) and `QWEN38_VISION_VIDEO_MAX_PIXELS` pixels over all
      frames (default 12582912, ~6000 tokens). The model's own default (25 M pixels) would take ~1 min of CPU time
      and ~3 GiB of RAM for a 30-s 1080p video,
    - no encoder profiling: a dummy input of the maximum size would take minutes on the CPU,
  - it sets `gpu-memory-utilization` (`GPU_MEMORY_UTILIZATION`, default 0.8): vLLM checks at startup that this
    share of the GPU is free, and the runtime's default of 0.92 fails next to a desktop. The KV cache size is set
    explicitly anyway,
  - and, for the 8 GB RTX 3070 of [`../vllm-rtx3070`](../vllm-rtx3070/README.md#cpu-experts-2026-10-26) (added on
    2026-10-26): with `QWEN38_LM_HEAD_QUANT=1`, the lm_head is created with the checkpoint's quantization config, so
    that an int4 or int8 lm_head loads, and the serve script requires the MTP drafter only with `MTP_DEPTH` > 0.
    Until 2026-11-23 this was unconditional, which also gave the BF16 lm_head of the checkpoint here a quantized
    method, and the RTX 3090 configuration failed to start with MTP ("reduced draft vocabulary requires an
    unquantized LM head"); the RTX 3070 runs without MTP and was not affected,
  - and (2026-11-24) vLLM filters the top-k/top-p of 2-7 rows of logits with its Triton kernel instead of a full
    sort of the vocabulary: the rejection sampler of MTP 3 does it for 4 rows of 248320 logits in every decode step
    (919 instead of 248 µs; the step's tail on the GPU 4.8 instead of 5.4 ms),
  - and (2026-11-24) with `QWEN38_INT8_SKINNY=1`, the lm_head is converted to int8 after loading (one scale per row
    and 128 inputs, `QWEN38_INT8_SKINNY_MODULES`, default `lm_head`), with an int8 variant of the runtime's skinny
    Triton GEMM for it and for MTP's reduced draft head, which is a view of it. See
    [CPU kernel and prefetch](changelog.md#cpu-kernel-and-prefetch-2026-11-24),
  - and (2026-11-24) the PLE offload's request queue (of one) waits for its thread instead of failing: `put_nowait`
    raised `queue.Full` and killed the engine once when other programs loaded the serving processes' CPUs, and with
    `QWEN38_CPU_EXPERTS_FIFO`, the serve script starts all serving processes off the CPUs of the pool's and the
    loaders' real-time threads (`taskset`). See
    [GPU kernels, the Radeon VII and CPU isolation](changelog.md#gpu-kernels-the-radeon-vii-and-cpu-isolation-2026-11-24).
  - and (2026-11-29) the serve script takes up to 8 tokens per decode step in all (`MAX_NUM_SEQS` x (`MTP_DEPTH` + 1);
    one request before), `QWEN38_TORCH_COMPILE=1` compiles the model with `torch.compile` (off) and
    `QWEN38_COMPILATION_CONFIG` replaces the compilation configuration, and `QWEN38_GDN_MTP_TRITON=1` runs the Gated
    DeltaNet's MTP decode step with the Triton kernel of [`gdn_mtp_triton.py`](../agx_ai/vllm/flash_next/gdn_mtp_triton.py)
    (off), see [Restructured code, 2 parallel requests and other measurements](changelog.md#restructured-code-2-parallel-requests-and-other-measurements-2026-11-29).
  - and (2026-11-30) `QWEN38_TORCH_COMPILE=decode` compiles only the decode steps (batches of up to
    `QWEN38_COMPILE_MAX_TOKENS`, default 64, tokens; the larger ones run eagerly, in `vllm/compilation/decorators.py`),
    and `QWEN38_COMPILE_CUSTOM_OPS` sets vLLM's `custom_ops` with `torch.compile`; both off, see
    [Decode-only `torch.compile`, skipped CPU experts and the adaptive MTP depth](changelog.md#decode-only-torchcompile-skipped-cpu-experts-and-the-adaptive-mtp-depth-2026-11-30).
  - and (2026-12-09) `hyperconnection.py` mixes the streams of 1-16 tokens with the two Triton kernels of
    [`decode_kernels.py`](../agx_ai/vllm/flash_next/decode_kernels.py) and installs its other kernels at startup
    (`QWEN38_DECODE_KERNELS=0` turns all of them off), see [Decode kernels](changelog.md#decode-kernels-2026-12-09).
- [`abliteration.py`](../agx_ai/vllm/flash_next/abliteration.py), [`abliteration/`](abliteration) and hooks in `flash-next.patch` (2026-11-24):
  the optional removal of the refusal direction (`QWEN38_ABLITERATION`), see [Abliteration](changelog.md#abliteration-2026-11-24).
- [`int8_skinny.py`](../agx_ai/vllm/flash_next/int8_skinny.py) and hooks in `flash-next.patch` (2026-11-24): the int8
  lm_head (`QWEN38_INT8_SKINNY`) above.
- [`cpu-moe.patch`](cpu-moe.patch) and [`cpu_moe/`](cpu_moe) (the runtime's `cpu_moe.cpp`, which computes the cold
  experts on the CPU during decode, and `bridge_cuda.cu`, the GPU's side of its requests; compiled at startup). The
  patch has the hooks, and the larger additions are in headers that the Dockerfile copies next to `cpu_moe.cpp` and
  that it includes at the same places:
  - (2026-10-26, [`cpu_moe_int.h`](cpu_moe/cpu_moe_int.h)) integer activations, selected at startup (the default
    stays FP32): `QWEN38_CPU_EXPERTS_INT8=1` quantizes each token's activations to int8 with one scale per 32 values
    (like llama.cpp's Q8_0 activations) and sums the products with the int4 weights exactly in int32 with AVX2's
    `vpmaddubsw`/`vpmaddwd`, instead of converting every weight to FP32 for an FMA. A thread computes an expert 2.3
    times as fast (in the cache: 25.8 instead of 11.0 GB/s of weights), so 8 threads reach the memory bandwidth that
    the FP32 kernel needs 16 or more for, and with faster RAM, the kernel has more headroom. The relative error of an
    expert's output is ~1 % (FP32: 1e-7); in the quality test it was not measurable (see
    [`../vllm-rtx3090/README.md`](../vllm-rtx3090/README.md#cpu-expert-kernel-2026-10-26)).
    `QWEN38_CPU_EXPERTS_INT16=1` uses int16 activations with `vpmaddwd` instead: practically exact (6e-5), 1.3 times
    as fast as FP32 per thread,
  - (2026-10-26) less per-layer overhead: each thread zeroes its own output buffer, and only the threads that
    computed an expert are summed, in parallel (before, one thread zeroed and summed the buffers of all threads in
    every layer, ~7 ms per decode step of 16 threads), and the experts with more tokens are computed first,
  - (2026-11-23, [`cpu_moe_rvii.h`](cpu_moe/cpu_moe_rvii.h)) cold experts on the Radeon VII, with the worker of
    [`rvii_experts/`](rvii_experts/README.md), see [Radeon VII experts](changelog.md#radeon-vii-experts-2026-11-23), and the
    decode requests of each expert counted (`QWEN38_EXPERT_USAGE`),
  - (2026-11-24) a faster int8 kernel, a prefetch of the next layer's likely experts into the L3 cache
    (`QWEN38_CPU_EXPERTS_PREFETCH`) and loader threads ([`cpu_moe_loaders.h`](cpu_moe/cpu_moe_loaders.h)), the kernel
    compiled with `-mtune=znver2`, and a decode trace for [`cpu_moe_bench`](#offline-benchmark-of-the-cpu-expert-kernel)
    (`QWEN38_DECODE_TRACE`); see [CPU kernel and prefetch](changelog.md#cpu-kernel-and-prefetch-2026-11-24). Also the scheduling
    priority of the pool's and the loaders' threads (`QWEN38_CPU_EXPERTS_FIFO` or `QWEN38_CPU_EXPERTS_NICE`,
    [`cpu_moe_priority.h`](cpu_moe/cpu_moe_priority.h)), and the idle request server polls every 1 ms after 1 s
    without requests instead of every 50 µs, see
    [GPU kernels, the Radeon VII and CPU isolation](changelog.md#gpu-kernels-the-radeon-vii-and-cpu-isolation-2026-11-24). And the
    prefetch predicted by the next layer's router (`QWEN38_CPU_EXPERTS_PREGATE`, the routers registered by
    `flash-next.patch`, the hint kernel in [`bridge_agx_kernels.cuh`](cpu_moe/bridge_agx_kernels.cuh)), see
    [Pre-gating prefetch](changelog.md#pre-gating-prefetch-2026-11-24),
  - (2026-11-25) the bridge kernels of the Radeon VII in prefill ([`bridge_agx_kernels.cuh`](cpu_moe/bridge_agx_kernels.cuh),
    [`bridge_agx_host.cuh`](cpu_moe/bridge_agx_host.cuh)), see
    [Radeon VII in prefill and automatic re-ranking](changelog.md#radeon-vii-in-prefill-and-automatic-re-ranking-2026-11-25),
  - (2026-11-26) the decode requests in BF16 and up to 8 tokens per decode step in the CPU's and the Radeon VII's
    decode path, see [BF16 decode requests and the adaptive MTP depth](changelog.md#bf16-decode-requests-and-the-adaptive-mtp-depth-2026-11-26),
  - (2026-11-30) `QWEN38_CPU_EXPERTS_SKIP_BELOW=w` (off): in decode, the CPU skips the (token, expert) pairs with a
    routing weight below `w`, see [Decode-only `torch.compile`, skipped CPU experts and the adaptive MTP depth](changelog.md#decode-only-torchcompile-skipped-cpu-experts-and-the-adaptive-mtp-depth-2026-11-30),
  - (2026-12-02) the CPU's prefill requests take up to 4096 instead of 512 tokens (in batches of experts), with int8
    activations as in decode, and report their CPU time per layer (`big_stats`) for the split prefill below, see
    [Split prefill and int8 CPU prefill](changelog.md#split-prefill-and-int8-cpu-prefill-2026-12-02).
- [`cpu-experts.patch`](cpu-experts.patch) (the runtime's Python side of the CPU experts: `cpu_experts.py`,
  `expert_store.py`, `stream_v2.py`, `gpu_share.py`, `compressed_tensors_moe_wna16.py`): the Python side of the
  above (the pre-gating hints, the 8-token BF16 request layout), and
  - (2026-11-25) with [`rvii_prefill.py`](../agx_ai/vllm/flash_next/rvii_prefill.py): the Radeon VII computes some of
    its experts in prefill chunks (`QWEN38_RVII_PREFILL`; the hooks in `stream_v2.py`), and the runtime publishes its
    hot experts for the worker's automatic re-ranking and starts with the worker's ranking (`QWEN38_RANKINGS_AUTO`,
    in the serve script of `flash-next.patch`), see
    [Radeon VII in prefill and automatic re-ranking](changelog.md#radeon-vii-in-prefill-and-automatic-re-ranking-2026-11-25),
  - (2026-11-26) with `QWEN38_EXPERT_STORE_HUGETLB=1G`, the expert arena is taken from reserved 1 GiB huge pages (off
    by default; it falls back to transparent huge pages if there are not enough), see [`HOST_TUNING.md`](HOST_TUNING.md),
  - (2026-12-02) the split prefill (`QWEN38_CPU_PREFILL_SPLIT=1` in the compose file): in prefill chunks of
    `QWEN38_CPU_PREFILL_MAX`+1 to 4096 tokens, the CPU computes the least used of the streamed experts of each layer
    while the RTX 3090 streams the others, see [Split prefill and int8 CPU prefill](changelog.md#split-prefill-and-int8-cpu-prefill-2026-12-02).
- [`host-kv.patch`](host-kv.patch) and [`host_kv.py`](../agx_ai/vllm/flash_next/host_kv.py) (2026-12-04, off by
  default): with `QWEN38_HOST_KV_BYTES`, the QSA attention K/V beyond the VRAM tier of the KV cache pool in pinned RAM
  (two tiers of block ids in vLLM's block pool, CUDA VMM tensors whose host-tier pages are RAM, prefill staging of the
  host blocks in VRAM); with the serve script's `QWEN38_YARN_FACTOR`, YaRN for up to 1000000 tokens of context; and
  [`route_bias.py`](../agx_ai/vllm/flash_next/route_bias.py) with a hook in `flash-next.patch`: `QWEN38_ROUTE_BIAS`,
  a decode-time bias on the router logits of the GPU's and the Radeon VII's experts; see
  [Ideas from Millie Runtime](changelog.md#ideas-from-millie-runtime-kv-in-ram-yarn-and-a-routing-bias-2026-12-04).
- [`mtp-adaptive.patch`](mtp-adaptive.patch) and [`mtp_adaptive.py`](../agx_ai/vllm/flash_next/mtp_adaptive.py)
  (2026-11-26; vLLM's scheduler and the V2 model runner's CUDA graphs): the optional adaptive MTP depth
  (`QWEN38_MTP_ADAPTIVE`, `BLOCK_SIZE`, `MTP_DEPTH` up to 7 in the serve script; off), see
  [BF16 decode requests and the adaptive MTP depth](changelog.md#bf16-decode-requests-and-the-adaptive-mtp-depth-2026-11-26);
  since 2026-11-30 the drafter drafts only the chosen number of tokens (the V2 model runner and the speculator's
  decode loop, with a CUDA graph for each number; `QWEN38_MTP_ADAPTIVE_DRAFT_ALL=1` drafts all as before), see
  [Decode-only `torch.compile`, skipped CPU experts and the adaptive MTP depth](changelog.md#decode-only-torchcompile-skipped-cpu-experts-and-the-adaptive-mtp-depth-2026-11-30).
- Tools: [`test_server.sh`](test_server.sh) starts a test server as in the compose file with another image or
  settings (and optionally extra volumes, capabilities and memory limit), [`kernel_bench/`](kernel_bench/README.md) has microbenchmarks of the RTX 3090's kernels, and
  [`isolate_cpus.py`](../agx_ai/vllm/flash_next/isolate_cpus.py) is a prototype (for review, not installed) that reserves the pool's cores
  during requests from the host.

The Python modules and scripts are in [`../agx_ai/vllm/flash_next`](../agx_ai/vllm/flash_next) (linted with the
repository; `uv sync --extra vllm` installs vLLM and Triton for them). Until 2026-11-29, the patches were split by
feature (`cpu-moe.patch`, `rvii-moe.patch`, `cpu-moe-opt.patch`, `rvii-prefill.patch`, `expert-store-hugetlb.patch`
and `mtp-adaptive.patch` with all of their code); the dated sections of [`changelog.md`](changelog.md) refer to those.

The CPU vision tower takes 1.7 GiB of RAM, and a video up to ~1.5 GiB more while it is encoded, so the container
needs a few GiB more than the expert arena (see the `mem_limit` in [`docker-compose.yml`](docker-compose.yml)). transformers logs once at startup that
`video_max_pixels` "is not a valid argument for this processor and will be ignored"; the patch removes it before the
processor calls, and the budget is applied (see the measurements in [`changelog.md`](changelog.md)).

## Checkpoint with int8 dense layers (2026-10-26)

[`docker-compose.yml`](docker-compose.yml) uses the checkpoint with the Gated DeltaNet and attention projections in
int8 instead of BF16 (round-to-nearest, group size 128, Marlin kernels; -2.6 GiB of VRAM and less to read per decode
step), built in 30 s by [`../vllm-rtx3070/quantize_flash_next_dense.py`](../vllm-rtx3070/quantize_flash_next_dense.py)
as a "view": a directory with one new 2.6 GB shard of the quantized tensors, symbolic links to the original shards
and the other files, and an index and a config for the quantized layers. The runtime's loader honors the index at
the tensor level, so it skips the BF16 originals that are still in the original shards. The shared experts (which
the runtime fuses into the MoE) and the lm_head (created without a quantization config) stay in BF16:

```sh
docker run --rm --memory 40g -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub:ro -v ~/.cache/vllm-models:/out \
    -v "$PWD/../vllm-rtx3070":/src:ro --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm:v0.34 \
    /src/quantize_flash_next_dense.py --out /out/Qwen3.8-Flash-Next-W4A16-FP8PLE-dense8-view --bits 8 \
    --lm-head-bits 16 --separate-shard --keep-shared-experts
```

The view's links point to the Hugging Face cache as `/root/.cache/huggingface/hub`, which the compose file mounts
at the same path.

## Offline benchmark of the CPU expert kernel

[`cpu_moe_bench`](cpu_moe_bench) builds the image's `cpu_moe.cpp` into a standalone program (with a stub of the
torch and pybind11 headers) and runs its decode path on 7.7 GB of synthetic int4 experts with decode-like routing
(4 tokens with MTP 3, ~24 cold experts per layer, 48 layers), with the runtime's thread pool. It reproduced the
server's CPU time per decode step within ~7 % (55 vs 59 ms with 16 threads, 66 vs 66 ms with 8), and takes seconds instead of a 5-min server start per variant.
[`cpu_moe_bench/run.sh`](cpu_moe_bench/run.sh) measures the RAM read bandwidth (`bw.cpp`) and then each kernel mode
with 8, 16 and 24 threads, e.g. after a change of the RAM settings (stop the server first):

```sh
cpu_moe_bench/run.sh
```

On 2026-10-26 (DDR4-2666 in 4 channels; RAM read bandwidth 28 GB/s with 1 thread, 71-72 GB/s with 8-16 threads),
ms per decode step (lower is better) and the GB/s of expert weights read:

| Kernel | 8 threads | 16 threads | 24 threads | Relative error |
|---|---|---|---|---|
| FP32, the runtime's kernel | 70.5 (39.7 GB/s) | 56.5 (49.6 GB/s) | 56.0 (50.1 GB/s) | 7e-8 |
| FP32 with `cpu-moe.patch` (less per-layer overhead) | 69.6 (40.3 GB/s) | 55.3 (50.7 GB/s) | 54.4 (51.5 GB/s) | 7e-8 |
| INT16 activations | 55.0 (51.0 GB/s) | 48.8 (57.4 GB/s) | 50.4 (55.6 GB/s) | 6e-5 |
| INT8 activations (groups of 32) | 47.9 (58.5 GB/s) | 46.9 (59.8 GB/s) | 49.2 (57.0 GB/s) | 1.2e-2 |

The same with the experts in the L3 cache (1 thread, 1 token): FP32 11.0, INT16 14.3, INT8 25.8 GB/s, i.e. the
compute limit of one Zen 2 core. Not faster: splitting each expert into 2 or 5 column slices for a better load
balance (10-40 % slower in all modes, also in the server), int8 groups of 64 or 128 instead of 32 (as fast, error
1.4e-2 and 1.6e-2), a prefetch distance of 16 instead of 6 rows (in the server). With faster RAM, the INT8 kernel
should scale furthest: with 8 threads it is at 82 % of the measured bandwidth, and it is far from its compute limit.


Since 2026-11-24 (see [CPU kernel and prefetch](changelog.md#cpu-kernel-and-prefetch-2026-11-24)), the benchmark can also replay
the server's real routing. Record a decode trace with the server (`QWEN38_DECODE_TRACE=/path/trace.bin` in the
environment and the directory mounted; 184 bytes per layer request, ~55 MB for the chat, depth and edit tests), then:

```sh
# time per step, tokens per expert, reuse (the analysis scripts are in ../agx_ai/vllm/flash_next/cpu_moe_bench):
python3 ../agx_ai/vllm/flash_next/cpu_moe_bench/analyze_trace.py trace.bin --skip-out skip.bin
# the kernel of the image with its headers (as in run.sh) and its decode path on the real routing of 24 layers
# (31 GB of RAM):
g++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mtune=znver2 -pthread -DPF_ROWS=6 -Icpu_moe_bench/stub \
  -DKERNEL='"/path/cpu_moe.cpp"' cpu_moe_bench/bench.cpp -o bench
QWEN38_CPU_EXPERTS_INT8=1 QWEN38_CPU_EXPERTS_PREFETCH=1 BENCH_E=512 BENCH_L=24 BENCH_SKIP=skip.bin \
  BENCH_REPLAY=trace.bin ./bench 1,5,9,13,17,21,25,29 4 7 1500
```

The replay spins out the traced GPU time between the layers, so that the prefetch has the same idle time as in the
server. Per layer, it measured ~12 % less CPU time than the server (24 layers: 14.1 ms; the server's 48: 32.0 ms), as
the server's pool shares the CCXs with the serving processes; the differences between kernel versions carried over.
