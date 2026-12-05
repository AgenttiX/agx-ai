# vLLM on the ThinkPad L14 Gen 5 (Meteor Lake iGPU)

vLLM configurations for Gemma 4 E4B, E2B and 26B-A4B QAT and Qwen3.6-35B-A3B on the Intel Meteor Lake iGPU
(Xe-LPG, no XMX) of the ThinkPad L14 Gen 5: [`docker-compose.yml`](docker-compose.yml) with
[`config-gemma-4-e4b-qat.yaml`](config-gemma-4-e4b-qat.yaml) (the default),
[`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml),
[`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml) or
[`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml), selected with its volume line. The image is
[`../vllm-intel`](../vllm-intel/README.md)'s: vLLM's XPU image (no CUDA) with the patches of the generic image and
OpenCL C kernels written for this GPU (int4 linear layers and MoE experts with DP4A, attention over the int8 KV cache,
the Gated DeltaNet recurrence). The benchmark results of this computer are saved with the hostname `agx-l14-kubuntu`.

The same port as [`../llama-cpp-l14`](../llama-cpp-l14/README.md) and OpenVINO Model Server (9931): only one of them
fits in the 32 GB of RAM at a time. **vLLM is now the fastest of the three on this laptop for all four models**, with
the models' full contexts (Qwen3.6: 65536 tokens) and images, video and audio for Gemma 4:

- **E4B:** generation 1.6 times as fast as llama.cpp (Vulkan) and about as fast as OpenVINO on the iGPU, prompts
  about as fast as llama.cpp and ~2 times as fast as OpenVINO.
- **26B-A4B:** generation 1.4 times as fast as llama.cpp and OpenVINO (CPU), prompts 2.3 times as fast as llama.cpp
  and 8 times as fast as OpenVINO.
- **Qwen3.6-35B-A3B:** generation ~10 % slower than OpenVINO on the CPU, but prompts 12 times as fast (the iGPU
  version of OpenVINO does not fit).

It starts in 1-4 minutes (the first start also compiles the kernels), and the larger models leave little RAM for the
desktop.

## Summary (2026-12-05)

vLLM v0.34.0 with [`../vllm/vllm.patch`](../vllm/vllm.patch) and
[`../vllm-intel/vllm-intel.patch`](../vllm-intel/vllm-intel.patch), int8 KV cache, eager mode (no XPU graphs on this
GPU), no speculative decoding. tg = generation, pp = prompt processing; "chat" = the chat test of
[`bench_http.py`](../agx_ai/benchmark/README.md). All measured with a desktop session, a browser and Zoom running,
the CPU at 92-99 °C (the iGPU shares its power and thermal budget). The container's memory (`docker stats`) includes
page cache, so the RAM left available on the system is the better measure; it depends on the other programs.

| Model | Context | RAM: left available (min) / container (peak) | tg: chat / at 6.4k / at 32k | pp: 8k / at 32k / full context | Notes |
|---|---|---|---|---|---|
| Gemma 4 E4B QAT W4A16, int8 embeddings, int4 lm_head (the default) | 131072 (the model's maximum) | 11.4 GB / 16.0 GiB at 129.5k tokens | **12.3 / 11.9 / 11.0** t/s (256 tokens: 13.4) | **264 / 210 / 108** t/s | Images (1280x960: 3.0 s), video and audio. **Faster than llama.cpp** (Vulkan, 50000 tokens: chat 7.9, pp 275-288 t/s at 3.5k) and as fast as OpenVINO (iGPU: 13.5-14.4 t/s, chat 12.9, pp 149 t/s at 4.1k, 30k tokens tested) |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head | 131072 (the model's maximum) | 12.5 GB / 20.5 GiB at 129.5k tokens (123 t/s) | **18.0 / 17.6 / 16.1** t/s (256 tokens: 19.6; 22.9 on a quiet machine) | **510 / 333 / 123-135** t/s | Images (1280x960: 2.2 s), video and audio |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head | 131072 (the model's maximum) | 2.5 GB / 24 GiB (the limit) at 129.5k tokens with 1 GB more KV cache than now | **11.7 / 11.4 / 10.3** t/s (256 tokens: 12.7) | **294 / 212 / 92** t/s | Images (1280x960: 5.9 s, 2.2 s when cached) and video; no audio (the model has no audio tower). Needs ~22 GB: close other large programs. **Faster than llama.cpp** (50000 tokens: chat 8.1-8.9 t/s, pp 125-129 t/s at 3.5k) and OpenVINO (CPU: 8.3-8.6 t/s, pp 35 t/s at 3.7k) |
| Qwen3.6-35B-A3B int4 (group size 32), int4 embedding and lm_head, text only | 65536 | 3.5 GB / 23.3 GiB at 64k tokens | **8.7 / 8.4 / 8.1** t/s (256 tokens: 10.2) | **357 / 240 / 168** t/s | Needs ~23 GB: close other large programs. OpenVINO (CPU) generates ~10 % faster (9.4-9.8 t/s) but processes prompts at 28 t/s (3.7k) |

## Hardware and software

- Lenovo ThinkPad L14 Gen 5 (Intel), Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.0.0, Docker.
- CPU: Intel Core Ultra 5 125U (Meteor Lake-U: 2 P-cores, 8 E-cores, 2 LP E-cores, 14 threads).
- RAM: 32 GB (2 x 16 GB DDR5-5600 SO-DIMM), shared with the iGPU; Level Zero offers 28.56 GiB of it to the GPU.
- GPU: the integrated Intel Graphics (Meteor Lake, Xe-LPG, PCI ID 8086:7d45), 4 Xe cores (64 vector engines), up to
  1850 MHz, i915 driver. No XMX matrix engines: DP4A (int8 dot products) and FP16/FP32 FMAs. 64 KiB of shared local
  memory per work-group, subgroups of 16 (or 8) lanes. No VRAM: it allocates from the system RAM.
- NPU: Intel AI Boost (NPU 3720), not used by vLLM (see [`../openvino-l14`](../openvino-l14/README.md)).

## Checkpoints

The Gemma 4 checkpoints are those of [`../vllm-t550`](../vllm-t550/README.md#checkpoint): the QAT models repacked
bit-exactly to compressed-tensors int4 (group size 32) with quantized embeddings and lm_head by
[`quantize_gemma4_ct_embedding.py`](../agx_ai/vllm/quantize_gemma4_ct_embedding.py), and the 26B-A4B from Google's
q4_0 GGUF. They are in `~/.cache/vllm-models` (mounted at `/models`). Qwen3.6-35B-A3B was quantized from the BF16
checkpoint on the CPU by [`quantize_qwen35_moe_dp4a.py`](../agx_ai/vllm/quantize_qwen35_moe_dp4a.py) (the format of
[`../vllm-t480`](../vllm-t480/README.md#checkpoint-2), 26 shards, 19.5 GiB), from the root of the repository:

```sh
docker run -d --name q36quant --memory 12g --cpus 6 -v ~/.cache/vllm-models:/models \
  -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v $PWD:/work:ro -w /work -e PYTHONPATH=/work \
  --entrypoint nice ghcr.io/agenttix/agx-ai/vllm-intel:latest -n 10 python -m agx_ai.vllm.quantize_qwen35_moe_dp4a \
  Qwen/Qwen3.6-35B-A3B /models/Qwen3.6-35B-A3B-int4-g32 --device cpu
```

## Kernels for the iGPU (2026-12-03 to 2026-12-05)

vLLM's XPU kernels assume XMX (Arc and Xe2+ GPUs): on this iGPU, oneDNN's int4 GEMM read the weights at 14-51 GB/s,
the MoE kernels of vllm-xpu-kernels do not run at all, and Triton's `tl.dot` (attention, MoE, FLA's Gated DeltaNet)
compiles to slow FMA loops. [`../vllm-intel`](../vllm-intel/README.md) replaces them with OpenCL C kernels launched
on PyTorch's XPU queue; see its README for the design and the kernel measurements. The code of
[`../vllm-t550/igpu`](../vllm-t550/README.md#the-intel-igpu-not-used) (OpenCL through PyOpenCL with copies between
the APIs) was the starting point; launching on PyTorch's own SYCL queue avoids the copies and host waits.

### Images, video and audio

Gemma 4 marks image and video tokens as bidirectional ranges (`mm_prefix_range`), which the attention kernel did
not support at first: requests with images fell back to Triton's kernel for all their steps. With the ranges in
`attn.cl` (2026-12-05, compared with a PyTorch reference in `test_attn.py`), E2B's 1280x960 image took 2.2-2.3 s
instead of 2.5-2.6 s; generation after an image was the same (18.9-19.4 t/s) either way. Most of the image time is
the vision tower.

| Model | Image (1280x960 / small, cached) | Audio (3 beeps, 130 tokens) | Video (16 frames, 1178 tokens) |
|---|---|---|---|
| E2B | 2.2 s / 2.3 s, correct | 2.3 s, "speech, one sound" (wrong) | 12.6 s, "moving or changing position" (vague) |
| E4B | 3.0 s / 3.4 s, correct | 3.5 s, "music, one sound" (wrong) | 10.9 s, "does not move" (wrong) |
| 26B-A4B | 5.9 s / 2.2 s, correct | not supported | 19.1 s, "moving across ... diagonally" (it moves to the right) |

The audio test is synthetic (three beeps); there is no speech synthesis on this computer to test speech.

### Launch overhead and Level Zero

See [`../vllm-intel`](../vllm-intel/README.md#level-zero-and-launch-overhead): batched command lists (E2B 22.9 vs. 14.5
t/s with immediate ones), no XPU graphs on Meteor Lake, `torch.compile` slower (18.6 vs. 22.9 t/s), and a host wait
every 64 kernels in prefill steps, without which long prompts hung the engine at random (40k, 60k and 125k-token
prompts of E2B pass with it at 305, 240 and 135 t/s; decode unchanged: 19.8-20.2 vs. 19.7-19.9 t/s without waits).

### MTP

Gemma 4's MTP drafters hung the engine at the second request with batched command lists. With immediate command
lists, E2B with MTP 2 generated 17.5 t/s, slower than 22.9 t/s with batched command lists without MTP. The
configurations do not use MTP.

### Fast prefill of the KV-shared layers

`kv-sharing-fast-prefill` (2.4-2.9 times as fast prompts for E2B on the T550) gave garbled text on XPU. Not used.

## Context and memory

The KV cache is int8 per token and head (half of FP16) and set explicitly (`kv-cache-memory-bytes`), to the model's
full context with a margin of ~5-10 %:

| Model | KV cache | Tokens | Notes |
|---|---|---|---|
| E2B | 0.55 GB | 151909 | 1 GB: 276259 tokens |
| E4B | 1.4 GB | 140632 | 2.1 GB: 210975 tokens |
| 26B-A4B | 2.2 GB | 144830 | 3.2 GB: 210687 tokens; with it, the container reached its 24 GiB limit during a 129.5k-token prompt and only 2.5 GB of RAM was left |
| Qwen3.6-35B-A3B | 0.85 GB | 71153 at 65536 | Only its 10 full-attention layers have a KV cache, but the 18.2 GiB of weights leave ~3.5 GB of RAM |

`gpu-memory-utilization` only gates the startup with `kv-cache-memory-bytes` set: vLLM checks that this fraction of
the 28.56 GiB is free. With 0.8, the 26B-A4B did not start with a browser and Zoom open (20.6 GiB free); the
configurations use just enough for the weights (26B-A4B 0.55, Qwen3.6 0.68).

## Quality

[`quality_http.py`](../agx_ai/benchmark/README.md) retrieval at 8k and 32k tokens (44 questions each, the top 20
log-probabilities of every answer token), compared with an FP16 KV cache on the same image (2026-12-05):

| Run | Retrieval | Answers identical | Mean KLD | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|
| E2B, FP16 KV (reference) | 75/88 | | | | |
| E2B, FP16 KV, `max-num-batched-tokens: 1024` (noise floor) | 75/88 | 88/88 | 0 | 0 | 0 of 600 |
| **E2B, int8 KV** | 76/88 | 87/88 | 0.00045 | 0.016 | 1 of 595 |
| 26B-A4B, FP16 KV (reference; `max-model-len: 49152`) | 72/88 | | | | |
| **26B-A4B, int8 KV** | 72/88 | 85/88 | 0.0032 | 0.081 | 3 of 597 |

The kernels are deterministic: another prefill chunk gave bit-identical logits, so the noise floor is zero and the
int8 cache's small loss is measurable (it also quantizes Q to int8 for DP4A, ~0.6 % relative error per score; see
[`attn.cl`](../vllm-intel/kernels/attn.cl)). The retrieval is the same, and the int8 cache halves the KV memory,
which is what lets the full contexts fit, and is faster at long contexts (26B-A4B's 32k questions: 231 vs. 312 s), so
the configurations keep it. A quality check of Qwen3.6 was not done (its 10 full-attention layers use the same
kernel).

## Not tried

- Gemma 4 12B and 31B (dense; ~2-4 t/s expected from the memory bandwidth).
- The NPU together with vLLM (OpenVINO only, see [`../openvino-l14`](../openvino-l14/README.md)).
- Qwen3.6's vision tower (`language-model-only`: no RAM left for it) and MTP.
- Several requests at once (`max-num-seqs: 1`; the KV cache holds one full-length request).

## Commands

```sh
# Start (stop llama.cpp or OpenVINO Model Server first)
docker compose -f ../llama-cpp-l14/docker-compose.yml stop
docker compose up -d
# Benchmark (from the root of the repository)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests generation prompt chat depth image --depth 6400 32000 --prompt-tokens 8192 --repeat 2 \
  --server-config vllm-l14/config-gemma-4-e4b-qat.yaml --label "..."
```
