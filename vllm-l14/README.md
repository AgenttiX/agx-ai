# vLLM on the ThinkPad L14 Gen 5 (Meteor Lake iGPU)

vLLM configurations for Gemma 4 E4B, E2B and 26B-A4B QAT, Qwen3.6-35B-A3B and Qwen4-35B-A3B on the Intel Meteor Lake iGPU
(Xe-LPG, no XMX) of the ThinkPad L14 Gen 5: [`docker-compose.yml`](docker-compose.yml) with
[`config-gemma-4-e4b-qat.yaml`](config-gemma-4-e4b-qat.yaml),
[`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml),
[`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml) or
[`config-qwen3.6-35b-a3b.yaml`](config-qwen3.6-35b-a3b.yaml), or, with the image's qwen4 tag,
[`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml) (text),
[`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml) (text, 262144 tokens),
[`config-qwen4-35b-a3b-vision.yaml`](config-qwen4-35b-a3b-vision.yaml) (images and video) or
[`config-qwen4-35b-a3b-512k.yaml`](config-qwen4-35b-a3b-512k.yaml) (**the default**: 524288 tokens, images and
video) or [`config-qwen4-35b-a3b-1m.yaml`](config-qwen4-35b-a3b-1m.yaml) (the model's 1048576 tokens, images and
video), selected with its volume line and the image tag. The image is
[`../vllm-intel`](../vllm-intel/README.md)'s: vLLM's XPU image (no CUDA) with the patches of the generic image and
OpenCL C kernels written for this GPU (int4 linear layers and MoE experts with DP4A, attention over the int8 KV cache,
the Gated DeltaNet recurrence). The benchmark results of this computer are saved with the hostname `agx-l14-kubuntu`.

The same port as [`../llama-cpp-l14`](../llama-cpp-l14/README.md) and OpenVINO Model Server on the iGPU (9931): only one of them
fits in the 32 GB of RAM at a time. **vLLM is the fastest of the three on this laptop for the Gemma 4 models and
Qwen3.6**, with the models' full contexts (Qwen3.6: 65536 tokens) and images, video and audio for Gemma 4. llama.cpp
and OpenVINO were measured with the i915 driver and not again with xe, which made vLLM's generation 1.3-1.6 times as
fast ([below](#the-other-models-with-the-xe-driver)) and may speed them up too:

- **E4B:** chat 2 times as fast as llama.cpp (Vulkan) and 1.25 times as fast as OpenVINO on the iGPU; prompts ~20 %
  slower than llama.cpp and 1.5 times as fast as OpenVINO.
- **26B-A4B:** chat 1.7-1.8 times as fast as llama.cpp and OpenVINO (CPU), prompts 1.9 times as fast as llama.cpp
  and 7 times as fast as OpenVINO.
- **Qwen3.6-35B-A3B:** chat 1.5 times as fast as OpenVINO on the CPU, and prompts 11 times as fast (the iGPU version
  of OpenVINO does not fit).

It starts in 1-4 minutes (the first start also compiles the kernels), and the larger models leave little RAM for the
desktop.

## Summary (2026-12-11)

vLLM v0.35.0 with [`../vllm/v0.35.patch`](../vllm/v0.35.patch) and
[`../vllm-intel/vllm-intel.patch`](../vllm-intel/vllm-intel.patch) (Qwen4: the qwen4 tag, the vLLM nightly of
2026-12-10 with [`vllm-intel-qwen4.patch`](../vllm-intel/vllm-intel-qwen4.patch) and a BF16 KV cache), int8 KV cache,
eager mode (no XPU graphs on this GPU), no speculative decoding (Qwen4: MTP with 2 drafted tokens), the xe driver.
tg = generation, pp = prompt processing; "chat" = the chat test of [`bench_http.py`](../agx_ai/benchmark/README.md).
Measured on 2026-12-10 and 2026-12-11 under sustained load, with the CPU at ~95 °C (the iGPU shares its power and
thermal budget). The RAM is the least left available on the system in any of the runs, including a prompt of the full
context; it depends on the other programs. The xe driver does not count the GPU's memory in the container.

| Model | Context | RAM left available (min) | tg: chat / at 6.4k / at 32k | pp: 8k / at 32k / full context | Notes |
|---|---|---|---|---|---|
| Gemma 4 E4B QAT W4A16, int8 embeddings, int4 lm_head (the default) | 131072 (the model's maximum) | 11.2 GB | **16.2 / 15.7 / 15.4** t/s (256 tokens: 20.4) | **227 / 170 / 102** t/s | Images (1280x960: 3.6 s), video and audio. **Generates faster than llama.cpp** (Vulkan, i915, 50000 tokens: chat 7.9, pp 275-288 t/s at 3.5k) and OpenVINO (iGPU, i915: 13.5-14.4 t/s, chat 12.9, pp 149 t/s at 4.1k, 30k tokens tested) |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head | 131072 (the model's maximum) | 14.4 GB | **23.7 / 22.8 / 22.0** t/s (256 tokens: 30.1) | **464 / 275 / 131** t/s | Images (1280x960: 2.5 s), video and audio |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head | 131072 (the model's maximum) | 3.9 GB | **15.0 / 14.5 / 13.8** t/s (256 tokens: 16.9) | **244 / 180 / 88** t/s | Images (1280x960: 5.4 s) and video; no audio (the model has no audio tower). Needs ~22 GB: close other large programs. **Faster than llama.cpp** (i915, 50000 tokens: chat 8.1-8.9 t/s, pp 125-129 t/s at 3.5k) and OpenVINO (CPU: 8.3-8.6 t/s, pp 35 t/s at 3.7k) |
| Qwen3.6-35B-A3B int4 (group size 32), int4 embedding and lm_head, text only | 65536 | 5.4 GB | **14.6 / 14.2 / 12.8** t/s (256 tokens: 15.3) | **311-326 / 213 / 151** t/s | Needs ~23 GB: close other large programs. **Faster than OpenVINO** (CPU: 9.4-9.8 t/s, pp 28 t/s at 3.7k) |
| Qwen4-35B-A3B W4A16 (GPTQ int4), int4 lm_head and MTP experts, MTP with 2 drafted tokens, the 39 GiB PLE table read from the SSD with direct I/O, BF16 KV cache, text only (the qwen4 tag) | 16384 | 3.8 GB | **22.0 / 20.8** t/s / - (edits 27.7) | 6.4k: 257, 14.8k: 258 t/s | Needs ~24 GB: close other large programs. Measured idle with thinkfan, 2176-token chunks and the sampler without the sort (2026-12-16, [below](#a-sampler-without-the-sort-2026-12-16); 17.4 / 17.0, edits 22.5 on 2026-12-11). Without MTP (the image of 2026-12-10): chat 11.3, at 6.4k 10.0, edits 10.8 t/s. An FP8 KV cache holds 28.9k tokens without MTP but is slower. Not tested with llama.cpp or OpenVINO on this laptop |
| The same with the experts on the SSD and a 6 GiB cache of them ([`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml), [below](#experts-on-the-ssd-2026-12-11)) | 16384 | ~11 GB | **15.9 / 15.6** t/s / - (edits 19.0) | 6.4k: 241, 14.8k: 247 t/s | For using the laptop for other things at the same time: ~7 GB more RAM left. Measured idle with thinkfan (2026-12-16); a 4 GiB cache leaves ~3 GB more RAM but is 20-25 % slower ([below](#cache-size-2026-12-14)). Prompts are 4-12 % slower than in RAM ([below](#prompt-chunks-of-two-blocks-2026-12-16)) |
| The same with images and video ([`config-qwen4-35b-a3b-vision.yaml`](config-qwen4-35b-a3b-vision.yaml)) | 16384 | 3.0 GB | **22.1 / 20.9** t/s / - (edits 27.6) | 6.4k: 257, 14.8k: 259 t/s | As fast as text only. A 1280x960 image in 9.0 s, a 4-s video (64 frames) in ~6 s. Measured idle with thinkfan (2026-12-16, [below](#prompt-chunks-of-two-blocks-2026-12-16)); 17.0 / 16.3 and 193 t/s on 2026-12-11 |
| **Qwen4-35B-A3B with 262144 tokens**: the same with an NVFP4 KV cache (`qsa.cl`), the Gated DeltaNet state in FP16 and the experts on the SSD with a 14 GiB cache of them ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml), [below](#nvfp4-kv-cache-2026-12-20)) | 262144 (KV cache 305661 tokens) | 2.2-3.5 GB | **21.6-21.9 / 19.8-20.6 / 19.7** t/s / - (edits 26.9-27.2) | 6.4k: 246, 14.8k: 261, at 32k: 237, at 100k: 238, 260644 tokens: 221 t/s | For long contexts: 2-9 % slower in generation than the 16384-token configs, with about as much RAM left (measured with the desktop and the Claude app open, 2026-12-20; the 16384-token config: chat 23.6, 6.4k 21.0, edits 29.5 t/s, 2.6 GB). Retrieval at 8-100k 120/132 as with BF16 K/V, mean KLD 0.042 against a noise floor of 0.028; 20/22 at 250k tokens. With the FP8 cache before it (3.62 GB, 13 GiB of experts): chat 20.5-20.6, 6.4k 18.7-19.8, edits 26.3-26.6 t/s |
| **Qwen4-35B-A3B with 524288 tokens, images and video (the default)**: the 262k config with a 4.25 GB NVFP4 KV cache, the vision tower and an 11 GiB cache of the experts ([`config-qwen4-35b-a3b-512k.yaml`](config-qwen4-35b-a3b-512k.yaml), [below](#524288-tokens-with-images-and-video-2026-12-21)) | 524288 (KV cache 571157 tokens) | 3.5-3.8 GB | **20.1 / 18.9 / 18.9** t/s, at 100k: 18.9 (edits 25.8) | 14.8k: 255, 6.4k: 246, at 32k: 240, at 100k: 231, 515713 tokens: ~192 t/s | A 1280x960 image in 10 s, a 4-s video in 36 s (5080 tokens). Retrieval at 515713 tokens 19/22 (16/16 single, 3/6 two-step; the 262k config at 250k: 20/22). 5-8 % slower in generation than the 262k config (3 GiB fewer experts in RAM). Measured with the desktop and the Claude app open (2026-12-21) |
| Qwen4-35B-A3B with its **1048576 tokens**, images and video: the same with an 8.0 GB KV cache and 8 GiB of experts ([`config-qwen4-35b-a3b-1m.yaml`](config-qwen4-35b-a3b-1m.yaml), [below](#1048576-tokens-2026-12-21)) | 1048576 (KV cache 1104589 tokens) | 2.7-3.4 GB | **16.8 / 16.0** t/s / - (edits 21.5) | 14.8k: 250, 6.4k: 243 t/s | Needs an image with the fix for buffers over 4 GiB (2026-12-21). Retrieval at 1040719 tokens: 16/16 single lookups (two-step: no answer within 24 tokens); the whole prompt in ~6560 s (~159 t/s). 16-17 % slower in generation than the 512k config (3 GiB fewer experts in RAM). Measured with the desktop and the Claude app open (2026-12-21) |

## Hardware and software

- Lenovo ThinkPad L14 Gen 5 (Intel), Ubuntu 26.04.1 LTS (Kubuntu), kernel 7.0.0, Docker.
- CPU: Intel Core Ultra 5 125U (Meteor Lake-U: 2 P-cores, 8 E-cores, 2 LP E-cores, 14 threads).
- RAM: 32 GB (2 x 16 GB DDR5-5600 SO-DIMM), shared with the iGPU; Level Zero offers 28.56 GiB of it to the GPU.
- GPU: the integrated Intel Graphics (Meteor Lake, Xe-LPG, PCI ID 8086:7d45), 4 Xe cores (64 vector engines), up to
  1850 MHz. Driver: i915 until 2026-12-09, xe since 2026-12-10 ([below](#the-xe-driver-and-mtp-2026-12-10)). No XMX matrix engines: DP4A (int8 dot products) and FP16/FP32 FMAs. 64 KiB of shared local
  memory per work-group, subgroups of 16 (or 8) lanes. No VRAM: it allocates from the system RAM.
- NPU: Intel AI Boost (NPU 3720), not used by vLLM (see [`../openvino-l14`](../openvino-l14/README.md)).

## Checkpoints

The Gemma 4 checkpoints are those of [`../vllm-t550`](../vllm-t550/README.md#checkpoint): the QAT models repacked
bit-exactly to compressed-tensors int4 (group size 32) with quantized embeddings and lm_head by
[`quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py), and the 26B-A4B from Google's
q4_0 GGUF. They are in `~/.cache/vllm-models` (mounted at `/models`). Qwen3.6-35B-A3B was quantized from the BF16
checkpoint on the CPU by [`quantize/qwen35_moe_dp4a.py`](../agx_ai/vllm/quantize/qwen35_moe_dp4a.py) (the format of
[`../vllm-t480`](../vllm-t480/README.md#checkpoint-2), 26 shards, 19.5 GiB), from the root of the repository:

```sh
docker run -d --name q36quant --memory 12g --cpus 6 -v ~/.cache/vllm-models:/models \
  -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v $PWD:/work:ro -w /work -e PYTHONPATH=/work \
  --entrypoint nice ghcr.io/agenttix/agx-ai/vllm-intel:latest -n 10 python -m agx_ai.vllm.quantize.qwen35_moe_dp4a \
  Qwen/Qwen3.6-35B-A3B /models/Qwen3.6-35B-A3B-int4-g32 --device cpu
```

Qwen4-35B-A3B is processreap/Qwen4-35B-A3B-W4A16 (GPTQ int4) with its MTP drafter's experts and the lm_head quantized
to int4 by [`quantize/qwen4_mtp_experts.py`](../agx_ai/vllm/quantize/qwen4_mtp_experts.py): a directory of links to
the shards in the Hugging Face cache (mounted at the same path in the container) with the PLE table's shard linked as
`ple-table.safetensors`, which the model reads from the SSD instead of loading. `--mtp-from` takes Qwen's updated MTP
head of 2026-12-07 (the files to download are in
[`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md#checkpoint)):

```sh
docker run --rm --memory 12g --user 1000:1000 -v ~/.cache:/home/mika/.cache \
  -e HF_HUB_CACHE=/home/mika/.cache/huggingface/hub -v $PWD:/work -w /work --entrypoint python3 \
  ghcr.io/agenttix/agx-ai/vllm-intel:qwen4 -m agx_ai.vllm.quantize.qwen4_mtp_experts --verify --lm-head-int4 \
  --mtp-from Qwen/Qwen4-35B-A3B --ple-file processreap/Qwen4-35B-A3B-W4A16 \
  /home/mika/.cache/vllm-models/Qwen4-35B-A3B-W4A16-mtp1207-int4-lmh4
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
configurations do not use MTP. Qwen4's MTP hung for a reason that may apply here too
([a second queue](#the-gpu-hangs-a-second-queue)); not tested.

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
| Qwen3.6-35B-A3B | 0.85 GB | 71153 at 65536 | Only its 10 full-attention layers have a KV cache, but the 18.2 GiB of weights leave ~5 GB of RAM |

`gpu-memory-utilization` only gates the startup with `kv-cache-memory-bytes` set: vLLM checks that this fraction of
the 28.56 GiB is free. It is 0.05 in all the configurations, as the xe driver's pool of freed memory counts as used
([below](#memory-with-the-xe-driver)), so the check no longer protects anything: watch the available RAM instead.

## Qwen4-35B-A3B (2026-12-06 to 2026-12-07)

Qwen4-35B-A3B has 40 layers (30 Gated DeltaNet, 10 QSA sparse attention with an indexer), 256 experts with 8
active, 4 hyper-connections, an MTP head and a PLE n-gram embedding table of 39 GiB (BF16). vLLM has it
only since 2026-12-04, after the branch of v0.35.0, so it runs in the image's qwen4 tag ([`../vllm-intel`](../vllm-intel/README.md#the-qwen4-tag)): vLLM's ROCm
implementation of the model on XPU, with the PLE table memory-mapped from the SSD instead of 41 GB of pinned RAM and
new OpenCL C kernels where Triton's were unusable on this GPU:

| Step | Generation (256 tokens) | Chat | Prompt, 14.8k tokens |
|---|---|---|---|
| `qsa.cl` for the QSA attention (Triton's: ~6400 ms per layer for 2048 rows, `qsa.cl` 77 ms), `dense.cl` for the BF16 linear layers when decoding (oneDNN: ~4.5 GB/s) | 8.4 t/s | 6.7 t/s | 78.7 t/s |
| + `gdn.cl` for the BF16 Gated DeltaNet layers (FLA's Triton kernels before) | 10.1 t/s | | 199.6 t/s |
| + the memory savings below (the final configuration) | 10.6 t/s | 8.3 t/s | 199.9 t/s |

The final text configuration ([`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml)): chat 8.3 t/s (7.6-9.0),
generation after a 6.4k-token code context 7.3 t/s (prompt 163 t/s), edits 6.8 t/s, prompts of 4096 tokens 243 t/s.
The T550's ([`../vllm-t550`](../vllm-t550/README.md)) CPU experts and 4 GB dGPU generate faster (chat 14.5 t/s).

MTP was not used then; it is since 2026-12-10 ([below](#the-xe-driver-and-mtp-2026-12-10)).

### Images and video

With the vision tower ([`config-qwen4-35b-a3b-vision.yaml`](config-qwen4-35b-a3b-vision.yaml); its attention needs
`mm-encoder-attn-backend: TORCH_SDPA`, as vLLM's flash attention for XPU needs Xe2/Xe3), a 1280x960 image took 9.2 s
(1003 prompt tokens) and a 4-s 640x360 video of a red square moving to the right (64 frames, 952 tokens) 8-10 s; both
were described correctly. Before the memory savings below, the vision tower's 0.85 GiB brought the container to its
27 GiB limit, and generation stalled at 0.1 t/s: Docker's memory limit counts page cache, and without free page
cache the PLE table was read from the SSD for every token. Since then it fits (the least RAM left available 2.5 GB,
no stalls), but generation is still slower than text only, so text only is the default:

| Configuration (2026-12-07) | Generation, 256 tokens | Chat | At 6.4k: prompt / generation | Edits | Prompt, 14.8k | Least RAM available |
|---|---|---|---|---|---|---|
| Text only | 10.6 t/s | 8.3 t/s | 163 / 7.3 t/s | 6.8 t/s | 199.9 t/s | 4.2 GB |
| Images and video | 9.4 t/s | 7.4 t/s | 144 / 5.4 t/s | 1.4 t/s | 198.4 t/s | 2.5 GB |

Since 2026-12-08, with the PLE rows read with direct I/O, images and video cost no speed (chat 9.2 t/s, edits 8.7
t/s; [below](#further-optimizations-of-qwen4-35b-a3b-2026-12-07-to-2026-12-08)); text only remains the default for
its 1.6 GB more of free RAM.

### The NPU

The NPU (NPU 3720) does not help: in [`npu_matmul_bench.py`](../agx_ai/openvino/npu_matmul_bench.py), its matrix
products reached 1-1.9 TFLOPS in FP16 and 0.6-2.3 TOPS with int4 weights, against 2.3-2.7 TOPS of the iGPU's DP4A,
and it shares the same memory bandwidth. Splitting the prefill between the two would add a round trip through
OpenVINO per layer and a second copy of the weights in the 32 GB, and the MoE's routing gives the experts dynamic
shapes, which the NPU compiles for fixed ones. Decoding is bound by memory bandwidth and kernel launches, not compute.

## Memory

(2026-12-07.) With Qwen4, the server's processes used ~4.7 GiB of anonymous memory besides the weights and the KV
cache (shared memory of the GPU allocations): the API server ~1.0 GiB (the imports of `vllm.config` ~0.55 GiB, the
Level Zero driver ~0.1 GiB, the multimodal processor ~0.1 GiB) and the engine core (which also runs the model)
3.5-3.7 GiB. Measured with a 14.8k-token prompt and 256 generated tokens, from `/proc/PID/smaps_rollup` and the
cgroup's `memory.stat`:

| Change | Engine core (anonymous) | Container (anonymous) | Generation | Prompt, 14.8k | Kept |
|---|---|---|---|---|---|
| Before | 3657 MiB | 4690 MiB | 10.1 t/s | 199.6 t/s | |
| `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_` | 3588 MiB | | 10.3 t/s | 197.2 t/s | no |
| PyTorch's SYCL kernels memory-mapped ([`sycl_image_cache.c`](../vllm-intel/sycl_image_cache.c)) | 1892 MiB (idle 1727) | 2926 MiB | 10.6 t/s | 197.1 t/s | yes |
| + `malloc_trim` every 30 s (`VLLM_XPU_MALLOC_TRIM_INTERVAL=30`) | 1776 MiB | 2810 MiB | 10.6 t/s | 198.2 t/s | yes |
| `max-num-batched-tokens: 1024` | | -182 MiB (shared) | 10.4 t/s | 191.8 t/s | no |

1.76 GiB of the engine core were the decompressed SYCL device images of `libtorch_xpu.so`, which the SYCL runtime
keeps for the life of the process. The preloaded library decompresses them once into the cache volume, keeps only the
SPIR-V that Meteor Lake runs (`SYCL_IMAGE_CACHE_DEVICE=generic_ir`; the driver rejected the AOT binaries of the other
Xe-LPG variants) and memory-maps the files, so their pages are reclaimable page cache (details in
[`../vllm-intel`](../vllm-intel/README.md#memory-the-sycl-device-images-2026-12-07)). The two settings are in
[`docker-compose.yml`](docker-compose.yml) and save ~1.9 GiB in total without changing the speed; since 2026-12-10, also
in the latest tag (Gemma 4 and Qwen3.6). The persistent
SYCL cache (`SYCL_CACHE_PERSISTENT`) did not save memory. Not pursued: the API server's ~0.2 GiB of the processor and
the driver (it runs no GPU work, but vLLM initializes the device there).

## Further optimizations of Qwen4-35B-A3B (2026-12-07 to 2026-12-08)

Implemented on 2026-12-07 without the server (the computer was in use) and measured on 2026-12-08. The benchmarks
need the other large programs closed: with the chat programs and the Claude desktop app open next to the server, the
system swapped, the engine core spent ~75 % of its time in the kernel, and generation fell to 1-3 t/s.

| Configuration (`bench_http.py`, 2026-12-08) | Generation, 256 tokens | Chat | At 6.4k: prompt / generation | Edits: prompt / generation | Prompt, 14.9k | Least RAM available | Container without page cache (peak) |
|---|---|---|---|---|---|---|---|
| Before (memory map, 2026-12-07) | 10.6 t/s | 8.3 t/s | 163 / 7.3 t/s | 160 / 6.8 t/s | 199.9 t/s | 4.2 GB | 24.0 GiB |
| Direct I/O + `VLLM_XPU_EMPTY_CACHE_AFTER_PREFILL=512`, before the leak fix | 10.7 t/s | 8.9 t/s | 224 / 7.9 t/s | 240 / 8.2 t/s | 200.4 t/s | 3.8 GB | 24.6 GiB |
| **Direct I/O, the leak fixed** (the configuration) | 9.7 t/s | 8.5 t/s | 211 / 8.1 t/s | 230 / 8.8 t/s | 196.4 t/s | 4.8 GB | 23.6 GiB |
| The same with images and video | 10.2 t/s | 9.2 t/s | 224 / 8.0 t/s | 244 / 8.7 t/s | 200.1 t/s | 3.2 GB | 24.4 GiB |

Direct I/O made prompts after a code context 1.4 times as fast and the edits' generation 1.3 times; the long prompt
did not get faster (its rows were mostly in the page cache already). `VLLM_XPU_EMPTY_CACHE_AFTER_PREFILL`
([`ocl.py`](../agx_ai/vllm/intel/ocl.py): `torch.xpu.empty_cache()` after a prompt) made no measurable difference
(the memory of its run includes the leak below), so it stays off. The vision tower no longer slows generation.

### The n-gram table on the SSD

The PLE layer (one, layer 1) reads 16 rows of 256 bytes per token (one per n-gram head: 2- and 3-grams, 8 heads
each), at hashed, random places of the 41 GB table. Through the memory map, each missing row was a page fault that
read 128 KiB (the read-ahead of the device) into the page cache, one fault at a time. A replay of the lookups of
real text ([`ple_replay.py`](ple_replay.py): the n-gram ids computed on the CPU as by the model's Triton kernel, a
cold page cache, the container limited to 3.5 GB as the server leaves) with argparse.py and graphlib.py as a
24.7k-token prompt in chunks of 2048 tokens, and then graphlib.py again as 2500 decoding steps (like an edit):

| Reading the rows | Prompt: time (rows per second as tokens) | Decoding step: mean / 99 % | Page cache |
|---|---|---|---|
| The memory map (until now) | 47.9 s (516 tokens/s) | 0.39 / 4.4 ms | 2877 MiB (the limit) |
| The memory map with `MADV_RANDOM` | 13.8 s (1785 tokens/s) | 0.08 / 1.3 ms | 740 MiB |
| `pread` from 16 threads | 1.9 s (13226 tokens/s) | 0.30 / 0.40 ms | 740 MiB |
| `O_DIRECT` from 8 threads, no cache | 3.7 s (6669 tokens/s) | 0.40 / 0.54 ms | 72 MiB |
| **`O_DIRECT` from 8 threads with a 512 MiB row cache** | 2.6 s (9698 tokens/s) | 0.06 / 0.50 ms | 72 MiB |

The server processed this kind of prompt at ~200 tokens/s, ~5 ms per token, of which the rows took ~1.9 ms: with
direct I/O, ~0.1 ms, so prompts should get ~1.6 times as fast. The page cache that the rows no longer take
(0.7-2.9 GiB) is left to the rest of the container, which also removed the slowdown of the vision tower (measured
above).
[`ple_table.py`](../agx_ai/vllm/intel/ple_table.py) now reads the rows with direct I/O (512-byte sectors) into a
direct-mapped cache of 256 MiB (~1M rows; a 16k-token context needs ~0.26M) in the engine
core; `AGX_QWEN4_PLE_IO=mmap` restores the memory map (with `MADV_RANDOM`). Overlapping the reads with the GPU (the
model's prefetch hooks) would save at most the remaining ~0.1 ms per token, so it was not done.

A smaller table (int8 or int4 rows) does not pay with direct I/O: a missing row costs one 512-byte read either way,
and the row cache already holds several times the rows of a full context. Not done.

### An FP8 KV cache for the QSA layers

The model supports `kv-cache-dtype: fp8` (e4m3 bytes with unit scales) on its ROCm path: half of the 20 KiB per
token of the BF16 cache of the 10 QSA layers. vLLM's XPU cache writer stores it exactly as PyTorch's cast, and
[`qsa.cl`](../vllm-intel/kernels/qsa.cl) now reads it (`test_qsa.py --fp8`: the same error against the reference as
BF16). Converting the keys by bit operations to `half2` was faster than a table in local memory:

| `qsa.cl` per layer | Decoding (1 row, 2048 keys) | Prefill (2048 rows) |
|---|---|---|
| BF16 | 1.37 ms | 82 ms |
| FP8, keys via `half2` (the default) | 1.27-1.31 ms | 86-94 ms |
| FP8, keys via a table in local memory | 1.31-1.52 ms | 97-113 ms |

With the same 0.7 GB, the FP8 cache holds 28912 tokens instead of 19660. Its quality is within the noise floor of
this model (see [Quality](#quality)), but the retrieval questions (prompts of 9.4k and 15.4k tokens) took 332.5 and
300.6 s instead of 250.3 and 189.6 s. The configuration keeps BF16; FP8 is the option for a context of up to ~27k
tokens (`kv-cache-dtype: fp8` and `max-model-len`, commented in the config).

### The API server

The API server (~1 GiB) runs no GPU work. In the image, `import torch` alone takes 253 MiB of anonymous memory (97
MiB of it the static initialization of `libtorch_xpu.so`), `vllm.config` 296 MiB more, the API server's modules 200
MiB more; the Level Zero device initialization only 12 MiB. These are imports. The renderer kept the HF processor
loaded only to read its chat template; [`vllm-intel-qwen4.patch`](../vllm-intel/vllm-intel-qwen4.patch) now loads it
uncached. Measured on 2026-12-08: the API server still had 1024 MiB of anonymous memory, so the saving is not
measurable; the change is harmless and stays.

### MTP

With MTP, some requests gave garbage (fixed on 2026-12-08), and the server hung the GPU (fixed on 2026-12-10,
[below](#the-gpu-hangs-a-second-queue)). During an incomplete benchmark with a host wait every 64 launches against the
hangs, the laptop had a kernel panic in i915 ([`KERNEL_PANIC_2026-12-09.md`](KERNEL_PANIC_2026-12-09.md)).

(The fix below was only partial: the same kernel was still wrong for prompts until 2026-12-11,
[below](#a-miscompiled-convolution).) The garbage came from the PLE layer's short convolution. Its Triton kernels look up each token in an optional token
map with a masked load whose mask has the runtime flag `has_token_map`. Without a map, the pointer is a 1-element
placeholder (the state slot's index), and on XPU the load in the kernel that writes the state back used that memory
instead of the load's default value: the state got rows from outside the input (a replay of a captured call stored a
row of another tensor, `x0` and `x2` instead of `x0`, `x1` and `x2`), in the failing requests with NaN. With the flag
as a compile-time constant ([`vllm-intel-qwen4.patch`](../vllm-intel/vllm-intel-qwen4.patch)), the replay is correct,
and so are 4 of 4 repeated requests (before: 2 of 4). Without MTP, the fix changed no more answers than the model's
noise does ([Quality](#quality)).

### Kernel launches

A torch profiler trace of decoding steps (`profiler-config: {"profiler": "torch", "torch_profiler_dir": ...,
"torch_profiler_record_shapes": true}`, 2026-12-08) showed 1378 kernels per decoding step with 86 ms of GPU time,
against ~93 ms per token without the profiler: the GPU is busy nearly all the time, and the launches overlap with it.
The GEMVs of the linear layers take 42 ms (443 kernels), the MoE GEMVs 15 ms, the QSA attention 11 ms, the Gated
DeltaNet recurrence 4 ms; the ~900 small kernels (hyper-connections, norms, quantization of the activations, the
PLE gate) ~15 ms together. Fusing them would save a few ms per token at most, so it was not done.

The profiler itself costs a lot: after a recording, the server generated 2.7 t/s instead of ~10 t/s (the engine core
kept ~7 GiB of anonymous memory instead of ~3 GiB, and the system had ~1.3 GB left), and writing a trace of 24 decoding steps with the shapes took the engine core over the container's
27 GiB limit (OOM-killed). Profile a few steps only (6 steps: an 18 MB trace), and restart without the profiler.

### A leak of GPU memory in Triton's launcher

The container's shared memory (the GPU's buffer objects) grew by ~80-106 KB per generated token, whatever the
requests: 16 MiB per 200 tokens, 33 MiB per 400, ~3 GiB per day of generation, until the 27 GiB limit. PyTorch's
allocator was flat (`torch.xpu.memory_reserved`), and so were the OpenCL C launches, copies and PyTorch's own
kernels in microtests; the driver's accounting of the process (`drm-total-system0` in `/proc/PID/fdinfo`) grew with
it. Each launch of a Triton kernel left exactly 256 bytes, with or without immediate command lists, and a decoding
step launches ~400. Triton's Intel launcher submits without a SYCL event on drivers newer than the LTS line
(`ENABLE_EXPERIMENTAL_EVENTLESS_SUBMIT`), and the driver apparently frees a launch's buffers only through its event. With the
launcher of the LTS line (an event per launch), nothing is left, and a launch takes the same time (8.0-8.3 vs. 8.6
us). [`ocl.py`](../agx_ai/vllm/intel/ocl.py) selects it (`VLLM_XPU_TRITON_EVENT_SUBMIT`, default 1). The server:
33 -> 1 MiB per 400 tokens, generation 10.2-10.5 t/s (9.8-10.2 before).

## The xe driver and MTP (2026-12-10)

After the kernel panic in i915, the laptop runs the xe driver, which supports this GPU only on request, with the kernel
parameters `i915.force_probe=!7d45 xe.force_probe=7d45` (kernel 7.0.0-48, GuC 70.53.0). `lspci -nnk -s 00:02.0` shows
the driver in use.

### xe or i915

The same configuration without MTP, text only (`bench_http.py`):

| Driver | Generation, 256 tokens | Chat | At 6.4k: prompt / generation | Edits: prompt / generation | Prompt, 14.9k | Least RAM available |
|---|---|---|---|---|---|---|
| i915 (2026-12-08) | 9.7 t/s | 8.5 t/s | 211 / 8.1 t/s | 230 / 8.8 t/s | 196.4 t/s | 4.8 GB |
| xe, the first run after the reboot | 15.6 t/s | 13.8 t/s | 222.7 / 10.7 t/s | 249.1 / 11.9 t/s | 203.9 t/s | 5.2 GB |
| xe, after five hours of benchmarks | | 11.3 t/s | 194.2 / 10.1 t/s | 205.1 / 10.9 t/s | 186.0 t/s | 5.2 GB |
| xe, repeated two hours later | 12.2 t/s | 11.3 t/s | 194.5 / 10.0 t/s | 204.9 / 10.8 t/s | | |

**Under sustained load, generation is 1.2-1.3 times as fast with xe (in the first run up to 1.6 times); prompts are
the same or up to ~10 % slower.** The first xe run started with a cooler laptop (package at least 84 °C, the later
ones 92-93 °C; all 94-96 °C on average). The comparison is not strict: between the drivers, the laptop was restarted,
fewer other programs were running, and the image got the fixes of this section, which should not affect generation
without MTP. i915 was not measured again.

### The GPU hangs: a second queue

On both drivers, MTP without additional host waits hung within a few requests: the engine waited forever, with the
GPU's compute engine 99.7 % busy. Markers that the GPU itself wrote between the launches showed that it always stopped
at the same place, between the sampler and the next kernel (`_post_update_kernel`). There, vLLM copies the results to
the host on a second queue, which first waits for the main one (`copy_stream.wait_stream(main_stream)` in
`v1/worker/gpu/async_utils.py`). With batched Level Zero command lists, which generation needs on this GPU, that wait
between the queues can deadlock. How exactly was not traced further: the evidence is that with the copies on the main
queue ([`vllm-intel-qwen4.patch`](../vllm-intel/vllm-intel-qwen4.patch); `AGX_XPU_COPY_STREAM=1` restores the second
queue), several hours of MTP benchmarks with 1, 2 and 3 drafted tokens passed on xe with no hang and no additional
host waits. `UR_L0_USE_COPY_ENGINE=0` only delayed the hang from the 2nd to the 8th request.

The fix was not tested on i915, whose panic is a separate bug.

### Faster drafting

A torch profiler trace (GPU time per step): 79 ms without MTP and 153 ms with 2 drafted tokens (the linear layers' GEMVs
36 -> 62 ms, the MoE 13 -> 30, the Gated DeltaNet 4 -> 22, the QSA attention 16 -> 20). Two changes:

- **[`gdn.cl`](../vllm-intel/kernels/gdn.cl) with one state per drafted token** (`-DSPEC`): for 3 tokens, 0.22 instead
  of 0.74 ms per layer in FLA's Triton kernels, with outputs and states bit-identical to `gdn.cl` token by token.
- **Drafting from the 49152 most frequent tokens**
  ([`qwen4_draft_vocab.py`](../agx_ai/vllm/intel/qwen4_draft_vocab.py), `QWEN4_DRAFT_VOCAB`, with the list of
  [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md)): a fifth of the lm_head's 248320 rows per drafted token.
  The output does not change, as the target verifies every token, and the edits' acceptance stayed at 99.5 %.

| xe, text only | Chat (acceptance) | At 6.4k: prompt / generation | Edits: prompt / generation | Prompt, 14.9k | Least RAM available |
|---|---|---|---|---|---|
| MTP 1 before the two changes | 14.0 t/s (72 %) | 176.9 / 12.2 t/s | 188.4 / 14.9 t/s | | 3.8 GB |
| MTP 2 before the two changes | 14.0 t/s (59 %) | 182.3 / 12.2 t/s | 182.1 / 17.2 t/s | 178.0 t/s | 4.0 GB |
| MTP 1 | 15.4 t/s (67 %) | 176.5 / 13.5 t/s | 185.5 / 17.0 t/s | 172.3 t/s | 4.3 GB |
| MTP 2, first run | 14.1 t/s (55 %) | 177.5 / 14.4 t/s | 187.7 / 20.2 t/s | 144.8 t/s | 2.5 GB |
| MTP 2, second run | 16.4 t/s (55 %) | 174.7 / 14.6 t/s | 166.1 / 20.5 t/s | 172.9 t/s | 3.8 GB |
| **MTP 2, the final configuration** | 16.0 t/s (55 %) | 174.8 / 13.7 t/s | 186.2 / 20.2 t/s | 166.2 t/s | 4.2 GB |
| MTP 3 | 15.5 t/s (46 %) | 175.1 / 14.0 t/s | 186.9 / 23.2 t/s | 94.3 t/s | 3.7 GB |
| The final configuration with images and video | 14.5 t/s (55 %) | 173.8 / 14.0 t/s | 182.2 / 20.0 t/s | 173.4 t/s | 3.3 GB |

**MTP 2 is the best overall.** MTP 3 is faster only for edits and leaves room for fewer tokens in the KV cache (17269
against 19362). Against the runs without MTP in the same hours, MTP 2 generates ~1.4 times as fast in chat and after a
code context and ~1.9 times in edits, for ~10 % slower prompts. The reason for the slower prompts was not found: the GPU
time per chunk was the same. The two slow long prompts (144.8 and 94.3 t/s) did not repeat and are not explained either.

An image took 11.5 s, against 8.3 s with i915 and without MTP; which of the two costs the time was not tested.

### Memory with the xe driver

- **The GPU's memory is not counted in the container:** its anonymous and shared memory peaked at 3.1-3.6 GiB, against
  23.6 GiB with i915. So `mem_limit` no longer protects the desktop from a setting that is too large; the available RAM
  has to be watched.
- **Freed GPU memory stays in a pool of the driver:** after the server stops, ~12-16 GB less RAM than before is shown as
  available. It is not a leak: the next server reuses the pages, and other programs get them under memory pressure.
  `GPUActive` in `/proc/meminfo` is wrong (it grew to 155 GB). On 2026-12-13, with no server running, `free` showed
  17 of 31 GB used while the processes held 2.5 GB, the page cache 5 GB and the slab 0.7 GB.
  `sudo cat /sys/kernel/debug/ttm/page_pool` showed the rest: TTM's pool of freed write-combined pages held 3,746,245
  pages (14.3 GiB, mostly in 2-4 MiB blocks), out of its limit of 4,044,146 pages (half of the RAM, the `ttm` module's
  `page_pool_size`). `free`, `MemAvailable` and the processes' memory do not count it. The kernel takes pages back
  from the pool through a shrinker when it needs memory, so no reboot is needed: the in-RAM server then started and
  ran with "used" only 17 -> 22.6 GB and 9 GB still available, and ~1.4 GB more in swap.
- **vLLM's check at startup then fails on a restart** ("Free memory 8.72/28.56 GiB"), so `gpu-memory-utilization` is
  0.05 (0.25 until 2026-12-10). It only gates the startup.
- Starting the server swaps (often 4-15 GB in), but generation does not.

## vLLM v0.35.0 and a newer nightly (2026-12-10 to 2026-12-11)

The latest tag went from vLLM v0.34.0 to v0.35.0, and the qwen4 tag from the nightly of 2026-12-05 to that of
2026-12-10 (`a7969e71`): v0.35.0 was branched on 2026-12-01 and does not have Qwen4's MoE (vLLM's pull request 71659).
Both now have Python 3.14, PyTorch 2.15.0 and Triton 3.9.0. What the patches needed is in
[`../vllm-intel`](../vllm-intel/README.md).

Old -> new on the same driver and configuration, one after the other (`bench_http.py --repeat 2`; speeds in t/s):

| Model | Generation, 256 tokens | Prompt, 8k (Qwen4: 14.9k) | Chat | At 6.4k: prompt, generation | At 32k: prompt, generation | Image, 1280x960 | Least RAM available |
|---|---|---|---|---|---|---|---|
| E4B | 20.1 -> 20.4 | 221 -> 227 | 16.6 -> 16.2 | 198 -> 202, 15.9 -> 15.7 | 167 -> 170, 15.3 -> 15.4 | 3.5 -> 3.6 s | 10.0 -> 11.7 GB |
| E2B | 31.3 -> 30.1 | 464 -> 464 | 23.4 -> 23.7 | 394 -> 409, 22.4 -> 22.8 | 272 -> 275, 22.4 -> 22.0 | 3.2 -> 2.5 s | 11.9 -> 14.4 GB |
| 26B-A4B | 16.5 -> 16.9 | 250 -> 244 | 15.3 -> 15.0 | 230 -> 237, 14.5 -> 14.5 | 167 -> 180, 13.6 -> 13.8 | 5.8 -> 5.4 s | 2.6 -> 3.9 GB |
| Qwen3.6 | 14.7 -> 15.3 | 333 -> 311 | 14.1 -> 14.6 | 310 -> 313, 13.6 -> 14.2 | 213 -> 213, 12.4 -> 12.8 | - | 3.2 -> 5.5 GB |
| Qwen4, MTP 2 | 17.7 -> 17.6 | 178 -> 173 | 16.1 -> 15.9 | 174 -> 173, 14.3 -> 14.5 | edits: 20.1 -> 20.4 | - | 3.9 -> 4.6 GB |
| Qwen4 with images, MTP 2 | - | - | 15.7 -> 15.7 | 174 -> 172, 14.6 -> 13.9 | - | 10.4 -> 10.4 s | 2.9 -> 3.0 GB |

**No regressions: the speed is the same within the noise.** Qwen3.6's slower 8k prompt did not repeat (alternately
v0.34.0 309.9 and 331.9, v0.35.0 319.4 and 325.9 t/s). The KV caches hold the same number of tokens. The latest tag
needs less RAM because it now also maps PyTorch's SYCL kernels from files ([Memory](#memory)): the engine core's
anonymous memory fell from 5.3 to 3.3 GB with E4B and from 3.9 to 1.9 GB with Qwen3.6. The quality is in
[Quality](#quality).

### The other models with the xe driver

Gemma 4 and Qwen3.6 had only been measured with i915 (2026-12-05). Against those numbers, vLLM v0.34.0 with xe
generated 256 tokens 1.3-1.6 times as fast (E4B 13.4 -> 20.1 t/s, E2B 19.6 -> 31.3, 26B-A4B 12.7 -> 16.5, Qwen3.6 10.2
-> 14.7), and processed 8k-token prompts 7-17 % slower (E4B 264 -> 221 t/s). As with Qwen4, the comparison is not
strict: in the runs with i915, a browser and Zoom were open.

## Qwen4 on upstream's XPU implementation (2026-12-11)

Until now, Qwen4 ran as vLLM's ROCm implementation on XPU with this repository's kernels. The nightly of 2026-12-10 has
upstream's own XPU implementation (`models/qwen4_exp/xpu`, pull request 71939), which the qwen4 tag now uses, also with
these kernels. As it is, it does not run on this GPU:

- its kernel for the scores of the QSA indexer in prompts needs 160 KiB of shared local memory, and Meteor Lake has 64;
- its attention uses Triton's `tl.dot`, which is far too slow without XMX;
- it keeps the 41 GB PLE table in pinned RAM by default. Its `disk_offload` reads the rows through the page cache, which
  Docker's memory limit counts, so [`ple_table.py`](../agx_ai/vllm/intel/ple_table.py) stays.

What makes it faster than before:

- **The indexer's scores in [`qsa_index.cl`](../vllm-intel/kernels/qsa_index.cl):** 0.04 ms per call for 3 rows and 4096
  keys. The Triton kernel before took ~0.8 ms, 9.7 of the 152 ms of a decoding step with MTP 2.
- **Fewer small kernels:** the attention takes the selected blocks and the output gate directly (two launches less per
  QSA layer), and the shared expert's gate and sum are fused into the next hyper-connection kernel, which upstream does
  only on NVIDIA GPUs (`AGX_QWEN4_DEFER_SHARED=0` turns it off).

| `bench_http.py --repeat 2`, alternately | Chat (acceptance) | At 6.4k: prompt / generation | Edits: prompt / generation | Prompt, 14.8k | Retrieval |
|---|---|---|---|---|---|
| ROCm implementation (the image of 2026-12-10) | 16.4 t/s (55 %) | 183.5 / 14.5 t/s | 193.5 / 20.5 t/s | 182.5 t/s | 81/88 |
| The same, second run | 15.6 t/s (55 %) | 181.8 / 14.0 t/s | 195.8 / 20.3 t/s | | |
| **XPU implementation, with the fix below** | 17.4 t/s (56 %) | 194.7 / 16.4 t/s | 197.1 / 22.3 t/s | 216.8 t/s | 79/88 |
| The same, second run | 17.5 t/s (56 %) | 195.8 / 17.5 t/s | 191.7 / 22.7 t/s | | 82/88 |

Generation is 9-19 % faster and prompts up to 19 %. The contributions of the changes were not measured one by one. The
least RAM available was 3.8 GB against 3.8-4.2 GB, and 2.2 GB with images.

### A miscompiled convolution

With upstream's implementation, every prompt of 65-80 tokens was answered with "Register Register Register...", while
the smoke test and the retrieval (38/44) looked normal. What gave it away was a low draft acceptance in the chat test
(46 instead of 59 %) with one request at 0 %.

The layers' outputs for a prompt of 72 tokens and for the same one with 16 more differed from the PLE layer on, whose
inputs were identical. Its short convolution adds up 4 taps: each token and those 3, 6 and 9 before it. **Triton's
Intel backend (3.9.0, or the driver's compiler) miscompiles its kernel:** for prompts, from the 7th token of a request
on, the tap 6 tokens back was read from the saved state, past its end, instead of from the input. In a replay it was
zero, and on the server it was whatever the memory held, here with NaNs. Decoding and drafted tokens were right. In
FP16, without this image's changes to Triton, two taps were wrong.

So **the image before had this error too**, for all prompts, without visible garbage. Its effect was small: over 44000
tokens of code and text, the mean negative log-likelihood was 0.9654 before and 0.9627 with the fix (a difference of
0.0027 +- 0.0014), and the retrieval is the same within the noise.

[`ple_conv.cl`](../vllm-intel/kernels/ple_conv.cl) replaces the kernel.
[`test_ple_conv.py`](../vllm-intel/kernels/test_ple_conv.py) checks every tap alone in all modes, which the Triton
kernel failed, and [`test_qwen4_triton.py`](../vllm-intel/kernels/test_qwen4_triton.py) checks Qwen4's other Triton
kernels that choose between two sources with masks (the n-gram ids, the PLE gate, the indexer's key compression and
metadata), which are right. With the fix, all prompt lengths from 1 to 200 gave normal text.

## Experts on the SSD (2026-12-11)

[`config-qwen4-35b-a3b-ssd.yaml`](config-qwen4-35b-a3b-ssd.yaml) runs Qwen4-35B-A3B next to other programs: its routed
experts (15.8 GiB of the 19.4 GiB checkpoint, with the MTP drafter's) stay in the checkpoint's files, and only a cache of
them is in RAM (`{"expert_cache_gib": 4}` in `additional-config`). The answers are the same. The PLE n-gram table was
already on the SSD ([above](#the-n-gram-table-on-the-ssd)) with only 256 MiB of rows in RAM, so the experts were what
filled it, as in [`../vllm-frame`](../vllm-frame/README.md#qwen4-35b-a3b-ssd-reads-lm_head-and-pipelined-prompts-2026-12-08),
which reads its experts from the SSD in the same way.

How it works ([`xpu_experts.py`](../agx_ai/vllm/intel/xpu_experts.py),
[`expert_cache.py`](../agx_ai/vllm/intel/expert_cache.py), [`expert_cache.cpp`](../vllm-intel/expert_cache.cpp)):

- **No conversion:** each expert's three int4 tensors lie next to each other in processreap's shards, so an expert is
  one read of 1.5 MiB (plus 48 KiB of scales), with direct I/O, from the original files. The SSD read one expert in
  0.6 ms, and 6 GB/s with 4 or more reads at once.
- **The cache** is one pool of slots for all 41 layers, in shared USM that the GPU reads in place and the CPU writes.
  The kernels of [`moe.cl`](../vllm-intel/kernels/moe.cl) are unchanged: they get the experts' slots instead of their
  numbers. PyTorch's pinned memory rounds up to a power of two (4 GiB for 2.6), and host USM failed above 4 GiB;
  memory imported from the CPU (where direct I/O could write without a copy) was read 2.3 times as slowly by the GPU.
  In one test, a MoE layer for 3 tokens took 0.78 ms with its weights in host USM against 0.63 ms in device memory.
- **Eviction:** the least recently used expert. A prompt chunk uses nearly every expert of every layer, so the experts
  of prompts are inserted as the oldest ones: they replace each other, and those of the generated tokens stay. A replay
  of the routing of six chats (simulated) missed 268 / 125 / 65 / 38 experts per step with caches of 2 / 4 / 6 / 8 GiB
  (686 used); frequency-based eviction missed more (132-256 at 4 GiB).
- **Reading ahead:** for prompts, the next layer's router applied to this layer's input predicts its experts, which
  are read while the GPU computes this layer: a 14.8k-token prompt is as fast as with the experts in RAM. For generated
  tokens, only 29 % (8 per token) to 50 % (1 per token) of the predicted experts that were not in the cache were then
  used, so it is off there (`AGX_EXPERT_PREFETCH_DECODE_K`).
- **Without blocking the launching:** vLLM's Python takes ~130 ms per step to launch the kernels, which normally
  overlaps with the GPU. Waiting for each layer's routing in Python made the launching, the GPU and the SSD take turns
  (~300 ms per step). Now a host task on PyTorch's queue (`serve_experts` in [`ocl.cpp`](../vllm-intel/kernels/ocl.cpp))
  sits between the routing and the experts' kernels of each layer: when the routing is ready, it has the missing
  experts read (8 threads, in C++) and writes their slots, and the kernels after it wait for it. Python does not wait
  and launches the next kernels meanwhile (~220 ms per step at 4 GiB; the reads in Python futures alone had cost as much
  as the waiting).

| `bench_http.py`, the free laptop | Chat (acceptance) | At 6.4k: prompt / generation | Edits: prompt / generation | Prompt, 14.8k | Least RAM available |
|---|---|---|---|---|---|
| Experts in RAM (config-qwen4-35b-a3b.yaml), the same image, `--repeat 2` | 16.5 t/s (56 %) | 188 / 16.2 t/s | 182 / 22.5 t/s | 217 t/s | 3.9 GB |
| **4 GiB cache, MTP 2 (the config), `--repeat 2`** | **10.5 t/s** (56 %) | 141 / **9.0** t/s | 125 / **11.0** t/s | **223 t/s** | **14.3 GB** |
| 4 GiB, MTP 1, `--repeat 1` | 9.3 t/s (68 %) | 138 / 8.8 t/s | 119 / 8.5 t/s | | 13.3 GB |
| 4 GiB, no MTP, `--repeat 1` | 6.9 t/s | 128 / 5.9 t/s | 114 / 5.5 t/s | | 13.3 GB |
| 6 GiB, MTP 2, `--repeat 1` | 9.3 t/s (56 %) | 126 / 8.5 t/s | 118 / 10.1 t/s | | 11.3 GB |
| 4 GiB, MTP 2, with 14 GiB held by another process | 6.4 t/s | | | 156 t/s | 5.8 GB |

- **MTP 2 pays as much as with the experts in RAM** (1.5 times as fast as without; in RAM 17.4 vs. 11.3 t/s): a
  drafted token needs few experts that the verified tokens do not already need. Without MTP, a token missed ~50
  experts (35 ms of reading) and a step took ~175 ms.
- **A larger cache did not help in this run:** 6 GiB missed half as many experts per step (61-77 vs. 115-150), but its
  steps took as long, and the chat test was slower; while the laptop was in use (one 150-token chat each), 6 and 8 GiB
  were faster than 4 (12.5 vs. 15.7 s per answer) and 3 GiB slower (18.6 s). One reason may be the GPU's reads: in a
  test, a MoE layer read from a shared allocation of 5.4 GiB took 1.08 instead of 0.73 ms. Not resolved then; on the idle laptop
  with thinkfan, 6 GiB was 20-25 % faster ([below](#cache-size-2026-12-14)) and is now the default.
- **Prompts in the middle of a conversation** (the 6.4k and edit tests) are slower than with the experts in RAM, as
  their first chunks find the cache full of the last answer's experts; long prompts are as fast. (Not the reason:
  [2026-12-16](#prompt-chunks-of-two-blocks-2026-12-16).)
- **Memory:** with the default, the RAM available went from 26.1 to 14.3 GB at the least (during the 14.8k-token
  prompt), ~11.8 GB for the whole server: the 4 GiB cache, the other weights (2.9 GiB), the KV cache (0.9 GiB), the
  processes (~3.5 GiB) and the activations of the prompt. So the server needs about the cache plus ~8 GB. With the
  experts in RAM, 3.8 GB were left at the least.
- **Under memory pressure:** with another program holding 14 GiB (7.2 GB available), the server started, but pushed
  ~5.3 GB of other memory to swap while starting, kept 5.8 GB available, and generated 6.4 t/s and 156 t/s for the
  14.8k-token prompt. Why it was so much slower is not known. That program never touched its memory again; a real one
  would have read its pages back from swap, so this is the best case. With less free RAM, use a smaller cache.
- **Quality:** the arithmetic is the same as with the experts in RAM. Retrieval 40/44 at 8k, mean KLD 0.024 against
  the in-RAM run of 2026-12-11 (the noise floor between equivalent runs: 0.026-0.028); prompt lengths 1-199 normal.
- **The GPU's page faults:** once in two tries, removing the server with `docker rm -f` in the middle of a request made
  xe log "Engine memory CAT error" and reset the compute and copy engines (2026-12-11 23:57 and in the test); removing an
  idle server or `docker stop` did not. The same happened once in two tries with the experts in RAM: it is how xe
  handles a process that is killed while its kernels run, not the cache's doing.

So the experts on the SSD leave ~10 GB more RAM available, generate at ~64 % of the speed (edits ~49 %) and process
long prompts as fast.

## CPU and GPU time of the SSD config (2026-12-13)

Kubuntu 26.10 (kernel 7.3), the qwen4 image built locally with gdb, perf and unitrace (now in both images), desktop
apps open, the CPU at 94-100 °C. The expert cache now has timers of its stages (`AGX_EXPERT_LOG_STEPS=N` logs them
every N steps: host tasks, reads, time reading, copying and queued).

| `bench_http.py` chat / depth / edit (6.4k), `--repeat 2` | Chat | At 6.4k: prompt / generation | Edits: prompt / generation |
|---|---|---|---|
| 4 GiB cache, after the upgrade (before the persistent SYCL cache) | 9.7 t/s | 136.6 / 8.5 t/s | 117.8 / 9.5 t/s |
| 6 GiB cache, the same morning | 12.4 t/s | 143.1 / 10.5 t/s | 127.5 / 12.7 t/s |

- **The first request after a start compiled PyTorch's kernels**: 124.6 s for 100 tokens, then 10.2 s. With
  `SYCL_CACHE_PERSISTENT=1` and its directory in the cache volume (~1.1 GB), 11.6 s; a control start without it took 123.9 s
  again. Now in [`docker-compose.yml`](docker-compose.yml). (It did not reduce the memory, [above](#memory).)
- **A larger cache does not slow the GPU**, which was the guess of 2026-12-11: a step minus its wait for the SSD took
  ~115-140 ms with 4 GiB and ~115-120 ms with 6 GiB. With 6 GiB, a step missed 30-70 experts instead of ~90-190 and waited 21-41
  instead of 45-80 ms (steps of 125-160 instead of 170-210 ms). The 4 GiB run above may have been slowed by
  compilations on first use, and arm A of the A/B below (the same code with 6 GiB) gave chat 9.5 and 8.9 t/s a few
  hours later: the laptop's state moves the results as much. So only the misses and waits favour 6 GiB; not settled.
- **Decoding is limited by the CPU, not the GPU.** In the torch profiler, the GPU's kernels took ~93 ms of a ~115 ms
  step (~1850 kernels); py-spy found the engine's main thread busy all the time (Python 39 %, PyTorch and pybind 43 %,
  Level Zero and SYCL 12 %). A Triton launch costs the host several times an OpenCL C one (Triton's launcher 9.4 % of
  the thread's time, plus 10 % in its Python, for ~400 launches per step; `ocl.launch` 9.9 % for ~1000).
- **Faster GPU kernels alone did not help**: the hyper-connections' down projection (BF16, 272 x 8192) ran at 20-27
  GB/s in `dense.cl` (136 subgroups for the GPU's 512 threads); split K (a work-group of up to 16 subgroups per 2
  rows) made it 222 -> 92 us, the router 45 -> 28 us. The step stayed at ~117 ms: the GPU waits for the host.
- **Fewer launches help: +10 % in RAM, within the noise on the SSD**: the down projection now applies `hc_silu`, and the up projection the
  gated mean over the streams (`xpu_hc.py`, exact to the unfused ops in `test_hc.py`), 160 Triton launches less per
  step: a step minus its wait 117 -> 112 ms in one 800-token run each. In the A/B below (on a busy laptop: Syncthing
  and another program used 1-3 cores, the CPU at 98 °C), the difference was within the noise.

  | A/B, 6 GiB, each after a fresh start and 800 tokens | Chat | At 6.4k: generation | Edits: generation |
  |---|---|---|---|
  | A: before (split K and the fused projections off), busy laptop, 2 runs | 9.5, 8.9 t/s | 8.9, 8.9 t/s | 11.1, 11.0 t/s |
  | B: split K and the fused projections (the image now), busy laptop, 2 runs | 9.2, 9.2 t/s | 9.5, 9.2 t/s | 11.2, 11.1 t/s |
  | A again on the idle laptop with thinkfan (below), A B A B | 14.5, 13.7 t/s | 14.2, 12.7 t/s | 17.9, 16.2 t/s |
  | B again on the idle laptop with thinkfan | 15.4, 14.5 t/s | 12.9, 13.3 t/s | 17.1, 17.1 t/s |

  On the idle laptop, B was ~6 % faster in chat, ~3 % slower at 6.4k and the same in edits: within the noise, and no
  crash in 4 runs. With the experts in RAM ([`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml)), where no SSD
  waits hide it, B was ~10 % faster in every test, and no crash in 4 runs either:

  | A/B in RAM, idle with thinkfan, A B A B | Chat | At 6.4k: prompt / generation | Edits: prompt / generation |
  |---|---|---|---|
  | A: before | 19.7, 19.6 t/s | 245 / 18.1, 245 / 19.1 t/s | 259 / 24.9, 252 / 24.7 t/s |
  | B: split K and the fused projections | 21.8, 21.6 t/s | 244 / 20.2, 244 / 20.4 t/s | 252 / 27.3, 252 / 26.9 t/s |

  B's draft acceptance was 56.9 % against 56.0 % in both runs: the fused ops round differently (bf16 between the
  steps). The quality is the same ([below](#quality): the fused ops are within the noise of two unfused runs).
- **The laptop's state matters more than the kernels**: with the desktop apps closed and
  [`thinkfan`](https://github.com/vmatare/thinkfan) running the fan at level 7 from 70 °C and at full speed (~5100
  instead of ~3250 RPM at level 7) from 80 °C, the same code went from chat 9.5 to 14.5 t/s (+50 %). In the A/B, the
  CPU package averaged 81 °C (max 96 °C), the fan was at full speed in 94 % of the samples, and the GPU (1.7-1.8 GHz)
  was limited by its power limit (PL1, sometimes PL4), not its temperature. The firmware alone ran the fan at ~2000-2300
  RPM at 50-70 °C. The config is [l14/thinkfan.yaml](https://github.com/AgenttiX/overclocking/blob/main/l14/thinkfan.yaml)
  in the overclocking repository (level auto below 70 °C, level 7 from 70 °C back to auto below 62 °C, full speed from
  80 °C back to level 7 below 72 °C). Setup, as for the [T480](../vllm-t480/README.md#the-fan-2026-12-10):

  ```bash
  sudo apt install thinkfan
  echo "options thinkpad_acpi fan_control=1" | sudo tee /etc/modprobe.d/thinkfan.conf
  sudo install -m 644 ../overclocking/l14/thinkfan.yaml /etc/thinkfan.yaml  # git@github.com:AgenttiX/overclocking.git
  sudo systemctl enable --now thinkfan
  ```

- **An OpenCL C `hc_combine_norm` crashed the engine** (2 of 2 benchmarks, with the two kernels above, on the busy
  laptop in the morning): once a device assertion in PyTorch's gather ("index out of bounds"), once a segfault in
  Level Zero's `urEnqueueKernelLaunch`. It was exact to Triton's in every call of a full benchmark (checked by running
  both), and the step took 105 ms. With either half alone, or a host wait every 256 launches, no crash in one
  benchmark each. In the evening, on the idle laptop with thinkfan, the same code ran 3 of 3 benchmarks without a crash
  (two with the experts in RAM, one with them on the SSD, 6 GiB: chat 14.8, 6.4k 13.0, edits 17.4 t/s), and in RAM it
  was 1-3 % faster (C B C B; draft acceptance 59.6 against 56.9 %):

  | In RAM, idle with thinkfan | Chat | At 6.4k: generation | Edits: generation |
  |---|---|---|---|
  | B: the fused projections (the image now) | 21.7, 21.6 t/s | 20.2, 19.9 t/s | 27.1, 27.0 t/s |
  | C: B + the OpenCL C `hc_combine_norm` | 22.4, 22.3 t/s | 20.8, 20.1 t/s | 27.3, 27.3 t/s |

  On 2026-12-14, the CI-built image with it on ran two more full benchmarks in RAM while two busy loops loaded the
  CPU (chat 19.6 and 19.7 t/s, ~10 % slower from the load), without a crash: 0 of 5 since the morning of 2026-12-13.
  So the crash depends on the timing (a busy, hot CPU), and its cause is still not known. The kernel is in
  [`hc.cl`](../vllm-intel/kernels/hc.cl), off by default (`VLLM_XPU_HC_COMBINE_OCL=1` turns it on); `test_hc.py`
  checks it against Triton's (within one BF16 ulp: OpenCL C's `exp` and Triton's differ in the last bit of FP32 now
  and then).
- **Fewer launches in the Gated DeltaNet layers did not help** (in RAM, idle with thinkfan, G B G B each): each of the
  28 layers launched `torch.zeros` for its output and two copies of `b` and `a` before `gdn.cl`, which writes every row
  and reads strided rows. Without them (84 PyTorch launches less per step; now in the patch), chat 21.8 and 21.7 against
  21.7 and 21.3 t/s, at 6.4k 19.4 and 20.7 against 20.9 and 19.7, edits 27.1 and 27.0 against 27.2 and 26.7, with the
  same outputs (draft acceptance 56.9 %). The gated RMSNorm after the recurrence (FLA's Triton kernel plus a copy of
  `z`) in OpenCL C as well (`gdn_norm_gate` in [`gdn.cl`](../vllm-intel/kernels/gdn.cl), Qwen4's gate is a sigmoid):
  chat 21.9 and 22.8 against 22.2 and 22.6, at 6.4k 21.4 and 21.0 against 20.7 and 21.3, edits 26.9 and 28.4 against
  27.9 and 28.5; within the noise, and the draft acceptance changed (58.4 %: it rounds differently now and then,
  though identical to FLA's in `test_gdn.py`). So it is off by default (`VLLM_XPU_OCL_GDN_NORM=1`). PyTorch's own
  launches are cheap; the +10 % of the fused projections came from 160 Triton launches less, and the combine kernel's
  1-3 % from 80.
- **More launches in OpenCL C: 0-2 % faster, and the same crash** (2026-12-14, in RAM, idle with thinkfan, the CI
  image of 2026-12-13 against the same with bind mounts): Qwen4's QSA cache stores, group compression and mrope (the
  indexer's and the full-attention layers', cos and sin read from the cache) in OpenCL C
  ([`qsa_ops.cl`](../vllm-intel/kernels/qsa_ops.cl), bit-identical to Triton's in `test_qsa_ops.py`: Triton's mrope
  computes in FP32 and rounds once), ~66 Triton launches less per step, and the conv1d update of MTP steps fused into
  `gdn.cl` (`-DCONV -DSPEC`, 28 less; its outputs stay in FP32, so the draft acceptance moved from 56.9 to 57.9 %).
  Quality (retrieval at 8k and 14k tokens, MTP 2, against B1): N 83 and 84/88, mean KLD 0.029 and 0.023, 8 and 9
  top-token flips; B2 83/88, KLD 0.031, 9 flips: within the noise.

  | In RAM, B N B N | Chat | At 6.4k: generation | Edits: generation |
  |---|---|---|---|
  | B: the image (first A/B) | 21.5, 21.6 t/s | 19.4, 19.5 t/s | 26.9, 26.9 t/s |
  | N: without the compression and one store (a stride check) | 21.9, 22.1 t/s | 19.7, 21.1 t/s | 27.1, 27.3 t/s |
  | B: the image (second A/B) | 22.0, 21.9 t/s | 19.9, 21.5 t/s | 27.4, 27.4 t/s |
  | N: all of them | 22.1 t/s, crashed | 21.2 t/s | 27.3 t/s |

  The last N died while decoding a chat answer on the same device assertion as the combine kernel ("scatter gather
  kernel index out of bounds"): 1 crash in 6 benchmarks with these kernels (two A/B arms, two quality runs and the
  first A/B's two), none in 10+ with the image's Triton kernels. Both are off by default (`VLLM_XPU_QSA_OPS=1`,
  `VLLM_XPU_OCL_GDN_FUSE_CONV_SPEC=1`) until the cause is found ([below](#the-crash-not-reproduced-2026-12-16)).
- **The W4A8 GEMV is near the memory's speed**: Qwen4's shapes at 3 rows read 53-74 GB/s (the in_proj 64, the
  lm_head 73, copying 1 GiB 66.5 GB/s read + write); 1 or 4 rows per subgroup instead of 2 were slower.
- **The SSD reads are near the device's speed for a layer's parallelism**: 1.5 MiB direct reads at 2.4 GB/s with one
  thread, 4.7-4.8 GB/s with 4 or 8, 5.3 GB/s with 16 (in the server: ~0.84 ms per read). Reading in parts of 256 KiB
  was slower (waits of 103-124 vs. 82-105 ms per step), and pinning the main thread to the P-cores did not help.

### The crash, not reproduced (2026-12-16)

The crashes of the two items above (2 with a gather assertion, 1 a segfault in `urEnqueueKernelLaunch`) did not come
back in tests made for them, so the cause is not known. Later that day, the engine died once in the chats of a normal
benchmark **with all three sets of OpenCL C kernels off** (the SSD config; the same arm repeated without a crash). Its
log was not saved, so whether it was the same assertion is not known. So the kernels are probably not the cause:

- **Where:** most likely `logits.scatter_()` of the sampler's top-k/top-p for requests with a seed (the benchmark's
  chats), which takes its indices from a sort of the whole vocabulary: the failing work-items were the 7,724th and
  11,063rd, the other gathers of a decoding step are far smaller, and both died in chats. Inferred from the sizes.
- **In the server, all three sets on:** 25,700 sorts checked on the GPU in RAM and 18,000 with the experts on the SSD
  and four busy loops on the CPU (45 min each), none wrong. The first check waited for the GPU in every step, which may
  itself have hidden the fault.
- **Without the model:** ~46,000 steps of 500-1000 launches (PyTorch, OpenCL C and Triton mixed, with a result that
  depends on their order), the same sort, and a second thread waiting for events, none wrong.
- **OpenCL C launches are not special to the runtime:** in a trace (`SYCL_UR_TRACE=2`), they and Triton's had the same
  calls, events and argument sizes. With 3 crashes in 13 benchmarks against 0 in 10, chance alone puts all three on
  one side about one time in six.
- **A candidate:** the image's Level Zero adapter (`intel-cmplr-lib-ur` 2026.1.2, pinned by PyTorch 2.15.0) releases
  the event of a barrier twice, seen in its disassembly. [intel/llvm#21871](https://github.com/intel/llvm/pull/21871)
  fixed that and describes segfaults and stale reads with in-order queues and barriers, and 2026.2.1 has the fix. It
  is not shown to be the cause. vLLM's XPU nightly of 2026-12-15 and its main branch still pin PyTorch 2.15.0, so no
  newer base image has it, and 2026.2.1 needs another version of `umf` than the image has.
- **What changed:** the sampler no longer sorts and scatters the vocabulary for requests with a seed and a top-k of up
  to 128 ([below](#a-sampler-without-the-sort-2026-12-16)), so the code where it most likely died runs on 60 values
  instead of 745,000. That this ends the crashes is not shown: it needs many hours of chats.

### A sampler without the sort (2026-12-16)

vLLM's fused XPU sampler does not take requests with a seed (the benchmarks send one). For those, vLLM sorted all 3 x
248,320 logits of a step and scattered them back to keep the top 20. [`xpu_sampler.py`](../agx_ai/vllm/intel/xpu_sampler.py)
finds them with `topk()` and writes only them back: 1.57 instead of 6.55 ms per step, the same logits in
[`test_sampler.py`](../vllm-intel/kernels/test_sampler.py) with FP32 logits (among equal logits at the cut, BF16 ones
have many, it may keep another number of them). Requests without a seed are not affected.

| With 2176-token chunks | Chat | At 6.4k: generation | Edits: generation |
|---|---|---|---|
| In RAM: the sort | 21.1 t/s | 19.6 t/s | 26.4 t/s |
| In RAM: `topk()` | **22.0** t/s | **20.8** t/s | **27.7** t/s |
| SSD, 6 GiB: the sort | 14.9 t/s | 14.4 t/s | 17.9 t/s |
| SSD, 6 GiB: `topk()` | **15.9** t/s | **15.6** t/s | **19.0** t/s |

One run each. So about 1 t/s of a seeded chat's speed was the sampler's: the earlier numbers of this README have it too.

### Prompt chunks of two blocks (2026-12-16)

The plan was to read the experts of a prompt's first chunk ahead, as prompts in the middle of a conversation were slower
with the experts on the SSD. The statistics per chunk (`AGX_EXPERT_LOG_STEPS`) showed that the first chunk is not
special: every chunk waited ~0.3 s of ~4.5 s for the SSD. But the chunks had 1088 tokens, not the 2048 of
`max-num-batched-tokens`: with prefix caching, vLLM ends the chunks of a hybrid model at the cache's blocks (1088
tokens; also in [`../vllm/OPTIMIZATIONS.md`](../vllm/OPTIMIZATIONS.md)). A chunk reads nearly all experts again
(~6000 of 10,500, ~9 GB), whatever its size. So larger chunks help, most of all with the SSD:

| Prompts of 5.3k (mean of 3) / 14.2k tokens | SSD, 6 GiB | In RAM | PyTorch's memory (SSD / RAM) |
|---|---|---|---|
| 2048 (chunks of 1088) | 216 / 207 t/s | 247, 249 / 239, 239 t/s | - / 20.7 GiB |
| **2176 (2 blocks)** | 240 / 233 t/s | **257, 258 / 250, 250** t/s | - / 21.3 GiB |
| 3264 | 237 / 237 t/s | 260, 256 / 258, 248 t/s | - / 21.1 GiB |
| 4352 | 247, 245 / 238, 237 t/s | - | - |
| **2176, 32 experts per token read ahead** | **246, 244 / 236, 237** t/s | | 4.8 GiB / - |
| 4352, 32 experts per token read ahead | 251, 250 / 240, 241 t/s | | 5.3 GiB / - |

- **Reading more ahead:** from 512 tokens per chunk, the next layer's router now predicts 32 instead of 8 experts per
  token (`AGX_EXPERT_PREFETCH_LARGE_K`), which cut the waits by about two thirds and made prompts 2 % faster.
  Shorter chunks gained nothing from it and keep 8.
- **2176 for both configs:** in RAM, 3264 was not reliably faster. With the SSD, 4352 is 2 % faster for 0.4 GiB more,
  which that config is meant to save.

`bench_http.py --repeat 2`, the old settings against the new ones (2176, and 32 experts; both with the sort):

| | Prompt, 14.8k | At 6.4k: prompt | Edits: prompt | Chat |
|---|---|---|---|---|
| SSD, 6 GiB: before | 229 t/s | 217 t/s | 208 t/s | 15.3 t/s |
| SSD, 6 GiB: now | **248** t/s | **242** t/s | **238** t/s | 14.9 t/s |
| In RAM: before | 252 t/s | 247 t/s | 258 t/s | 20.9 t/s |
| In RAM: now | **258** t/s | **257** t/s | **270** t/s | 21.1 t/s |

So with the experts on the SSD, prompts are now within 4-12 % of those with the experts in RAM (before: 9-19 %).

Quality (retrieval at 8k and 14k tokens, MTP 2, the new sampler, against the first run of 2026-12-14 with 2048): in RAM
with 2176 80 and 81/88, mean KLD 0.045 and 0.028, 14 and 12 top-token flips; with the SSD 83/88, 0.034, 10 flips. The
same day with 2048 in RAM: 84 and 81/88, 0.031 and 0.026, 10 and 12 flips. So within the noise.

The vision config (experts in RAM, the new sampler in both arms), alternating 2048 2176 2048 2176, each from a fresh start:

| | 2048 (chunks of 1088) | **2176** |
|---|---|---|
| Prompts of 5.3k (mean of 3) / 14.2k tokens | 249, 250 / 238, 240 t/s | **259, 260 / 250, 250** t/s |
| Two 1280x960 images (2018 tokens), one of them sent before: first token | 12.2, 12.1 s | 12.2, 12.2 s |
| ~1900 tokens of code and two images (3923 tokens), one of them sent before: first token | 20.2, 20.1 s | 19.6, 19.7 s |
| A 4-s video (64 frames, 972 tokens), the first time: first token | 6.4, 6.2 s | 6.1, 6.2 s |
| Least RAM available | 2.9, 2.5 GB | 2.8, 3.0 GB |
| PyTorch's memory at most | 21.7 GiB | 21.7 GiB |

Prompts are 4 % faster, as without the vision tower, for only 30 MiB more of PyTorch's memory. Images gain nothing: one fits in a
chunk either way, and about half or more of the time goes to the vision tower (an image sent before, whose output vLLM keeps, took
3.8 s; new ones 8-10.5 s). Two new images in one request were not timed. The texts in the images, also in those that follow code, and the video's motion were read correctly in all 32 requests; in
one of them (2048) the model read the text but then rambled instead of answering. 3264 was not tested, as it was not reliably
faster in RAM. The full benchmark with 2176: chat 22.1, at 6.4k tokens 257 / 20.9, edits 27.6, a 14.8k prompt 259 t/s, an image
9.0 s, so the vision tower costs no speed, only RAM. Retrieval was not run again, as text takes the same path as in the text
config.

### Cache size (2026-12-14)

4 against 6 GiB, alternating (4 6 4 6), each from a fresh start, on the idle laptop with thinkfan and the code of
2026-12-13 (the fused hyper-connection projections; the OpenCL C combine kernel off):

| Expert cache | Chat | At 6.4k: prompt / generation | Edits: generation | Draft acceptance (chat) |
|---|---|---|---|---|
| 4 GiB | 11.5, 11.2 t/s | 187, 179 / 11.2, 11.3 t/s | 13.7, 13.7 t/s | 56.9 % |
| **6 GiB** (now the default) | **13.6, 13.6** t/s | 187, 185 / **13.3, 13.2** t/s | **17.1, 17.0** t/s | 56.6-56.9 % |

The arms barely varied, so the difference of 2026-12-13 (missing half as many experts) holds when the laptop is not
otherwise busy. 6 GiB needs ~2 GB more RAM: ~11 GB stayed available at the least on 2026-12-11 (4 GiB: 14.3 GB). On a
laptop with less RAM free, 4 GiB is still the choice (`"expert_cache_gib": 4`).

## 262144 tokens (2026-12-20)

[`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml) gives Qwen4-35B-A3B 262144 tokens of context
instead of 16384. This section measured it with an FP8 KV cache; it now uses NVFP4
([below](#nvfp4-kv-cache-2026-12-20)). Measured with a local build of the qwen4 image of 31aed37 (the registry's tag was a357621, as the
build of 2026-12-16 failed to log in to ghcr.io). Measured with the desktop, the Claude app and opencode open, so with ~1.3 GB
less RAM available than in the earlier sections' runs.

**The memory:** without MTP (the servers of the quality runs below), 3.62 GB held 155585 tokens with the K/V of the 10
QSA layers in BF16 and the FP32 Gated DeltaNet state, and 319815 tokens with `kv-cache-dtype: fp8` and
`mamba-ssm-cache-dtype: float16` (2.06 times as many). So BF16 would need at least ~6.1 GB for 262144 tokens, while
the in-RAM config ([`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml)) left only 2.6 GB available at 16384
tokens. With MTP 2, which needs more state blocks, the FP8 cache holds 280333 tokens (1.07 times the context): the FP16 state makes the attention blocks 1152
instead of 2176 tokens (as on the RTX 3090, [`../vllm-rtx3090-qwen4`](../vllm-rtx3090-qwen4/README.md)). That is
still 2.6 GB more than the in-RAM config's 1.0 GB, which leaves nothing next to the desktop, so the experts are on
the SSD with a cache of them in RAM ([above](#experts-on-the-ssd-2026-12-11)), and the cache takes what is left.

**A prompt of the full context:** 260644 tokens (with an 8 GiB cache and chunks of 2176) in 21.3 min, 204 t/s,
without errors; the RAM available stayed at 8.3 GB at the least, 0.1 GB below the shorter prompts' minimum, so the
activations of a long prompt cost little.

`bench_http.py --repeat 2` (prompt of 14.8k tokens, chat, 6.4k-token code context, edits), the KV cache in FP8 and
the state in FP16 except in the first row:

| Configuration | Context | Chat | At 6.4k: prompt / generation | Edits: prompt / generation | Prompt, 14.8k | Least RAM available |
|---|---|---|---|---|---|---|
| In RAM, BF16 KV, FP32 state (config-qwen4-35b-a3b.yaml) | 16384 | 23.6 t/s | 258 / 21.0 t/s | 271 / 29.5 t/s | 267 t/s | 2.6 GB |
| SSD, 8 GiB cache, chunks of 2176 | 262144 | 17.8 t/s | 231 / 17.6 t/s | 245 / 23.1 t/s | 244 t/s | 8.4 GB |
| SSD, 8 GiB cache, chunks of 2304 (`--tests prompt depth`) | 262144 | | 240 / 18.3 t/s | | 250 t/s | |
| **SSD, 13 GiB cache, chunks of 2304 (the config)** | **262144** | **20.9 t/s** | **246 / 19.7 t/s** | **256 / 27.1 t/s** | **259 t/s** | **3.4 GB** |

- **Chunks of 2304** (two of the new blocks): 2176 now gave chunks of one block (1152 tokens). 2-4 % faster prompts.
- **The cache:** 13 GiB of the 15.8 GiB of experts is 17 % faster in chat than 8 GiB, for 5 GB of RAM, and within
  6-11 % of all experts in RAM, while it leaves about as much RAM (2.2-3.4 GB) as the in-RAM config with 16384
  tokens (2.6 GB). Each GiB more leaves ~1 GB less (8 -> 13 GiB: 8.4 -> 3.4 GB), so all 15.8 GiB would leave too
  little next to a desktop (not tried). Lower it when other programs need the RAM.
- **At depth** (`--tests depth --depth 32000 100000 --repeat 1`): at 32k tokens prompt 236 / generation 18.8 t/s,
  at 100k 235 / 20.0 t/s (draft acceptance 59 and 66 %), so the speed stays flat up to 100k: only the indexer's scores
  grow with the context, and the attention reads 2048 selected blocks. Generation deeper than 100k was not timed (the
  250k retrieval below ran on this config, but it times only whole requests).
- **The RAM left available** varies between starts of the same config: 3.4 GB at the least in the benchmark above,
  2.2-2.3 GB in the run at depth, where it was already 2.3 GB right after the start and stayed flat through the
  100k-token prompts (3.2 GB of other memory was in swap by then). So the context costs no RAM beyond its KV cache,
  and what is left depends on the other programs and the xe driver's pool ([above](#memory-with-the-xe-driver)).
- **Retrieval at 250k tokens** (`quality_http.py --depth 250000 --lookups 16 --pairs 6`, MTP 2): 250722 tokens,
  15/16 single and 5/6 two-step lookups (20/22), in 20.7 min with the prompt; no errors in the log. At 100k, the
  single lookups were 32/32 and the two-step ones 7/12, so the full depth works as well as the shorter ones.
- **NVFP4** (`kv-cache-dtype: nvfp4`; the RTX A4000s use it for 1.6 times the tokens of FP8,
  [`../vllm-rtx-a4000-qwen4`](../vllm-rtx-a4000-qwen4/README.md#nvfp4-kv-cache-262144-tokens-next-to-the-embedding-model-2026-12-15)):
  the same 3.62 GB hold 462119 tokens (1.65 times FP8's 280333), and at least 4.1 GB of RAM stayed available. But
  [`qsa.cl`](../vllm-intel/kernels/qsa.cl) does not read its packed rows (144 bytes per head, which `xpu_qsa.py`
  declines), so upstream's Triton QSA kernel runs: `--repeat 1`, chat 18.3 t/s, at 6.4k prompt **56** / generation
  **12.9** t/s, against FP8's 20.9 and 246 / 19.7. With the NVFP4 path in `qsa.cl` written after it, the config uses
  NVFP4 ([below](#nvfp4-kv-cache-2026-12-20)).
- **The draft length** was not measured again (MTP 2 was the best of 1-3 on 2026-12-10); a third drafted token needs
  another state block per request.

### Quality of the FP8 KV cache and the FP16 state

`quality_http.py --tests retrieval --depth 8000 32000 100000 --logprobs 20`, MTP off, the 13 GiB cache, against BF16
K/V and the FP32 state (the context limited to 110000 tokens), with a noise floor from prefill chunks of 1152 instead
of 2304 (in this model's prefill, a lossless change in principle):

| Run | Retrieval | Answers identical | Mean KLD (8k / 32k / 100k) | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|
| BF16 K/V, FP32 state (reference) | 120/132 | | | | |
| Noise floor: the same with chunks of 1152 | 120/132 | 121/132 | 0.028 (0.065 / 0.017 / 0.005) | 0.70 | 11 of 896 |
| **FP8 K/V, FP16 state** | **122/132** | 113/132 | 0.034 (0.068 / 0.026 / 0.010) | 0.81 | 19 of 841 |

The retrieval is the same (all 96 single lookups right in each run; the two-step lookups vary). The KL divergence is
at the noise floor at 8k and 1.5-2 times it at 32k and 100k, small in absolute terms: like FP8 on the RTX 3090 (mean
KLD 0.021 against a floor of 0.018), a small, measurable loss, which the context needs (BF16 does not fit). The two
settings were not measured apart. Each of the three runs took 17-18 min (prompts of 9.4k, 33k and 101k tokens:
210-220, 310-325 and 520-560 s with their questions).

## NVFP4 KV cache (2026-12-20)

[`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml) now keeps the K/V of the QSA layers in NVFP4
(`kv-cache-dtype: nvfp4`, the format the model was trained for): rows of 144 bytes per head instead of 256 (FP8), the
256 values as E2M1 pairs (element 2j in the low nibble of byte j) and an E4M3 scale per 16 values, as upstream's XPU
implementation writes them (`qwen4_exp/xpu/ops/qsa_nvfp4.py`). Upstream's Triton QSA kernel reads them slowly on this
GPU (6.4k prompts 56 instead of 246 t/s, [above](#262144-tokens-2026-12-20)), so the image has two kernels for them
([`../vllm-intel`](../vllm-intel/README.md)):

- **[`qsa.cl`](../vllm-intel/kernels/qsa.cl) `-DNVFP4`**, the attention: each lane scores one key per 16-byte load of
  32 values, each group's partial dot product times its scale, and reads its 2 V values from one byte. The nibbles and
  scales become halves with the same bits (an E2M1 nibble as 2^-14 times its value, an E4M3 scale as 2^-8 times), so
  the conversion is a few bit operations and the factor 2^22 is applied once to the scores and the output. A 0x7F
  scale (a group with an inf or a NaN) reads as a NaN, as upstream's: with a comparison and a select, the kernel was
  25 % slower (2048 rows: 104 ms per layer), with bit operations only 2 % (83.3 against 81.5 ms without NaNs). One
  group per load was 5 % slower, and 64 values per step with the 4 scales in one load the same.
- **`qsa_ops.cl`'s `qsa_store_nvfp4`**, the store of each step's K and V in one launch instead of upstream's two
  Triton launches per layer, bit-identical to them: 8 values per lane, the group's maximum from the neighbouring lane
  by a subgroup shuffle, the scale rounded to nearest even and the values by upstream's comparisons with the
  midpoints.

[`test_qsa_nvfp4.py`](../vllm-intel/kernels/test_qsa_nvfp4.py) writes the cache with upstream's store and checks
both kernels: the store bit-identical (with ties at the midpoints, -0.0, groups of zeros, subnormal and clamped
scales, inf and NaN, strided rows and skipped slots), the attention against a PyTorch reference over the dequantized
rows (relative error 0.0016-0.0017, upstream's Triton kernel 0.0024-0.0027). Per
layer of Qwen4-35B-A3B (16 query and 2 KV heads, 2048 selected tokens, 5 interleaved rounds, medians):

| | NVFP4 | FP8 | BF16 |
|---|---|---|---|
| Prompt chunk, 2048 rows | 83.5 ms | 83.5 ms | 76.6 ms |
| Decoding with MTP 2, 3 rows | 0.95 ms | 1.05 ms | 0.97 ms |
| Decoding, 1 row | 1.10 ms | 1.41 ms | 1.33 ms |
| Store of 2048 rows (upstream's Triton: 0.67 ms) | 0.13 ms | | |

`torch.xpu.synchronize()` does not wait for the OpenCL C kernels (Level Zero's batched command lists): a timing with
it alone gave 0.2-193 ms for the same 2048-row kernel. `ocl.wait()` does.

**Serving** (`bench_http.py --repeat 2`, as [above](#262144-tokens-2026-12-20); the first three rows one after
another with the kernels mounted, the last two alternating on the rebuilt image):

| KV cache | KV tokens | Expert cache | Chat | At 6.4k: prompt / generation | Edits: prompt / generation | Prompt, 14.8k | Least RAM available |
|---|---|---|---|---|---|---|---|
| FP8, 3.62 GB (the config before) | 280333 | 13 GiB | 20.6 t/s | 243 / 19.8 t/s | 253 / 26.6 t/s | 259 t/s | 3.8 GB |
| NVFP4, 3.62 GB | 462119 | 13 GiB | 20.7 t/s | 243 / 19.4 t/s | 253 / 26.2 t/s | 260 t/s | 2.2 GB |
| **NVFP4, 2.4 GB (the config)** | **305661** | **14 GiB** | **21.9 t/s** | **246 / 20.6 t/s** | **255 / 27.2 t/s** | **261 t/s** | **2.8 GB** |
| NVFP4, 2.4 GB, again | 305661 | 14 GiB | 21.6 t/s | 244 / 19.8 t/s | 252 / 26.9 t/s | 259 t/s | 3.3 GB |
| FP8, 3.62 GB, again | 280333 | 13 GiB | 20.5 t/s | 244 / 18.7 t/s | 253 / 26.3 t/s | 260 t/s | 3.8 GB |

So NVFP4 is as fast as FP8 with the same memory, and with the 1.22 GB that it saves for this context in the expert
cache, faster in generation: over the two runs of each, chat +6 % (21.8 against 20.6 t/s), at 6.4k +5 % (20.2
against 19.3), edits +2 %, prompts the same. The least RAM available was lower in the NVFP4 runs (2.2-3.5 GB in all of
them, the runs at depth and of the full context below included, against FP8's 3.8 GB today and 2.2-3.4 GB this
morning). Idle after the start, alternating, the two left the same (FP8 4.4 and 3.6 GB, NVFP4 4.3 and 3.6 GB: ~0.9
GB less from each start to the next), so NVFP4 has no fixed cost; under load, the difference was not pinned down.

**Quality** (as [above](#quality-of-the-fp8-kv-cache-and-the-fp16-state): retrieval at 8k/32k/100k, MTP off, the
FP16 state, against BF16 K/V and the FP32 state):

| Run | Retrieval | Answers identical | Mean KLD (8k / 32k / 100k) | 99 % KLD | Top-token flips |
|---|---|---|---|---|---|
| Noise floor | 120/132 | 121/132 | 0.028 (0.065 / 0.017 / 0.005) | 0.70 | 11 of 896 |
| FP8 K/V | 122/132 | 113/132 | 0.034 (0.068 / 0.026 / 0.010) | 0.81 | 19 of 841 |
| **NVFP4 K/V** | **120/132** | **120/132** | 0.042 (0.085 / 0.031 / 0.009) | 1.34 | 12 of 873 |

The answers agree with BF16's as often as the noise floor's, with fewer flips of the top token than FP8, while the
mean KL divergence is 1.5 times the floor (FP8 1.2 times), mostly at 8k: a small, measurable loss, like FP8's (on the
RTX A4000s, HyperQwen's NVFP4 cache: 42/44, mean KLD 0.023,
[`../vllm-rtx-a4000-qwen4`](../vllm-rtx-a4000-qwen4/README.md#nvfp4-kv-cache-262144-tokens-next-to-the-embedding-model-2026-12-15)).

**The config** on the rebuilt image ([`config-qwen4-35b-a3b-262k.yaml`](config-qwen4-35b-a3b-262k.yaml), the
kernels from the image instead of mounted): at depth (`--tests depth --depth 32000 100000`, 3 prompts each) at 32k
prompt 237 / generation 19.7 t/s, at 100k 238 / 20.8 t/s (FP8 with 13 GiB: 236 / 18.8 and 235 / 20.0); a 260644-token
prompt (`--repeat 1`) in 19.6 min, 221 t/s (FP8 with 8 GiB: 204 t/s); retrieval at 250722 tokens 15/16 single and 5/6
two-step lookups (20/22, as FP8), in 20.5 min with the prompt. At least 3.1 GB of RAM stayed available in these runs,
and the server logged no errors.

## 524288 tokens with images and video (2026-12-21)

The largest context below the [4 GiB limit of the KV cache](#1048576-tokens-a-kv-cache-above-4-gib-corrupts-the-model-2026-12-20)
(fixed the same day, [below](#1048576-tokens-2026-12-21)), with the vision tower: [`config-qwen4-35b-a3b-512k.yaml`](config-qwen4-35b-a3b-512k.yaml), now the default of
[`docker-compose.yml`](docker-compose.yml). It is the 262k config with 4.25 GB of NVFP4 KV cache (571157 tokens, 1.09
times the context, 524 blocks of 8.1 MB = 4.25e9 bytes < 2^32), the vision keys of
[`config-qwen4-35b-a3b-vision.yaml`](config-qwen4-35b-a3b-vision.yaml), and the expert cache lowered from 14 to 11
GiB, so that the 1.85 GB of extra KV cache and the 0.85 GiB of the vision tower leave about as much RAM as before.
Measured with the desktop and the Claude app open, the local image of 2026-12-20 (with the NVFP4 kernels):

| Test | Result |
|---|---|
| Idle after the start | 4.4 GB available |
| Prompt 14.8k / 6.4k tokens | 254.8 / 246.2 t/s |
| Chat (12 requests) | 20.1 t/s, 59.0 % draft acceptance |
| At 6.4k / 32k / 100k tokens | 18.9 / 18.9 / 18.9 t/s (63.8 / 63.6 / 66.5 %), prompts 246 / 240 / 231 t/s |
| Edits | 25.8 t/s, 99.6 % |
| Image 1280x960 (1003 tokens) | 8.4 s to the first token, 10.0 s in all |
| Media check (image, repeated image, 4-s video, 1080p video, 2 images) | all 5 OK; the video 36 s (5080 tokens), the 1080p video 44 s (6012 tokens) |
| Retrieval at 515713 tokens (`--depth 515000 --lookups 16 --pairs 6`) | 16/16 single, 3/6 two-step lookups (19/22; the 262k config at 250k: 20/22); the first request with the whole prompt ~2690 s (~192 t/s) |
| RAM left available | at least 3.8 GB in the benchmarks, 3.5 GB in the retrieval |

Against the text-only 262k config (14 GiB of experts): chat 20.1 vs 21.6-21.9, 6.4k 18.9 vs 19.8-20.6, edits 25.8
vs 26.9-27.2 t/s, i.e. 5-8 % slower, from the smaller expert cache (8 GiB with the 262k cache: chat 17.8 t/s).
Generation stays flat with depth, and prompts slow from 255 t/s to ~192 t/s over the whole context.

## 1048576 tokens: a KV cache above 4 GiB corrupts the model (2026-12-20)

Qwen4-35B-A3B takes 1048576 tokens. With the NVFP4 cache, 8.0 GB hold 1104589 tokens (1.05 times; 8.4 GB 1159483),
which fit next to an 8 GiB expert cache with ~3.4 GB of RAM left idle. The server started and ran without errors,
but its output was wrong: the 6.4k-token code test generated with **0 % draft acceptance** (10.5 t/s instead of
~20), and the 1080p video was answered with "Register Register ...". Edits (one prompt chunk, output copied from the
prompt) and chat looked nearly normal (99.6 % and 52 % acceptance), so only a test with a long prompt shows it.

The same server with other settings, the 6.4k code test once each:

| KV cache | Context | Vision | Acceptance at 6.4k |
|---|---|---|---|
| 2.4 GB (the 262k config) | 262144 | no | 61-64 % |
| 4.2 GB (535685 tokens) | 262144 | no | 59-67 % (3 runs) |
| **4.4 GB** (561589 tokens) | 262144 | no | **0 %** (4 runs) |
| 8.0 GB | 262144 | no / yes | **0 %** / **0 %** |
| 8.0 GB | 1048576 | yes | **0 %** |

So the cache tensor (one allocation for all layers, blocks of 8.1 MB) breaks the model once it is larger than 2^32
bytes, whatever the context and the vision tower; the requests used only its first ~40 blocks (< 0.3 GB). Logged in
the server (4.2 against 4.4 GB, the same prompt): the startup's dummy step and the 23-token warm-up were
bit-identical, but in the first 2304-token chunk of the code prompt **the input of layer 0's first linear layer**
already differed (checksums 2.04e6 against 1.63e6), the second chunk had NaN in 31 rows, and a 1152-token chunk
was identical again. The input of layer 0 comes from the embedding (staged on the host) and the hyper-connections,
before any kernel reads the KV cache in that step.

Not the cause, each checked against the same code in a small allocation or below 4.2 GB:
- the QSA kernels with the cache's blocks above 2^32 bytes (`test_qsa_nvfp4.py`, now part of the test), gdn.cl's
  states, Triton's `causal_conv1d_fn` with the conv states, the indexer (`test_qsa_index.py`), the compressor and the
  other QSA ops (`test_qsa_ops.py`) in a 4.4 GB allocation;
- the dense, W4A8, MoE and hyper-connection kernels with their tensors above a 4.4 GB allocation;
- overlapping addresses (a 4.4 GB tensor and 2 GB of others, filled and checked; in the server, the cache at
  `0x...57b7000000-0x...58bd008000`, layer 0's input 0.9 GB below it);
- the OpenCL C kernels built with `-cl-intel-greater-than-4GB-buffer-required`, and
  `PYTORCH_XPU_ALLOC_CONF=expandable_segments:True` (both still 0 % at 4.4 GB);
- vLLM's Mamba state copies (int64 addresses and strides).

Under 2^32 bytes the cache holds ~548k tokens, so the largest context that works is ~524288 tokens; 1048576 tokens
need at least ~7.6 GB of cache (MTP's layer included; ~7.3 KB per token at the margin). The cause was found the
next day: [below](#1048576-tokens-2026-12-21).

## 1048576 tokens (2026-12-21)

**The cause:** logged further (4.2 against 4.4 GB, the same prompt), the embedding, its copy to the 4 streams and the
hyper-connections' input norm were identical, but the output of `hc_silu` (Triton; the SiLU of the low-rank down
projection) was all zeros at 4.4 GB, and garbage in the next chunk. It lay at `0x...58c0608000`, in the 2 MiB tail
of the KV cache's allocation: PyTorch's caching allocator rounds the 4395663360-byte cache up to 2 MiB
(`torch.xpu.memory_snapshot()`: one segment of 4397727744 bytes, the cache and an inactive 2064384-byte block), and
gave that block to the next tensors that fit, 4.396 GB from the start of the allocation. Intel's GPU compiler assumes
by default that no buffer is larger than 4 GiB and may address a pointer argument as a 32-bit offset from the start
of its allocation: `hc_silu` alone, with its output in such a tail, wrote nothing, and with
`-cl-intel-greater-than-4GB-buffer-required` it was correct. At 4.2 GB, the tail began 4.25 GB from the start, below
2^32. A simple Triton copy kernel wrote correctly to the same place: whether the compiler uses the 32-bit offset
depends on the kernel.

**The fix** ([`../vllm-intel`](../vllm-intel/README.md#buffers-larger-than-4-gib-2026-12-21)): vLLM's KV cache
allocation rounded up to 2 MiB on XPU, so that nothing else lands in its tail, and all Triton and OpenCL C kernels
built with that flag (`VLLM_XPU_LARGE_BUFFERS`, on by default), for the cache's own blocks above 4 GiB.
[`test_large_buffers.py`](../vllm-intel/kernels/test_large_buffers.py) checks `hc_silu` in the tail of a 4.4 GB
allocation. The server measurements below ran with the rounding and the OpenCL C kernels' flag, but with the Triton
kernels still from the cache without the flag: the hook's first version changed only the part of its cache key that
Triton's disk cache ignores (found by `test_large_buffers.py`, fixed before the commit). So the rounding alone fixed
the corruption, and Triton's kernels read and wrote the cache's blocks above 4 GiB correctly even without the flag
(the 1M retrieval below). With it, 4.4 GB: the checksums of layer 0 over three prompt chunks bit-identical to
4.2 GB's (were different from `hc_silu` on), the 6.4k code test 65.4 and 57.6 % draft acceptance (was 0 %).
With the Triton kernels also built with the flag, the 512k config ran within the noise of one run: chat 19.9,
6.4k 18.3, edits 25.6 t/s, prompts 242-258 t/s, an image 10.2 s (OpenCL C flag only: 20.0 / 19.2 / 25.7, 243-259;
without the fix: 20.1 / 18.9 / 25.8, 246-255), and the 1M config gave 63.9 % draft acceptance at 6.4k and the media
check 5/5 (the 1080p video 69 instead of 44 s, probably Triton compiling for its shapes after the new cache key).

**The 1M config** ([`config-qwen4-35b-a3b-1m.yaml`](config-qwen4-35b-a3b-1m.yaml)): the 512k config with 8.0 GB of
KV cache (1104589 tokens, 1.05 times 1048576) and 8 GiB of experts in RAM, with images and video. Measured with the
desktop and the Claude app open, the local image with the fix's files mounted:

| Test | Result |
|---|---|
| Idle after the start | 4.8 GB available |
| 6.4k code test (the check that showed the corruption) | 65.7 % draft acceptance (16.7 t/s); without the fix 0 % |
| Media check (image, repeated image, 4-s video, 1080p video, 2 images) | all 5 OK (without the fix, the 1080p video: "Register Register ...") |
| Prompt 14.8k / 6.4k tokens | 249.7 / 243.4 t/s |
| Chat (12 requests) | 16.8 t/s, 58.0 % draft acceptance |
| 6.4k / edits | 16.0 / 21.5 t/s |
| Retrieval at 1040719 tokens (`--depth 1040000 --lookups 16 --pairs 6`) | 16/16 single lookups; the 6 two-step lookups unanswered: the model began to reason ("Let me search for it ...") instead of answering, and the 24 answer tokens ran out (at 515k it answered and found 3/6). The first request with the whole prompt ~6560 s (~159 t/s); at least 2.7 GB of RAM left |
| RAM left available | at least 3.4 GB in the benchmarks |

Against the 512k config, 16-17 % slower in generation (chat 16.8 vs 20.0, 6.4k 16.0 vs 19.2, edits 21.5 vs 25.7),
from the 8 instead of 11 GiB of experts in RAM; prompts as fast. Use it for contexts beyond ~520k tokens.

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
| Qwen4-35B-A3B, BF16 KV (reference; 2026-12-07, 9.4k and 15.4k tokens) | 82/88 | | | | |
| Qwen4-35B-A3B, BF16 KV, `max-num-batched-tokens: 1024` (noise floor; 2026-12-08) | 84/88 | 78/88 | 0.028 | 0.89 | 10 of 572 |
| Qwen4-35B-A3B, FP8 KV (QSA layers) | 79/88 | 77/88 | 0.033 | 1.42 | 11 |
| Qwen4-35B-A3B, BF16 KV, the xe driver and the image of 2026-12-10, without MTP | 81/88 | 75/88 | 0.041 | 1.33 | 13 of 541 |
| The same again, compared with the previous row (noise floor) | 80/88 | 73/88 | 0.027 | 1.03 | 15 of 529 |
| The same with `max-num-batched-tokens: 1024`, compared with the same row (noise floor) | 81/88 | 77/88 | 0.026 | 0.92 | 11 of 538 |

The kernels are deterministic: another prefill chunk gave bit-identical logits, so the noise floor is zero and the
int8 cache's small loss is measurable (it also quantizes Q to int8 for DP4A, ~0.6 % relative error per score; see
[`attn.cl`](../vllm-intel/kernels/attn.cl)). The retrieval is the same, and the int8 cache halves the KV memory,
which is what lets the full contexts fit, and is faster at long contexts (26B-A4B's 32k questions: 231 vs. 312 s), so
the configurations keep it. Qwen3.6 was not compared with an FP16 KV cache (its 10 full-attention layers use
the same kernel).

Qwen4-35B-A3B is not deterministic across prefill chunks: another chunk size alone changed 10 of the 88 answers
(mean KLD 0.028), so its noise floor is far above the int8 cache's loss on Gemma 4, and the FP8 cache's difference
(0.033, 11 flips) is within it. The FP8 cache was rejected for its speed, not its quality
([above](#an-fp8-kv-cache-for-the-qsa-layers)).

On 2026-12-10, an identical repeat on the same server configuration changed as many answers as another chunk size, so
Qwen4-35B-A3B on this image is not deterministic at all. The xe driver with the fixes of the image is within that noise
in the retrieval and the changed answers. Its mean KLD from the reference of 2026-12-07 (0.041) is above the noise
runs' (0.026-0.028), so a small change is possible, from the driver or the fix of the PLE layer. MTP was off in these
runs.

The update of 2026-12-10 ([above](#vllm-v0350-and-a-newer-nightly-2026-12-10-to-2026-12-11)), the new image compared
with the old one, both with the int8 KV cache (Qwen4: BF16, without MTP):

| Model | Retrieval: old -> new | Answers identical | Mean KLD | Top-token flips |
|---|---|---|---|---|
| E4B | 81/88 -> 81/88 | 88/88 | 0.00027 | 0 |
| E2B | 76/88 -> 75/88 | 87/88 | 0.00037 | 1 |
| 26B-A4B | 72/88 -> 72/88 | 84/88 | 0.0039 | 4 of 592 |
| Qwen3.6-35B-A3B | 78/88 -> 78/88 | 88/88 | 0 | 0 |
| Qwen4-35B-A3B | 80/88 -> 82/88 | 79/88 | 0.023 | 9 of 572 |

Gemma 4's logits differ slightly, as a new PyTorch or compiler can cause; Qwen4's difference is within its noise floor.

On 2026-12-11, the implementation and the convolution of Qwen4 changed
([above](#qwen4-on-upstreams-xpu-implementation-2026-12-11)). With MTP on, the image before gave 76 of 88 answers
identical to the new one (mean KLD 0.040, 12 flips of 550), and a repeat of the new one 82 of 88 (0.018, 6 flips of 599).
So the answers changed a little more than the noise, as they should with a fixed layer; the scores are 81, 79 and 82.

On 2026-12-13, the fused hyper-connection projections and the split-K dense GEMV
([above](#cpu-and-gpu-time-of-the-ssd-config-2026-12-13)) against the unfused ops (`VLLM_XPU_HC_FUSED=0
VLLM_XPU_DENSE_GEMV_MIN_SG=0`), experts in RAM, MTP 2, retrieval at 8k and 14k, A B A B, each compared with the first A:

| Run | Retrieval | Answers identical | Mean KLD | Top-token flips |
|---|---|---|---|---|
| A1: unfused (reference) | 81/88 | | | |
| B1: fused | 82/88 | 79/88 | 0.025 | 9 of 551 |
| A2: unfused again (noise floor) | 82/88 | 77/88 | 0.028 | 11 of 586 |
| B2: fused | 83/88 | 80/88 | 0.028 | 8 of 631 |

The fused ops are within the noise.

## Not tried

See [`TODO.md`](TODO.md).

## Commands

```sh
# Start (stop llama.cpp or OpenVINO Model Server first)
docker compose -f ../llama-cpp-l14/docker-compose.yml stop
docker compose up -d
# Benchmark (from the root of the repository)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests generation prompt chat depth image --depth 6400 32000 --prompt-tokens 8192 --repeat 2 \
  --server-config vllm-l14/config-gemma-4-e4b-qat.yaml --label "..."
# Qwen4-35B-A3B: the qwen4 image, mem_limit 27g and its config in docker-compose.yml, then
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests generation prompt chat depth edit --depth 6400 --prompt-tokens 14800 --repeat 2 \
  --server-config vllm-l14/config-qwen4-35b-a3b.yaml --label "..."
# Qwen4-35B-A3B with 262144 tokens (config-qwen4-35b-a3b-262k.yaml): also at depth (3 prompts each, ~30 min), a prompt
# of the full context and retrieval at 250k tokens (each ~20-25 min; without --repeat 1, the prompt runs 3 times)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests depth --depth 32000 100000 --timeout 3000 --server-config vllm-l14/config-qwen4-35b-a3b-262k.yaml --label "..."
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests prompt --prompt-tokens 260644 --repeat 1 --timeout 5000 --server-config vllm-l14/config-qwen4-35b-a3b-262k.yaml \
  --label "..."
uv run -m agx_ai.benchmark.quality_http --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 250000 \
  --lookups 16 --pairs 6 --timeout 3000 --label "..."
# The default, Qwen4-35B-A3B with 524288 tokens (config-qwen4-35b-a3b-512k.yaml): as the 262k config, plus images and
# media (media_check.py --save once, then --load; see ../agx_ai/benchmark/README.md) and retrieval over the whole
# context (~50 min)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests prompt chat depth edit image --depth 6400 --prompt-tokens 14800 --repeat 2 \
  --server-config vllm-l14/config-qwen4-35b-a3b-512k.yaml --label "..."
uv run -m agx_ai.benchmark.quality_http --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 515000 \
  --lookups 16 --pairs 6 --timeout 5400 --label "..."
# The 1M config (config-qwen4-35b-a3b-1m.yaml): retrieval over the whole context (~2 h)
uv run -m agx_ai.benchmark.quality_http --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 1040000 \
  --lookups 16 --pairs 6 --timeout 10000 --label "..."
# The QSA kernels of the NVFP4 cache against upstream's (from the root of the repository; README.md of ../vllm-intel)
V=/opt/venv/lib/python3.14/site-packages/vllm/agx_intel
docker run --rm -m 12g --device /dev/dri --group-add $(getent group render | cut -d: -f3) -v vllm-intel-cache:/root/.cache \
  -e SYCL_CACHE_PERSISTENT=1 -e SYCL_CACHE_DIR=/root/.cache/sycl_cache -e TRITON_CACHE_DIR=/root/.cache/vllm/triton \
  -e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions -w $V --entrypoint python \
  ghcr.io/agenttix/agx-ai/vllm-intel:qwen4 test_qsa_nvfp4.py
```
