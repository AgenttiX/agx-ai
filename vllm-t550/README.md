# vLLM on the NVIDIA T550 Laptop GPU

> [!IMPORTANT]
> In Windows, set **Settings -> System -> Power mode** to **Best performance**. It raises the GPU power limit from
> 20 W to 30 W, and lets the CPU raise its frequencies and fan speed properly.

vLLM configurations for Gemma 4 E4B, E2B and 26B-A4B QAT and Qwen4-35B-A3B on the NVIDIA T550 Laptop GPU (4 GB,
Turing TU117) under Docker Desktop with WSL 2 on Windows: [`docker-compose.yml`](docker-compose.yml) with
[`config-gemma-4-e4b-qat.yaml`](config-gemma-4-e4b-qat.yaml) (**the default**),
[`config-gemma-4-e2b-qat.yaml`](config-gemma-4-e2b-qat.yaml),
[`config-gemma-4-26b-a4b-qat.yaml`](config-gemma-4-26b-a4b-qat.yaml) or
[`config-qwen4-35b-a3b.yaml`](config-qwen4-35b-a3b.yaml) (both with their MoE experts in RAM; Qwen4 also with an NVFP4
KV cache, [`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml)), selected with its volume line. The image is [`../vllm`](../vllm/README.md)'s (vLLM v0.36.0), whose
[`v0.36.patch`](../vllm/v0.36.patch) has the Turing, Gemma 4 and Qwen4 changes these need. The benchmark results of this computer are saved with the hostname `t550`.

The same port as [`../llama-cpp-t550`](../llama-cpp-t550/README.md) (9931): only one of them fits on the GPU at a
time. **vLLM is faster than llama.cpp for all three Gemma 4 models**, with at least as much context:

- **E4B:** chat 30-34 % faster, prompts 2.6-2.8 times as fast.
- **E2B:** chat 19-22 % faster, prompts 3.4-3.8 times as fast.
- **26B-A4B:** chat about 2 times as fast, prompts more than 4 times as fast.

Qwen4-35B-A3B has not been tried with llama.cpp on this laptop. llama.cpp remains the choice for Qwen3.5, and it starts
in seconds instead of minutes.

The measurements behind the settings, with the earlier configurations, are in [`changelog.md`](changelog.md), and the
next tasks in [`TODO.md`](TODO.md).

## Summary (2026-12-29)

GPU power limit 30 W ("best performance" power mode). tg = generation, pp = prompt processing; "chat" = the chat test of
[`bench_http.py`](../agx_ai/benchmark/README.md), the realistic generation speed with MTP. The numbers are with vLLM v0.36.0
([in the changelog](changelog.md#vllm-v0360-and-4352-token-prefill-chunks-2026-12-29)), except for Gemma 4's at 64k and the row
without async scheduling, which are older. The speeds vary by 10-20 % with the temperature of the laptop, and more with a nearly empty
battery: use a charger that keeps up with the load.

| Model | Context | VRAM (peak) | RAM (pinned) | tg: chat / at 16k / at 32k / at 64k | pp: 4096 tokens / at 16k / at 32k / at 64k | Notes |
|---|---|---|---|---|---|---|
| Gemma 4 E4B QAT W4A16, int8 embeddings, int4 lm_head, MTP 3 (the default) | 71680 | 3665-3719 MiB | 4.2 GiB | **54.1-55.0 / 43.4 / 37.9 / 28.8-30.4** t/s | **729-743 / 639 / 559 / 417-450** t/s | Images (1280x960: 1.4-1.5 s to the first token), audio (6 s in 1.4-1.9 s) and video (4 s in 5.3-7.1 s), with the towers' weights in RAM. **Faster than llama.cpp** (30 W, 69632 tokens: 39.5 / 32.3 t/s, pp 262 / 210 t/s) |
| Gemma 4 E2B QAT W4A16, int8 embeddings, int4 lm_head, MTP 2 | 131072 (the model's maximum) | 3397-3473 MiB (v0.35.0: 3881 MiB in the first start with an empty compile cache) | 2.6 GiB | **81.5-83.4 / 67.6 / 57.6 / 53.6** t/s | **2787-2846 / 2095 / 1622 / 1107-1132** t/s | Images (1280x960: 0.95 s to the first token), audio (6 s in 0.9-1.1 s) and video (4 s in 3.7-5.3 s), with the towers on the GPU. **Faster than llama.cpp** (the same context, natively: 67.3 / 51.5 / 41.5 / 30.5 t/s, pp 835 / 606 / 451 / 294 t/s) |
| Gemma 4 26B-A4B QAT q4_0 (bit-exact from Google's GGUF), int4 embedding and lm_head, experts in RAM, no MTP | 86016 | 3283-3313 MiB | 12.6 GiB | **16.9 / 16.0 / 15.1 / 13.2-14.6** t/s | **388 / 318 / 266 / 210** t/s | Images (1280x960: 4.7-5.0 s to the first token) and video of up to 24 frames (4 s in 17.5-20.5 s), with the tower's weights in RAM; up to 4 requests at once. **Faster than llama.cpp** (natively, 20 W, 73728 tokens, MTP 2: chat 6.2-7.9 t/s, pp 87-92 / 82 t/s) |
| The same without async scheduling (commented-out lines in the configuration) | 106496 | 3905 MiB | 11.6 GiB | 15.1 / 14.5 / 14.0 / 13.1 t/s | 361-386 / 277-299 / 229 / 168-182 t/s | 20k tokens more context for ~10 % slower generation than with async scheduling on the same day (2026-11-30, text only) |
| Qwen4-35B-A3B, int4 (group 32) from the official FP8 checkpoint, experts in RAM, n-gram (PLE) table on the SSD, FP8 KV cache, no MTP | **143360** | 3721 MiB | 13.5 GiB (+3.8 GiB pageable) | **16.1 / 16.9 / 16.3 / 15.9** t/s | **385 / 340 / 329 / 308** t/s | Text only. Uses ~20.4 GiB of the WSL 2 VM's RAM. Chat 13.4-18.7 t/s in all servers since 2026-12-22, for an unknown reason |
| The same with an NVFP4 KV cache ([`config-qwen4-35b-a3b-nvfp4.yaml`](config-qwen4-35b-a3b-nvfp4.yaml)) | **245760** | 3723 MiB | the same | **16.0 / 16.5 / 16.3 / 16.4** t/s; 15.5 at 178k (v0.35.0) | **379 / 342 / 323 / 310** t/s; a prompt of 231k tokens takes ~16 min | 71 % more context for a small loss of quality (mean KLD 1.3-2.4 times the noise floor, retrieval 76-79 vs. 77-80 of 88; 38 of 44 at 231k tokens) |

**Quality:** the CUDA-core kernels answered all 88 retrieval questions at 9k and 32k tokens as vLLM's own kernels did
(E4B, mean KL divergence 0.00026), and 26B-A4B's retrieval scores agree with llama.cpp's within the noise up to 91k
tokens. At 33k tokens, E4B answered 37, E2B 38 and 26B-A4B 39 of 44 retrieval questions (2026-12-29; 40 with v0.35.0), and Qwen4-35B-A3B 38 at 135k. Qwen4-35B-A3B's
int4 hyper-connections cost measurable quality at long contexts (mean KLD 6 times the noise floor
at 24k tokens, the same retrieval score), but with BF16 ones only 32768 tokens of context fit
([in the changelog](changelog.md#quality-of-the-int4-hyper-connections)). Not measured: the quality of E2B against E4B,
and E2B with llama.cpp on this GPU.

## Hardware and software

| Component | |
|---|---|
| OS | Windows 11 25H2 (build 26200), Docker Desktop (CLI plugin 4.100.1, engine 29.9.3) with the WSL 2 backend (WSL 3.0.5, kernel 6.18) |
| CPU | Intel Core i7-1260P (Alder Lake, 4 performance + 8 efficiency cores, 16 threads) |
| RAM | 32 GB DDR4-3200 (2 x 16 GB SO-DIMM, dual channel); the WSL 2 VM gets up to 23.5 GiB of it with [`.wslconfig`](.wslconfig) (`memory=24GB` since 2026-12-06 for Qwen4-35B-A3B, 23.5 GiB; `memory=18GB` before; 15.5 GiB by default) |
| NPU | none |
| iGPU | Intel Iris Xe Graphics (96 EU, shares the system RAM), drives the display |
| dGPU | NVIDIA T550 Laptop GPU: Turing TU117 (sm_75, no tensor cores), 4 GB GDDR6 (64-bit, 96 GB/s), PCIe link x4 (gen 4), driver 596.52 (CUDA 13.2) |
| dGPU power limit | 20 W in the "balanced" power mode of Windows, 30 W in "best performance" (stated per result) |

## Optimizations in use

The variables are in [`docker-compose.yml`](docker-compose.yml), the rest in the configurations, each with comments on
the reasons.

- **Kernels for the CUDA cores**, as this GPU's tensor-core instructions run at only ~0.4 TFLOPS: the int4 linear layers
  and MoE experts (`VLLM_DP4A_W4A8`), the attention over the int8 KV cache (`VLLM_CUDA_CORE_ATTN`), the vision and audio
  towers (`VLLM_CUDA_CORE_TOWER`, `VLLM_CC_GEMM_HALF2`), and Qwen4's QSA attention, Gated DeltaNet prefill
  (`VLLM_GDN_RECURRENT_PREFILL`) and FP16 linear layers (`VLLM_CUDA_CORE_LINEAR`)
  ([in the changelog](changelog.md#cuda-core-kernels-2026-11-27)).
- **The MoE experts in RAM** (26B-A4B, Qwen4): decode computes the selected ones on the CPU with 8 threads
  (`VLLM_DP4A_CPU_MOE`, with software prefetches: `VLLM_DP4A_CPU_MOE_PREFETCH`), prefill copies all of them to the GPU over PCIe, and prefills of up to 512 tokens are split
  between the two ([in the changelog](changelog.md#prefills-split-between-the-gpu-and-the-cpu)).
- **The fast prefill of the KV-shared layers** (`kv-sharing-fast-prefill`; E4B, E2B): prompts 1.6-2.9 times as fast
  ([in the changelog](changelog.md#fast-prefill-of-the-kv-shared-layers-2026-12-02)).
- **Qwen4's n-gram rows** read from the SSD with direct I/O by a thread, while the GPU computes the first layers
  (`VLLM_PLE_DIRECT_IO`; [in the changelog](changelog.md#the-n-gram-rows-2026-12-09)).
- **MTP** with 3 drafted tokens for E4B and 2 for E2B. Not for 26B-A4B, where it is slower, as the CPU's work grows with
  each verified token ([in the changelog](changelog.md#speculative-decoding-not-used)), and not for Qwen4, where it gains
  nothing ([in the changelog](changelog.md#mtp-with-qwen4-35b-a3b-2026-12-22)).

## Checkpoints

The checkpoints are built locally and loaded from the Docker volume `vllm-t550-models`: ext4 in the WSL 2 VM, read 3-6
times as fast as a bind mount of a Windows folder (9P, ~100 MB/s).

### Gemma 4 E2B and E4B

Google's int4 QAT checkpoints in compressed-tensors format (`google/gemma-4-E2B-it-qat-w4a16-ct`, 7.9 GB, and
`google/gemma-4-E4B-it-qat-w4a16-ct`, 11 GB) have the linear layers in int4 (group size 32), but the token embedding,
the lm_head and the per-layer embedding (PLE) in BF16.
[`../agx_ai/vllm/quantize/gemma4_ct_embedding.py`](../agx_ai/vllm/quantize/gemma4_ct_embedding.py)
quantizes them (round-to-nearest) and copies everything else, in the image (a few minutes per model, the PLE in chunks so
that it fits the RAM of the WSL 2 VM):

```sh
docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/models \
    -e HF_HUB_OFFLINE=1 --entrypoint quantize_gemma4_ct_embedding.py ghcr.io/agenttix/agx-ai/vllm:v0.36 \
    --repo google/gemma-4-E2B-it-qat-w4a16-ct --embed-bits 8 --lm-head-bits 4 --ple-bits 8 \
    --out /models/gemma-4-E2B-it-qat-w4a16-ct-embed8-head4-ple8
docker run ... --repo google/gemma-4-E4B-it-qat-w4a16-ct --embed-bits 8 --lm-head-bits 4 --ple-bits 8 \
    --out /models/gemma-4-E4B-it-qat-w4a16-ct-embed8-head4-ple8
```

Then copy them into the Docker volume (~2 min):

```sh
for m in gemma-4-E2B-it-qat-w4a16-ct-embed8-head4-ple8 gemma-4-E4B-it-qat-w4a16-ct-embed8-head4-ple8; do
    uv run -m agx_ai.utils.hf_volume ~/.cache/vllm-models/$m vllm-t550-models
done
```

| Model | Checkpoint | On the GPU | In pinned RAM (UVA) |
|---|---|---|---|
| E2B | 4.68 GiB | linear 0.97 GiB, lm_head int4 0.19 GiB, vision and audio towers 0.9 GiB | embedding 0.38 GiB, PLE 2.22 GiB |
| E4B | 6.63 GiB | linear 2.05 GiB, lm_head int4 0.32 GiB | embedding 0.63 GiB, PLE 2.67 GiB, vision and audio towers 0.88 GiB |

The vision and audio towers are copied unchanged (BF16) and run in FP16. The MTP drafters
(`google/gemma-4-E{2,4}B-it-qat-q4_0-unquantized-assistant`, 0.18 GB) are downloaded from Hugging Face and copied into
the volume too, from the Hugging Face cache:

```sh
for r in E2B E4B; do
    m=gemma-4-$r-it-qat-q4_0-unquantized-assistant
    uv run -m agx_ai.utils.hf_volume google/$m vllm-t550-models --name $m
done
```

The PLE must be int8: vLLM creates it on the GPU before it is offloaded, and in BF16 (4.4 GiB for E2B) it does not
fit even for that moment. An int8 lm_head for E4B would take 0.32 GiB of its KV cache.

### Gemma 4 26B-A4B

Built by [`../agx_ai/vllm/repack/gemma4_qat.py`](../agx_ai/vllm/repack/gemma4_qat.py) (14.7 GiB): all linear weights
bit-exact from Google's QAT Q4_0 GGUF, the embedding and the lm_head in int4 (the int4 embedding leaves 0.37 GB more RAM
than int8). It writes shards of 2 GiB (`--shard-gib`), so that it runs in the WSL 2 VM:

```sh
docker run --rm -v ~/.cache/huggingface/hub:/root/.cache/huggingface/hub -v ~/.cache/vllm-models:/out \
    --entrypoint repack_gemma4_qat.py ghcr.io/agenttix/agx-ai/vllm:v0.36 \
    --embed-bits 4 --lm-head-bits 4 --out /out/gemma-4-26B-A4B-it-qat-q4_0-ct-embed4-head4
```

Then copy it into the Docker volume (~3 min):

```sh
uv run -m agx_ai.utils.hf_volume ~/.cache/vllm-models/gemma-4-26B-A4B-it-qat-q4_0-ct-embed4-head4 vllm-t550-models
```

On the GPU: attention, the shared MLP, the routers and the lm_head (1.69 GiB). In pinned RAM (UVA): the experts
(11.2 GiB, 128 per layer, 8 active, 3.35 MB each), the embedding and the vision tower (1.0 GiB in FP16).

### Qwen4-35B-A3B

[`../agx_ai/vllm/quantize/qwen4_dp4a.py`](../agx_ai/vllm/quantize/qwen4_dp4a.py) builds it from the official
`Qwen/Qwen4-35B-A3B-FP8` (60 GB, the routed experts in FP8 blocks of 128 x 128, the rest BF16), without calibration:
int4 with group size 32 and the scale of least squared error per group for the experts (dequantized from FP8), the
attention, Gated DeltaNet, shared-expert and hyper-connection projections, the lm_head and the embedding; the PLE
table stays FP8 (20.5 GB). The result (39 GiB) is written into the Docker volume `vllm-t550-models`, as vLLM reads the
PLE table's rows at random while serving (`engram-config: {"disk_offload": true}`), which would be slow over the 9P
bind mount of Windows (the command is in the script). It takes 1.35 GiB of VRAM: the dense projections, the shared
experts, the routers, the QSA indexer and the int4 lm_head.

The T480's checkpoint is processreap's GPTQ (with calibration) regrouped to group 32
([`../agx_ai/vllm/convert_qwen4_gptq_dp4a.py`](../agx_ai/vllm/convert_qwen4_gptq_dp4a.py)), with its PLE table in
FP16 (41 GB). This one keeps the PLE table in FP8 as Qwen ships it, which halves its disk reads and its size. With the
same FP8 table, the GPTQ weights were neither faster nor better here
([in the changelog](changelog.md#the-gptq-checkpoint-of-qwen4-35b-a3b-2026-12-23-not-adopted)).

## Context and memory

The KV cache is set explicitly (`kv-cache-memory-bytes`), as the free VRAM that CUDA reports is wrong under Windows
([below](#gpu-memory-under-windows)):

| Model | KV cache | Tokens | Limited by |
|---|---|---|---|
| E4B | 0.64 GB, int8 | 72036 | The VRAM: 0.65 GB with 512-token chunks peaked at 3867 MiB. Prefill chunks of 256 tokens, as the sliding-window layers reserve two chunks |
| E2B | 0.52 GB, int8 | 146979 | The model's maximum |
| 26B-A4B | 1.45 GB, int8 | 86974 (107682 without async scheduling) | The VRAM: with 1.5 GB, prompts fell to 141 t/s |
| Qwen4-35B-A3B | 1.8 GB, FP8 | 150280 | The VRAM |
| Qwen4-35B-A3B | 1.8 GB, NVFP4 | 258800 | The VRAM |

**RAM:** the WSL 2 VM gets 24 GB with [`.wslconfig`](.wslconfig), which Qwen4-35B-A3B needs (~20.4 GiB used, Windows
keeps ~8 GB); 18 GB is enough for 26B-A4B (16.2 GiB used). Install it with
[`install-wslconfig.ps1`](install-wslconfig.ps1). Before starting either of the two, close large Windows applications
([`../llama-cpp-t550/free-ram.ps1`](../llama-cpp-t550/free-ram.ps1)) and other containers, and do not start other
containers alongside them: the VM ran out of memory that way.

**Pinned RAM:** Windows lets the WSL 2 VM pin only ~15 GiB in all, less than Qwen4's 16.9 GiB of experts. So
`VLLM_UVA_PIN_MAX_GB` (13.5) keeps the experts of the last 9 of its 40 layers in pageable RAM
([in the changelog](changelog.md#pinned-ram-under-windows)).

### GPU memory under Windows

CUDA reports only ~3.2 GiB of the 4 GiB as free, both natively and in WSL 2. This is the budget of the Windows driver
(WDDM), not a limit. Measured in WSL 2 (allocate, touch, then read all of it):

| Allocated by one process | Read bandwidth |
|---|---|
| up to 3712 MiB | 87 GiB/s (in VRAM) |
| 3840 MiB | 70 GiB/s (WDDM starts to page to system RAM) |
| 4352 MiB | 30 GiB/s |
| same, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | fails at 3456 MiB: "CUDA driver error: device not ready" |

- `gpu-memory-utilization` is 0.78, as vLLM refuses to start with its default of 0.9.
- `expandable_segments`, used by the other vLLM configurations of this repository, must stay off.
- Keep the peak below ~3870 MiB: above it, WDDM pages to system RAM, and Windows froze once.

### After an image update with Qwen4

The first start with a new image compiles its kernels, which takes ~7 min longer, before the weights fill the RAM. An
image from before 2026-12-23 compiles three of them after the weights, which can thrash for hours: pull the current one ([in the changelog](changelog.md#the-kernels-compiled-before-the-weights-2026-12-23)).

## Commands

```sh
# Start (stop llama.cpp first); the first start also compiles the kernels
docker compose -f ../llama-cpp-t550/docker-compose.yml stop
docker compose up -d
# After changing the number of drafted tokens (MTP) or the adaptive verification: clear the torch.compile cache, which
# ignores these settings (otherwise the server crashes with "incorrect fake kernel")
docker compose run --rm --entrypoint rm vllm -rf /root/.cache/vllm/torch_compile_cache
# Benchmark (from the root of the repository)
uv run -m agx_ai.benchmark.bench_http --env-file llama-cpp/llama-cpp.env --no-embedding \
  --tests prompt chat depth image --prompt-tokens 4096 --depth 16000 32000 64000 \
  --server-config vllm-t550/config-gemma-4-e4b-qat.yaml --label "..."
uv run -m agx_ai.benchmark.quality_http --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 8000 32000 \
  --label "..."
```
