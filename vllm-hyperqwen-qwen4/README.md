# Shared image of the HyperQwen configurations of Qwen4-35B-A3B

The image `ghcr.io/agenttix/agx-ai/vllm-hyperqwen-qwen4`: the Qwen4 track of
[HyperQwen](https://github.com/syv-ai/HyperQwen/tree/main/qwen4) (its image of the commit `5db33c8`, 2026-12-14, vLLM
0.35.0rc1.dev241 with HyperQwen's patches, pinned by digest in the [`Dockerfile`](Dockerfile)) with the additions below.
This directory has only the files that these configurations share:

| Configuration | Hardware |
|---|---|
| [`../vllm-rtx3090-hyperqwen-qwen4`](../vllm-rtx3090-hyperqwen-qwen4/README.md) | RTX 3090, with the experts of some layers on the Radeon VII |
| [`../vllm-rtx-a4000-hyperqwen-qwen4`](../vllm-rtx-a4000-hyperqwen-qwen4/README.md) (`tp2`, `tp2-embedding`, `tp2-1m`) | two RTX A4000 with tensor parallelism |

Their settings, results and experiments are in their own directories. A change here affects both of them: keep each addition
off by default, and keep it compatible with one and with two GPUs. Until 2026-12-22 each configuration had a Dockerfile of its
own.

## Additions to HyperQwen's image

| Addition | Enabled with | RTX 3090 | RTX A4000 | Files |
|---|---|---|---|---|
| The vision tower on the GPU with its weights in RAM, on the Radeon VII's vision service or on the CPU, with its inputs on the CPU | `QWEN38_VISION_DEVICE=stream`, `rvii` or `cpu` | `stream` | `stream` | [`cpu_vision.py`, `streamed_vision.py`](../agx_ai/vllm/hyperqwen), [`hyperqwen-rvii.patch`](hyperqwen-rvii.patch) |
| Images and videos encoded before the request reaches the engine | `QWEN38_VISION_DEVICE=rvii` | optional | no | [`vision_prefetch.py`](../agx_ai/vllm/hyperqwen/vision_prefetch.py), `hyperqwen-rvii.patch` |
| The finished embeddings of images and videos kept in RAM until the prompt is computed | `VLLM_ENCODER_OUTPUTS_CPU=1` | no | yes | `hyperqwen-rvii.patch` |
| The routed experts of some layers on the Radeon VII (needs one GPU, TP 1) | `QWEN4_RVII_LAYERS` | layers 0-4 | no | `rvii.py` ([`rvii.patch`](rvii.patch), the version of 2026-12-11 of [`../agx_ai/vllm/patches/qwen4_exp/rvii.py`](../agx_ai/vllm/patches/qwen4_exp/rvii.py)), `hyperqwen-rvii.patch` |
| Fewer draft tokens per request with more requests at once | `AGX_SPEC_STEP_TOKENS` | 16 | no | [`step_budget.py`](../agx_ai/vllm/hyperqwen/step_budget.py), `hyperqwen-rvii.patch` |
| The threaded reader of the n-gram table on the SSD | `LOW_RAM=1` and `VLLM_PLE_DIRECT_IO=1` | no (the table is in RAM) | yes | [`ple_rows.py`](../agx_ai/vllm/patches/ple_rows.py), [`ple_rows.cpp`, `ple_rows_gpu.cu`](../vllm/patches), [`hyperqwen-qwen4-ple-rows.patch`](hyperqwen-qwen4-ple-rows.patch) |

`py-spy` is installed too. The patches apply in this order: `rvii.py`, `hyperqwen-rvii.patch`,
`hyperqwen-qwen4-ple-rows.patch`.

## Commands

Built by
[`../.github/workflows/deploy-docker-vllm-hyperqwen-qwen4.yml`](../.github/workflows/deploy-docker-vllm-hyperqwen-qwen4.yml)
with the tags `latest` and `5db33c8` (HyperQwen's commit of the base image; change the tag in the workflow and in
`../vllm-rtx-a4000-hyperqwen-qwen4/docker-compose.yml` together with the base image).
Locally, from the root of the repository:

```sh
docker build -f vllm-hyperqwen-qwen4/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-hyperqwen-qwen4 .
```
