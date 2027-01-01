# Shared image of the Mistral 5 Nano (NemoChonk 95B-A7B) configurations

The image `ghcr.io/agenttix/agx-ai/vllm-mistral5`: [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview)
for [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), ported to Ampere GPUs, with the
experts that do not fit in the VRAM in RAM. This directory has only the files that these configurations share:

| Configuration | Hardware |
|---|---|
| [`../vllm-rtx3090-mistral5`](../vllm-rtx3090-mistral5/README.md) | RTX 3090, with the Radeon VII as a second GPU for the experts |
| [`../vllm-rtx-a4000-mistral5`](../vllm-rtx-a4000-mistral5/README.md) | two RTX A4000 with tensor parallelism |

Their settings, results and experiments are in their own directories. A change here affects both of them: keep it compatible
with one and with two GPUs, and with the CPUs of both computers (Zen 2, `-march=znver2`).

| Path | Contents |
|---|---|
| [`Dockerfile`](Dockerfile), [`Dockerfile.dockerignore`](Dockerfile.dockerignore) | the image |
| [`nemochonk.patch`](nemochonk.patch) | the changes to the fork's own files |
| [`experts/`](experts) | the CPU expert server, the CUDA kernels and the expert ranking |
| [`draft_vocab.txt`](draft_vocab.txt) | the token ids of the MTP head's drafts, the most frequent first |
| [`usage/`](usage) | the expert counts that the ranking comes from (not in the image) |
| [`../agx_ai/vllm/nemochonk`](../agx_ai/vllm/nemochonk) | the Python modules |

The Radeon VII's worker ([`../vllm-rtx3090-mistral5/rvii_experts`](../vllm-rtx3090-mistral5/rvii_experts/README.md)) is an image of its own,
which uses `rvii.h`, `rvii_prompt.h`, `layout.h` and `rankings.json` of `experts/`. Both images have to be of the same version:
a change of these files builds both.

## Image

[`Dockerfile`](Dockerfile) (built by [`../.github/workflows/deploy-docker-vllm-mistral5.yml`](../.github/workflows/deploy-docker-vllm-mistral5.yml)):

- Base: vLLM v0.36.0 (since 2027-01-01), which is 24 commits after the commit that the fork is based on (`5443de9`, 2026-12-15). v0.36.0
  itself does not have the model. The fork (pinned commit `16916ca`, by NickLucche of Mistral; the model card on Hugging Face links to
  the repository) differs from its base only in Python, `mistral_common` (2.0.0rc1) and the FlashMLA version (new kernels for
  Blackwell only). The build computes the difference of the two Python packages and applies it to the image's as a patch; the
  compiled extensions stay.
- Tags: `v0.36` is this Dockerfile. `latest` is the last build on the nightly image of `5443de9`, which the RTX A4000s use until they
  have been tested with `v0.36`; it is no longer built.
- [`nemochonk.patch`](nemochonk.patch) (the fork's files):
  - the MoE blocks' routed experts by `agx_experts.py` instead of vLLM's fused MoE (no expert weights are loaded to the
    GPU), no side stream for them;
  - Ampere: sparse MQA on capability 8 (the Triton kernels), the MXFP4 config's minimum capability 80, int8 instead of
    FP8 in the KV cache writer and reader and in the indexer's key cache (Triton has no E4M3 on Ampere), the indexer of
    `agx_indexer.py` instead of DeepGEMM's, no DeepGEMM schedule on Ampere;
  - the token embedding registered for `agx_ampere.py`, which moves it to pinned RAM (1.5 GiB less VRAM);
  - the vision tower registered for `agx_vision.py`, which keeps the weights of its layers in pinned RAM;
  - the models registered for `agx_int8.py` (`logits_processor.py`: the int8 lm_head's FP32 logits), the MTP head's
    logits through `agx_draft.py`, the decode steps' recurrence through `agx_gdp.py`.
- [`../agx_ai/vllm/nemochonk`](../agx_ai/vllm/nemochonk) (copied next to the fork's model):
  - `agx_experts.py`: the experts' module, the loading from the checkpoint's shards (memory-mapped), and a reference in
    PyTorch (`NEMOCHONK_REFERENCE=1`: slow, exact);
  - `agx_offload.py`: the fast path ([in the RTX 3090's README](../vllm-rtx3090-mistral5/README.md#the-experts));
  - `agx_indexer.py`, `agx_ampere.py`: the indexer and the int8 stand-in for FP8;
  - `agx_int8.py`, `agx_draft.py`, `agx_gdp.py`: the int8 dense layers, the draft vocabulary and the recurrence of
    decode steps ([in the RTX 3090's changelog](../vllm-rtx3090-mistral5/changelog.md#kernels-2026-12-18));
  - `agx_vision.py`: the vision tower streamed from RAM ([in the RTX 3090's README](../vllm-rtx3090-mistral5/README.md#images-2026-12-18)).
- [`experts/`](experts) (compiled into `/opt/nemochonk/libexperts.so` at the build): the CPU kernel
  ([`expert_kernel.h`](experts/expert_kernel.h)), the CPU server ([`server.cpp`](experts/server.cpp)), the CUDA bridge
  ([`bridge.cu`](experts/bridge.cu)), the indexer's kernels ([`indexer.cu`](experts/indexer.cu)), the expert ranking
  ([`rankings.json`](experts/rankings.json), from [`usage/`](usage)), and a benchmark of the CPU server through the
  decode steps' doorbell ([`bench_server.cpp`](experts/bench_server.cpp), copied into the image but not compiled: its header has the build
  command; one server per GPU with `;` as in `NEMOCHONK_CPUS`).

## Commands

From the root of the repository:

```sh
docker build -f vllm-mistral5/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-mistral5:v0.36 .
```

The environment variables of the image (`NEMOCHONK_*`) are listed in
[`../vllm-rtx3090-mistral5/README.md`](../vllm-rtx3090-mistral5/README.md#commands).
