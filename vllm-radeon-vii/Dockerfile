# vLLM for gfx906 (Radeon VII, MI50, MI60): the base image of ../vllm-gfx906 (vLLM v0.33.0 of
# KIntegrated/vllm-gfx906-mobydick) with the fixes of vllm-gfx906.patch (see README.md):
# - exllama GEMM in column chunks for very large matrices (the lm_head), whose scratch buffer would otherwise take
#   1.4-2.4 GiB of the 16 GB,
# - native CPU KV offloading with expandable_segments,
# - no max_split_size_mb during the loading and the profile run (v0.33.0 sets it): the cache then filled the GPU, and
#   PyTorch's release of expandable_segments memory corrupted the weights of Qwen3.8-27B (NaN answers),
# - no empty_cache() on gfx906 with expandable_segments: vLLM empties the cache during its startup, and the release
#   corrupted Gemma 4's MTP drafter in 8 of 12 starts,
# - symmetric 8-bit GPTQ weights dequantized and multiplied with fp32 sums instead of exllama's fp16 ones, which
#   overflowed (NaN embeddings of the int8 Qwen3-Embedding-4B for short texts) or lost precision,
# - the sort-free top-k sampler skipped for an empty batch (Gemma 4's MTP crashed the engine),
# and with kernels.patch: the kernels of agx_gfx906 for attention over the int8 KV cache and for linear layers with a few
# tokens, bidirectional attention of embedding models with GEMMs, FP16 GEMMs of many tokens with tuned rocBLAS solutions
# (opt-in), attention of prompt chunks over an FP16 cache with heads of 128 (Qwen3-Embedding-4B) in HIP, larger tiles
# of the Triton attention for the other prompt chunks over an FP16 cache, less VRAM (the KV cache
# of Gemma 4's full-attention layers, RoPE tables, the embedding in RAM), and Gemma 4's MTP drafter in int4 with a
# reduced vocabulary; and with weights-in-ram.patch: Qwen3-VL's vision tower and token embedding in pinned RAM (opt-in)
# and exactly sized pinned RAM for the prefetch offloading.
# The build context is this directory, with ../agx_ai/vllm/patches as the context "patches".
# The fork itself now has the earlier fixes for the quantized embedding of the Qwen3.5/3.8 MTP module, the Triton
# attention backend (CommonAttentionMetadata._seq_lens_cpu) and the video loader of transformers 5.19.

# Built by ../.github/workflows/deploy-docker-vllm-radeon-vii.yml, which overwrites the tag when it rebuilds the same
# version: pin its digest here once it has been published (the summary of the workflow run shows it, as
# `:v0.33.0@sha256:...`). The workflow passes the digest of the base image that it has just rebuilt in the same run.
# This digest is that of run 49048896366 (2026-12-13), from which the published v0.33 images were built.
ARG BASE_IMAGE=ghcr.io/agenttix/agx-ai/vllm-gfx906-base:v0.33.0@sha256:24d9bf7aae44240cf3117fa41bcbc96871e2afd769da099796df45ffa845bdfb

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM ${BASE_IMAGE}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

# llm-compressor for the checkpoint scripts of ../agx_ai/vllm/quantize. It pins compressed-tensors 0.20.1, which
# replaces the 0.17.0 that this vLLM pins (see README.md).
# Their Triton kernels call CUDA's libdevice, which does not compile for AMD; tl.extra.libdevice has the same functions
# for both.
RUN uv pip install --no-cache -p /opt/vllm-venv/bin/python llmcompressor==0.15.0 \
    && cd /opt/vllm-venv/lib/python3.12/site-packages \
    && grep -rlF --include='*.py' tl.extra.cuda.libdevice compressed_tensors llmcompressor \
        | xargs sed -i 's/tl\.extra\.cuda\.libdevice/tl.extra.libdevice/g'

COPY vllm-gfx906.patch /tmp/vllm-gfx906.patch
RUN patch -p1 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/vllm-gfx906.patch \
    && rm /tmp/vllm-gfx906.patch

# The vision towers of Gemma 4 and Qwen3.8 on the CPU (GEMMA4_VISION_DEVICE=cpu, QWEN38_VISION_DEVICE=cpu), so that
# images and videos need no VRAM for them, see README.md.
COPY cpu_onednn.py /opt/vllm-venv/lib/python3.12/site-packages/vllm/model_executor/models/agx_cpu_onednn.py
COPY cpu_vision_gemma4.py /opt/vllm-venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_cpu_vision.py
COPY cpu_vision_qwen.py /opt/vllm-venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_vl_cpu_vision.py
COPY cpu-vision.patch /tmp/cpu-vision.patch
RUN patch -p1 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/cpu-vision.patch \
    && rm /tmp/cpu-vision.patch

# The kernels for gfx906 in HIP (agx_gfx906), compiled here, and the changes that use them. Triton's autotuner allocates a
# buffer of 256 MiB to clear the cache between its runs, which does not fit next to the model: 32 MiB are 8 times the L2
# cache of the Radeon VII.
COPY agx_gfx906 /opt/vllm-venv/lib/python3.12/site-packages/vllm/agx_gfx906
COPY kernels.patch /tmp/kernels.patch
RUN patch -p1 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/kernels.patch \
    && rm /tmp/kernels.patch \
    && cd /opt/vllm-venv/lib/python3.12/site-packages/vllm/agx_gfx906 \
    && for k in attn attn16 gemv; do \
        hipcc -O3 --offload-arch=gfx906 -std=c++17 -fPIC -shared -ffast-math -fhonor-infinities \
            -o libagx_$k.so $k.hip || exit 1; \
    done \
    && sed -i 's/cache_size = 256 \* 1024 \* 1024/cache_size = 32 * 1024 * 1024/' \
        /opt/vllm-venv/lib/python3.12/site-packages/triton/backends/amd/driver.py \
    && grep -q 'cache_size = 32 \* 1024 \* 1024' /opt/vllm-venv/lib/python3.12/site-packages/triton/backends/amd/driver.py

# The driver wipes mapped memory (expandable_segments) when the VRAM is almost full, e.g. while Triton's autotuner runs at
# the first start: vram_guard.c refuses the last 48 MiB (VRAM_GUARD_MIB).
COPY vram_guard.c /tmp/vram_guard.c
RUN gcc -O2 -Wall -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -o /usr/local/lib/libvram_guard.so \
        /tmp/vram_guard.c -ldl \
    && rm /tmp/vram_guard.c
ENV LD_PRELOAD=/usr/local/lib/libvram_guard.so

# The fork leaves the output buffer of the Gated DeltaNet layers uninitialized in decode steps on gfx906 (a 3 us/layer
# shortcut), which changed Qwen3.8-27B's answers: retrieval 35/44 instead of 41/44, mean KLD 0.073 against v0.30. With
# the zero fill, the answers are identical to v0.30's (KLD 0.0006). See README.md.
ENV GFX906_GDN_EMPTY_CORE_OUT=0

# The fork's top-k sampler for k <= 64 (torch.topk over the vocabulary instead of a sort, with two host syncs per step)
# made Gemma 4 26B-A4B with its default top-k 64 generate at 111 instead of 163 t/s; vLLM's Triton top-k (as in v0.30)
# is as fast as greedy decoding. See README.md.
ENV VLLM_GFX906_SORT_FREE_SMALL_K=0

# ROCm's profiler hooks into every PyTorch process, and leaves signals without an interrupt in the event loop of ROCm 7.14's
# HSA runtime, which then polls with a full CPU core from the start, also while idle (ROCm/rocm-systems#12674; README.md).
# The torch profiler needs it for the GPU's kernels: ROCPROFILER_REGISTER_ENABLED=1.
ENV ROCPROFILER_REGISTER_ENABLED=0

# Weights in RAM (weights-in-ram.patch): the vision tower and the token embedding of Qwen3-VL's embedding and reranker
# models in pinned RAM (VLLM_STREAM_VISION_TOWER=1, VLLM_EMBED_TOKENS_UVA=1; ../vllm-radeon-vii-embedding/config-*-ram.yaml)
# with streamed_tower.py of ../agx_ai/vllm/patches (the build context "patches": docker build --build-context
# patches=agx_ai/vllm/patches vllm-radeon-vii), and pinned RAM of exactly the size of each weight for vLLM's prefetch
# offloading (empty_pinned of v0.35; PyTorch's allocator rounds up to the next power of two: 8.9 instead of ~4.3 GB for
# a 2B model).
COPY --from=patches streamed_tower.py /opt/vllm-venv/lib/python3.12/site-packages/vllm/model_executor/models/
COPY weights-in-ram.patch /tmp/weights-in-ram.patch
RUN patch -p1 --fuzz 0 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/weights-in-ram.patch \
    && rm /tmp/weights-in-ram.patch

# The compute units of a process switched at run time by a neighbour's load (cu_switch.c, preloaded only where it is
# configured: ../vllm-radeon-vii-embedding/docker-compose.ram.yml, next to Mistral 5 Nano's experts).
COPY cu_switch.c /tmp/cu_switch.c
RUN gcc -O2 -Wall -shared -fPIC -I/opt/rocm/include -o /usr/local/lib/libcu_switch.so /tmp/cu_switch.c -ldl -lpthread \
    && rm /tmp/cu_switch.c

# /rerank and /score keep the order of the images and texts of a document (score-order.patch): v0.33 put all images before
# the texts. vLLM v0.35.0 has a fix of its own (vllm-project/vllm#67058), so this patch can go with the update.
COPY score-order.patch /tmp/score-order.patch
RUN patch -p1 --fuzz 0 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/score-order.patch \
    && rm /tmp/score-order.patch

# The first start of a configuration compiles the kernels in a process of its own (README.md), once per image build.
COPY --chmod=755 vllm_serve_warm.py /usr/local/bin/vllm-serve-warm
RUN date +%s%N > /usr/local/share/agx-build-id
