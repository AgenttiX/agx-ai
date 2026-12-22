# HyperQwen's Qwen4 image (https://github.com/syv-ai/HyperQwen/tree/main/qwen4, commit 5db33c8, vLLM 0.35.0rc1.dev241 with
# its patches) for Qwen4-35B-A3B, shared by ../vllm-rtx3090-hyperqwen-qwen4 (one RTX 3090, with a Radeon VII) and
# ../vllm-rtx-a4000-hyperqwen-qwen4 (two RTX A4000 with tensor parallelism). What it adds is off by default and enabled
# with environment variables; without them it behaves as HyperQwen's image. See README.md.
# - hyperqwen-rvii.patch: the hooks of the modules below.
#   - The vision tower outside vLLM's memory (QWEN38_VISION_DEVICE): on the GPU with its weights in RAM (stream), on the
#     Radeon VII's vision service (rvii) or on the CPU (cpu); cpu_vision.py and streamed_vision.py, and vision_prefetch.py
#     for encoding before the request reaches the engine (rvii). The embeddings stay in RAM with VLLM_ENCODER_OUTPUTS_CPU=1.
#   - The routed experts of some layers on the Radeon VII (QWEN4_RVII_LAYERS): rvii.py, taken from
#     ../vllm-rtx3090-qwen4/qwen4.patch.
#   - Fewer draft tokens per request with more requests at once (AGX_SPEC_STEP_TOKENS): step_budget.py.
# - hyperqwen-qwen4-ple-rows.patch: the threaded reader of the PLE n-gram table on the SSD (LOW_RAM=1 with
#   VLLM_PLE_DIRECT_IO=1), ple_rows.py of ../agx_ai/vllm/patches, as in ../vllm.
# The build context is the root of the repository (Dockerfile.dockerignore), as the modules are in ../agx_ai/vllm. Built by
# ../.github/workflows/deploy-docker-vllm-hyperqwen-qwen4.yml; locally, from the root:
#   docker build -f vllm-hyperqwen-qwen4/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-hyperqwen-qwen4 .

# The base image, pinned by digest: HyperQwen's commit 5db33c8 (2026-12-14; its tag latest moves with every push).
ARG HYPERQWEN_QWEN4=ghcr.io/syv-ai/hyperqwen-qwen4@sha256:7839cab6381c3e42ed8813dc9a44eff52b60213c8314c21346efcc80e4dcbe7d

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM ${HYPERQWEN_QWEN4}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

# ple_rows.py compiles its extension on the first start with VLLM_PLE_DIRECT_IO=1 (TORCH_EXTENSIONS_DIR).
COPY agx_ai/vllm/hyperqwen/cpu_vision.py agx_ai/vllm/hyperqwen/streamed_vision.py \
    agx_ai/vllm/patches/ple_rows.py vllm/patches/ple_rows.cpp vllm/patches/ple_rows_gpu.cu \
    /app/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/nvidia/
COPY agx_ai/vllm/hyperqwen/vision_prefetch.py /app/venv/lib/python3.12/site-packages/vllm/multimodal/
COPY agx_ai/vllm/hyperqwen/step_budget.py /app/venv/lib/python3.12/site-packages/vllm/v1/core/sched/
COPY vllm-rtx3090-qwen4/qwen4.patch vllm-hyperqwen-qwen4/hyperqwen-rvii.patch \
    vllm-hyperqwen-qwen4/hyperqwen-qwen4-ple-rows.patch /tmp/
# Only the new file rvii.py of qwen4.patch (the rest of it is for vLLM's nightly), then the hooks.
RUN cd /app/venv/lib/python3.12/site-packages \
    && awk '/^diff /{f = ($0 ~ /nvidia\/rvii\.py/)} f' /tmp/qwen4.patch > /tmp/rvii.patch \
    && patch -p1 --fuzz 0 < /tmp/rvii.patch \
    && patch -p1 --fuzz 0 < /tmp/hyperqwen-rvii.patch \
    && patch -p1 --fuzz 0 < /tmp/hyperqwen-qwen4-ple-rows.patch \
    && rm /tmp/*.patch \
    && /app/venv/bin/python -m compileall -q vllm/models/qwen4_exp/nvidia vllm/v1/worker/gpu/mm/encoder_runner.py \
        vllm/v1/engine/async_llm.py vllm/multimodal/vision_prefetch.py vllm/v1/core/sched/scheduler.py \
        vllm/v1/core/sched/step_budget.py vllm/config/vllm.py
