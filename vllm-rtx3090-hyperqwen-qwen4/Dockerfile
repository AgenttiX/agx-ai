# HyperQwen's Qwen4 image (https://github.com/syv-ai/HyperQwen, commit 5db33c8, vLLM 0.35.0rc1.dev241 with its patches)
# with the routed experts of some layers on the Radeon VII: the vLLM side of ../vllm-rtx3090-qwen4's expert worker
# (rvii.py, the same file as in ../vllm-rtx3090-qwen4/qwen4.patch, taken from there) and a hook in the MoE block
# (hyperqwen-rvii.patch); and the vision tower outside the RTX 3090 (QWEN38_VISION_DEVICE=rvii: on the Radeon VII's
# vision service, or cpu) or on it with its weights in RAM (stream), with cpu_vision.py, streamed_vision.py and
# vision_prefetch.py (encoding before the request reaches the engine) of ../agx_ai/vllm/hyperqwen and the hooks of
# ../vllm-rtx3090-qwen4 in hyperqwen-rvii.patch. Without QWEN4_RVII_LAYERS and QWEN38_VISION_DEVICE the image behaves as HyperQwen's. See
# README.md.
# The build context is the root of the repository (Dockerfile.dockerignore).
ARG HYPERQWEN_QWEN4=ghcr.io/syv-ai/hyperqwen-qwen4@sha256:7839cab6381c3e42ed8813dc9a44eff52b60213c8314c21346efcc80e4dcbe7d

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
FROM docker.io/library/python:3.15-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM ${HYPERQWEN_QWEN4}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

COPY vllm-rtx3090-qwen4/qwen4.patch vllm-rtx3090-hyperqwen-qwen4/hyperqwen-rvii.patch /tmp/
COPY agx_ai/vllm/hyperqwen/cpu_vision.py agx_ai/vllm/hyperqwen/streamed_vision.py \
    /app/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/nvidia/
COPY agx_ai/vllm/hyperqwen/vision_prefetch.py /app/venv/lib/python3.12/site-packages/vllm/multimodal/
# Fewer draft tokens per request with more requests at once (AGX_SPEC_STEP_TOKENS)
COPY agx_ai/vllm/hyperqwen/step_budget.py /app/venv/lib/python3.12/site-packages/vllm/v1/core/sched/
# Only the new file rvii.py of qwen4.patch (the rest of it is for vLLM's nightly), then the hook.
RUN cd /app/venv/lib/python3.12/site-packages \
    && awk '/^diff /{f = ($0 ~ /nvidia\/rvii\.py/)} f' /tmp/qwen4.patch > /tmp/rvii.patch \
    && patch -p1 --fuzz 0 < /tmp/rvii.patch \
    && patch -p1 --fuzz 0 < /tmp/hyperqwen-rvii.patch \
    && rm /tmp/*.patch \
    && /app/venv/bin/python -m compileall -q vllm/models/qwen4_exp/nvidia vllm/v1/worker/gpu/mm/encoder_runner.py \
        vllm/v1/engine/async_llm.py vllm/multimodal/vision_prefetch.py vllm/v1/core/sched/scheduler.py \
        vllm/v1/core/sched/step_budget.py vllm/config/vllm.py
