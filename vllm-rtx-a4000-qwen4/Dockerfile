# HyperQwen's Qwen4 track (https://github.com/syv-ai/HyperQwen/tree/main/qwen4, the image of its commit 5db33c8) with
# image and video input: the vision tower of Qwen4-35B-A3B runs on the CPU (cpu_vision.py of ../agx_ai/vllm/hyperqwen,
# FP32; with tensor parallelism the two workers split the frames and images), and its inputs stay on the CPU
# (hyperqwen-qwen4-vision.patch), so that it takes no VRAM and the context stays as large as without it. HyperQwen's
# own VISION=1 runs the tower on the GPU (~0.9 GiB more per card and no video). See README.md.
# The build context is the root of the repository (Dockerfile.dockerignore), as cpu_vision.py is in
# agx_ai/vllm/hyperqwen. Built by ../.github/workflows/deploy-docker-vllm-hyperqwen-qwen4.yml; locally, from the root:
#   docker build -f vllm-rtx-a4000-qwen4/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm-hyperqwen-qwen4:5db33c8 .

# The base image, pinned by digest: HyperQwen's commit 5db33c8 (2026-12-14; its tag latest moves with every push).
ARG HYPERQWEN=ghcr.io/syv-ai/hyperqwen-qwen4@sha256:62f0f4a2a0b9d962f15e4bc4606b1646b8013a595d3439c9c1c72ac935bfaf25

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM ${HYPERQWEN}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

COPY agx_ai/vllm/hyperqwen/cpu_vision.py /app/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/nvidia/
COPY vllm-rtx-a4000-qwen4/hyperqwen-qwen4-vision.patch /tmp/
RUN patch -p1 --fuzz 0 -d /app/venv/lib/python3.12/site-packages < /tmp/hyperqwen-qwen4-vision.patch \
    && rm /tmp/hyperqwen-qwen4-vision.patch \
    && cd /app/venv/lib/python3.12/site-packages \
    && /app/venv/bin/python -m compileall -q vllm/models/qwen4_exp/nvidia/model.py \
       vllm/models/qwen4_exp/nvidia/cpu_vision.py vllm/v1/worker/gpu/mm/encoder_runner.py
