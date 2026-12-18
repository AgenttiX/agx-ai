# HyperQwen's Qwen4 track (https://github.com/syv-ai/HyperQwen/tree/main/qwen4, the image of its commit 5db33c8) with
# image and video input: the vision tower of Qwen4-35B-A3B runs on the GPUs with its weights in pinned RAM
# (QWEN38_VISION_DEVICE=stream; streamed_vision.py of ../agx_ai/vllm/hyperqwen) or on the CPU in FP32 (cpu;
# cpu_vision.py); with tensor parallelism the two workers split the frames and images. Its inputs stay on the CPU until
# they are computed (hyperqwen-qwen4-vision.patch), and it keeps no VRAM between the images, so that the context stays
# as large as without it. HyperQwen's own VISION=1 keeps the weights on the GPU (~0.9 GiB more per card and no video).
# See README.md.
# The build context is the root of the repository (Dockerfile.dockerignore), as the modules are in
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

COPY agx_ai/vllm/hyperqwen/cpu_vision.py agx_ai/vllm/hyperqwen/streamed_vision.py \
    /app/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/nvidia/
COPY vllm-rtx-a4000-qwen4/hyperqwen-qwen4-vision.patch /tmp/
RUN patch -p1 --fuzz 0 -d /app/venv/lib/python3.12/site-packages < /tmp/hyperqwen-qwen4-vision.patch \
    && rm /tmp/hyperqwen-qwen4-vision.patch \
    && cd /app/venv/lib/python3.12/site-packages \
    && /app/venv/bin/python -m compileall -q vllm/models/qwen4_exp/nvidia/model.py \
       vllm/models/qwen4_exp/nvidia/cpu_vision.py vllm/models/qwen4_exp/nvidia/streamed_vision.py \
       vllm/v1/worker/gpu/mm/encoder_runner.py
# The threaded reader of the PLE n-gram table on the SSD (LOW_RAM=1 with VLLM_PLE_DIRECT_IO=1; ple_rows.py of
# ../agx_ai/vllm/patches, as in ../vllm): many rows read at once by C++ threads, and those of a step read while the GPU
# computes the layers before the PLE layer, instead of one os.preadv per row from Python in the step. The extension
# compiles on the first start (TORCH_EXTENSIONS_DIR). hyperqwen-qwen4-ple-rows.patch has the hunks of
# ../vllm/v0.35-offload.patch that call it.
COPY agx_ai/vllm/patches/ple_rows.py vllm/patches/ple_rows.cpp vllm/patches/ple_rows_gpu.cu \
    /app/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/nvidia/
COPY vllm-rtx-a4000-qwen4/hyperqwen-qwen4-ple-rows.patch /tmp/
RUN patch -p1 --fuzz 0 -d /app/venv/lib/python3.12/site-packages < /tmp/hyperqwen-qwen4-ple-rows.patch \
    && rm /tmp/hyperqwen-qwen4-ple-rows.patch \
    && cd /app/venv/lib/python3.12/site-packages \
    && /app/venv/bin/python -m compileall -q vllm/models/qwen4_exp/nvidia/model.py \
       vllm/models/qwen4_exp/nvidia/model_state.py vllm/models/qwen4_exp/nvidia/ngram_embedding.py \
       vllm/models/qwen4_exp/nvidia/ple_rows.py
