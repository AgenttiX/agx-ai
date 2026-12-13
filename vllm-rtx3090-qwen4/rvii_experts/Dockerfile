# The Radeon VII expert worker of Qwen4-35B-A3B, see README.md.
# The vLLM gfx906 image (../../vllm-radeon-vii) has ROCm with hipcc, and Python with numpy for q4r_prepare.py.
# The build context is the root of the repository (Dockerfile.dockerignore), as the Python scripts are in
# agx_ai/vllm/qwen4_rvii; they are copied flat into /opt/q4rvii.
ARG BASE_IMAGE=ghcr.io/agenttix/agx-ai/vllm-gfx906:latest
FROM ${BASE_IMAGE}
WORKDIR /opt/q4rvii
ARG DIR=vllm-rtx3090-qwen4/rvii_experts
ARG SRC=agx_ai/vllm/qwen4_rvii
COPY ${DIR}/qwen4_rvii_protocol.h ${DIR}/qwen4_rvii_worker.hip ${DIR}/entrypoint.sh ./
COPY ${SRC}/q4r_prepare.py ${SRC}/bench.py ./
RUN hipcc -O3 --offload-arch=gfx906 -std=c++17 -o /usr/local/bin/qwen4_rvii_worker qwen4_rvii_worker.hip && \
    chmod +x entrypoint.sh
ENTRYPOINT ["/opt/q4rvii/entrypoint.sh"]
