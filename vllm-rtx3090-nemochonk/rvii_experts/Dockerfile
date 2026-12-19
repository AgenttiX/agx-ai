# The Radeon VII's expert worker of Mistral 5 Nano (README.md). The vLLM gfx906 image (../../vllm-radeon-vii) has ROCm
# with hipcc and Python for rvii_prepare.py. The build context is the root of the repository (Dockerfile.dockerignore).
ARG BASE_IMAGE=ghcr.io/agenttix/agx-ai/vllm-gfx906:latest
FROM ${BASE_IMAGE}
WORKDIR /opt/nemochonk-rvii
COPY vllm-rtx3090-nemochonk/experts/rvii.h vllm-rtx3090-nemochonk/experts/layout.h vllm-rtx3090-nemochonk/experts/rankings.json \
     vllm-rtx3090-nemochonk/rvii_experts/worker.hip vllm-rtx3090-nemochonk/rvii_experts/entrypoint.sh \
     agx_ai/vllm/nemochonk/rvii_prepare.py agx_ai/vllm/nemochonk/rvii_bench.py ./
RUN hipcc -O3 --offload-arch=gfx906 -std=c++17 -o /usr/local/bin/nemochonk_rvii worker.hip && chmod +x entrypoint.sh
ENTRYPOINT ["/opt/nemochonk-rvii/entrypoint.sh"]
