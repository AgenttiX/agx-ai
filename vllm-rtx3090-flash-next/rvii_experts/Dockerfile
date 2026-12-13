# The Radeon VII expert worker of the Qwen3.8-Flash-Next runtime, see README.md.
# The vLLM gfx906 image (../../vllm-radeon-vii) has ROCm with hipcc, and Python with numpy for prepare.py.
# The build context is the root of the repository (Dockerfile.dockerignore), as the Python scripts are in
# agx_ai/vllm/flash_next/rvii_experts; they are copied flat into /opt/rvii next to their data.
ARG BASE_IMAGE=ghcr.io/agenttix/agx-ai/vllm-gfx906:latest
FROM ${BASE_IMAGE}
WORKDIR /opt/rvii
ARG DIR=vllm-rtx3090-flash-next/rvii_experts
ARG SRC=agx_ai/vllm/flash_next/rvii_experts
COPY ${DIR}/rvii_protocol.h ${DIR}/rvii_worker.hip ${DIR}/rankings.json ${DIR}/rankings-measured.json \
     ${DIR}/entrypoint.sh ./
COPY ${SRC}/prepare.py ${SRC}/bench_rvii.py ${SRC}/bench_prefill.py ${SRC}/rerank.py ./
COPY ${DIR}/usage/general.bin usage/
RUN hipcc -O3 --offload-arch=gfx906 -std=c++17 -o /usr/local/bin/rvii_worker rvii_worker.hip && \
    chmod +x entrypoint.sh
ENTRYPOINT ["/opt/rvii/entrypoint.sh"]
