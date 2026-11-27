# vLLM's official CPU image (arm64) with vllm-cpu.patch, for Gemma 4 E4B QAT on the CPU of the Steam Frame
# (Snapdragon 8 Gen 3). A separate image from ../vllm, which is built on the CUDA/ROCm images.
# See README.md. Built for arm64 by .github/workflows/deploy-docker-vllm-frame.yml.
#
# Local build: podman build -t vllm-frame vllm-frame
FROM docker.io/vllm/vllm-openai-cpu:v0.34.0

COPY vllm-cpu.patch /tmp/vllm-cpu.patch
RUN cd /opt/venv/lib/python3.12/site-packages \
    && git apply --verbose /tmp/vllm-cpu.patch \
    && rm /tmp/vllm-cpu.patch
COPY convert_w4a8.py /usr/local/bin/convert_w4a8.py
