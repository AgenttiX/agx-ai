# vLLM's official CPU image (arm64) with vllm-cpu.patch, for Gemma 4 E4B QAT on the CPU of the Steam Frame
# (Snapdragon 8 Gen 3). A separate image from ../vllm, which is built on the CUDA/ROCm images.
# See README.md. Built for arm64 by .github/workflows/deploy-docker-vllm-frame.yml.
#
# The build context is the root of the repository (Dockerfile.dockerignore), as convert_w4a8.py is in
# agx_ai/vllm/frame.
#
# Local build: podman build -t vllm-frame -f vllm-frame/Dockerfile .
ARG VLLM_VERSION=v0.34.0
FROM docker.io/vllm/vllm-openai-cpu:${VLLM_VERSION}
ARG VLLM_VERSION

COPY vllm-frame/vllm-cpu.patch /tmp/vllm-cpu.patch
RUN cd /opt/venv/lib/python3.12/site-packages \
    && git apply --verbose /tmp/vllm-cpu.patch \
    && rm /tmp/vllm-cpu.patch
# vLLM's CPU attention ops with FP8 and int8 KV caches on Arm, as a separate extension (cpu_attn_quant/README.md),
# built from the source of the same vLLM version against the image's PyTorch.
COPY vllm-frame/cpu_attn_quant /tmp/cpu_attn_quant
RUN git clone --quiet --depth 1 --branch ${VLLM_VERSION} --filter=blob:none --sparse \
        https://github.com/vllm-project/vllm.git /tmp/vllm-src \
    && git -C /tmp/vllm-src sparse-checkout set csrc/cpu \
    && sh /tmp/cpu_attn_quant/build.sh /tmp/vllm-src /opt/venv/lib/python3.12/site-packages/vllm/_C_cpu_attn_quant.abi3.so \
    && rm -rf /tmp/vllm-src /tmp/cpu_attn_quant
COPY --chmod=755 agx_ai/vllm/frame/convert_w4a8.py /usr/local/bin/convert_w4a8.py
