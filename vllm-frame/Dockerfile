# vLLM's official CPU image (arm64) with vllm-cpu.patch, for Gemma 4 E4B QAT on the CPU of the Steam Frame
# (Snapdragon 8 Gen 3), with the int8 KV cache of cpu_attn_quant/ and the GEMMs of prompts on the Adreno 750 GPU
# (vulkan_gemm/, with Turnip built for the image). A separate image from ../vllm, which is built on the CUDA/ROCm
# images. See README.md. Built for arm64 by .github/workflows/deploy-docker-vllm-frame.yml.
#
# The build context is the root of the repository (Dockerfile.dockerignore), as convert_w4a8.py is in
# agx_ai/vllm/frame.
#
# Local build: podman build -t vllm-frame -f vllm-frame/Dockerfile .
ARG VLLM_VERSION=v0.35.0
# Mesa main of 2026-11-25 (27.0.0-devel), the same Turnip as ../llama-cpp-frame.
ARG MESA_COMMIT=66e82ef1f618d147225a04c773991c404a67f82a

# Turnip (Mesa's Vulkan driver for the Adreno 750) and the Vulkan GEMMs of the prompt processing (vulkan_gemm/), built
# on the vLLM image (Ubuntu 22.04) for its libraries and PyTorch. Ubuntu 22.04's glslang (11) is too old for Mesa
# (>= 12.2) and the int8 dot products of the shaders (>= 15), and its libdrm (2.4.113) for Mesa main.
FROM docker.io/vllm/vllm-openai-cpu:${VLLM_VERSION} AS vulkan
ARG MESA_COMMIT
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        bison flex git libelf-dev libexpat1-dev libvulkan-dev libzstd-dev pkg-config python3-venv zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/build-venv && /opt/build-venv/bin/pip install -q cmake mako meson ninja packaging pyyaml
# The build tools first; the image's own Python (with PyTorch) is /opt/venv/bin/python3.
ENV PATH=/opt/build-venv/bin:/opt/glslang/bin:$PATH
RUN git clone -q --depth 1 --branch 16.0.0 https://github.com/KhronosGroup/glslang.git /src/glslang \
    && cmake -S /src/glslang -B /src/glslang/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/glslang -DENABLE_OPT=OFF -DGLSLANG_TESTS=OFF -DENABLE_HLSL=OFF \
    && ninja -C /src/glslang/build install
RUN git clone -q --depth 1 --branch libdrm-2.4.124 https://gitlab.freedesktop.org/mesa/drm.git /src/drm \
    && cd /src/drm && meson setup build --prefix=/opt/turnip -Dbuildtype=release \
        -Damdgpu=disabled -Dradeon=disabled -Dnouveau=disabled -Dintel=disabled -Dvmwgfx=disabled \
        -Dfreedreno=enabled -Dtests=false -Dman-pages=disabled -Dcairo-tests=disabled -Dvalgrind=disabled \
    && ninja -C build install
RUN git init -q /src/mesa \
    && git -C /src/mesa fetch -q --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git "${MESA_COMMIT}" \
    && git -C /src/mesa checkout -q FETCH_HEAD
# Only the Vulkan driver for Adreno on the upstream msm kernel driver; the libdrm above through the RUNPATH.
RUN cd /src/mesa && PKG_CONFIG_PATH=/opt/turnip/lib/pkgconfig \
    meson setup build --prefix=/opt/turnip -Dbuildtype=release \
        -Dc_link_args=-Wl,-rpath,/opt/turnip/lib \
        -Dcpp_link_args=-Wl,-rpath,/opt/turnip/lib \
        -Dvulkan-drivers=freedreno -Dfreedreno-kmds=msm -Dgallium-drivers= -Dplatforms= \
        -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
        -Dllvm=disabled -Dvulkan-layers= -Dtools= \
    && ninja -C build install
COPY vllm-frame/vulkan_gemm /src/vulkan_gemm
RUN PATH=/opt/venv/bin:$PATH sh /src/vulkan_gemm/build.sh /opt/_C_frame_vk.abi3.so
# The CPU ops of Qwen4-35B-A3B (qwen4/README.md)
COPY vllm-frame/qwen4/qwen4_ops.cpp vllm-frame/qwen4/decode_step.h vllm-frame/qwen4/build.sh /src/qwen4/
RUN PATH=/opt/venv/bin:$PATH sh /src/qwen4/build.sh /opt/_C_frame_qwen4.abi3.so

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM docker.io/vllm/vllm-openai-cpu:${VLLM_VERSION}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy
ARG VLLM_VERSION
ARG MESA_COMMIT

COPY vllm-frame/vllm-cpu.patch /tmp/vllm-cpu.patch
RUN cd /opt/venv/lib/python3.14/site-packages \
    && git apply --verbose /tmp/vllm-cpu.patch \
    && rm /tmp/vllm-cpu.patch
# vLLM's CPU attention ops with FP8 and int8 KV caches on Arm, as a separate extension (cpu_attn_quant/README.md),
# built from the source of the same vLLM version against the image's PyTorch.
COPY vllm-frame/cpu_attn_quant /tmp/cpu_attn_quant
RUN git clone --quiet --depth 1 --branch ${VLLM_VERSION} --filter=blob:none --sparse \
        https://github.com/vllm-project/vllm.git /tmp/vllm-src \
    && git -C /tmp/vllm-src sparse-checkout set csrc/cpu \
    && sh /tmp/cpu_attn_quant/build.sh /tmp/vllm-src /opt/venv/lib/python3.14/site-packages/vllm/_C_cpu_attn_quant.abi3.so \
    && rm -rf /tmp/vllm-src /tmp/cpu_attn_quant
COPY --chmod=755 agx_ai/vllm/frame/convert_w4a8.py /usr/local/bin/convert_w4a8.py
# Speculative decoding with Gemma 4's MTP drafter, or n-gram drafts (Qwen4), in the standalone CPU model runner
# (vllm-cpu.patch loads it).
COPY agx_ai/vllm/frame/cpu_mtp.py /opt/venv/lib/python3.14/site-packages/vllm/v1/worker/cpu/frame_mtp.py
COPY agx_ai/vllm/frame/frame_prefill.py /opt/venv/lib/python3.14/site-packages/vllm/model_executor/models/frame_prefill.py
# Qwen4-35B-A3B on the CPU (qwen4/README.md): vLLM implements it only for CUDA and ROCm; vllm-cpu.patch dispatches to
# this package on the CPU.
COPY agx_ai/vllm/frame/qwen4 /opt/venv/lib/python3.14/site-packages/vllm/models/qwen4_exp/cpu
COPY --chmod=755 agx_ai/vllm/frame/convert_qwen4.py /usr/local/bin/convert_qwen4.py
# torchcodec is not needed: vLLM decodes audio with soundfile (or PyAV) and video with OpenCV. torchvision (the image and
# video processors of Gemma 4), torchaudio (audio resampling), PyAV and OpenCV are needed for the vision and audio towers.
RUN uv pip uninstall --python /opt/venv/bin/python torchcodec
# The prompt processing on the GPU (VLLM_FRAME_VK=1, vulkan_gemm/README.md): the Vulkan loader, Turnip and the
# extension.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libvulkan1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=vulkan /opt/turnip /opt/turnip
COPY --from=vulkan /opt/_C_frame_vk.abi3.so /opt/venv/lib/python3.14/site-packages/vllm/_C_frame_vk.abi3.so
COPY --from=vulkan /opt/_C_frame_qwen4.abi3.so /opt/venv/lib/python3.14/site-packages/vllm/_C_frame_qwen4.abi3.so
LABEL org.opencontainers.image.description="vLLM ${VLLM_VERSION} CPU for the Steam Frame, Turnip from Mesa ${MESA_COMMIT}"
# Ubuntu 22.04's Vulkan loader (1.3.204) predates VK_DRIVER_FILES.
ENV VK_ICD_FILENAMES=/opt/turnip/share/vulkan/icd.d/freedreno_icd.aarch64.json
