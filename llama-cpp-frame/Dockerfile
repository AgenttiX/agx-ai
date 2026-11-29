# llama.cpp (official Vulkan image) with Turnip, the Mesa Vulkan driver for Adreno, built from Mesa main for the
# Steam Frame (Adreno 750). Mesa main accelerates the signed int8 dot products on the A750, which llama.cpp's
# matrix-vector shaders (MMVQ) need: with GGML_VK_FORCE_MMVQ=1, generation is 25-55 % faster than with the image's
# own Mesa 26.0.8. See README.md. Built for arm64 by .github/workflows/deploy-docker-llama-cpp-frame.yml.
#
# Local build: podman build -t llama-cpp-frame llama-cpp-frame

# The llama.cpp image is Ubuntu 26.04, so the driver is built on the same base for the same libraries.
ARG LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-vulkan-b12723
# Mesa main of 2026-11-25 (27.0.0-devel), measured in README.md.
ARG MESA_COMMIT=66e82ef1f618d147225a04c773991c404a67f82a

FROM docker.io/library/ubuntu:26.04 AS turnip
ARG MESA_COMMIT
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        bison build-essential ca-certificates flex git glslang-tools libdrm-dev libelf-dev libexpat1-dev libzstd-dev \
        meson ninja-build pkg-config python3-mako python3-packaging python3-yaml zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src \
    && git -C /src fetch -q --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git "${MESA_COMMIT}" \
    && git -C /src checkout -q FETCH_HEAD
# Only the Vulkan driver for Adreno on the upstream msm kernel driver.
RUN cd /src \
    && meson setup build --prefix=/opt/turnip -Dbuildtype=release \
        -Dvulkan-drivers=freedreno -Dfreedreno-kmds=msm -Dgallium-drivers= -Dplatforms= \
        -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
        -Dllvm=disabled -Dvulkan-layers= -Dtools= \
    && ninja -C build install

FROM ${LLAMA_IMAGE}
ARG MESA_COMMIT
COPY --from=turnip /opt/turnip /opt/turnip
LABEL org.opencontainers.image.description="llama.cpp with Turnip from Mesa ${MESA_COMMIT} for the Adreno 750"
# Use the new driver instead of the image's own, and the int8 matrix-vector shaders, which llama.cpp does not select
# for Qualcomm GPUs by default.
ENV VK_DRIVER_FILES=/opt/turnip/share/vulkan/icd.d/freedreno_icd.aarch64.json \
    GGML_VK_FORCE_MMVQ=1
