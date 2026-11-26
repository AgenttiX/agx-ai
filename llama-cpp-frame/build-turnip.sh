#!/bin/bash
# Builds Turnip (the Mesa Vulkan driver for Adreno) from Mesa main into /out, to test a newer driver in the llama.cpp
# container without changing the host. See "Vulkan drivers" in README.md. Run in an Ubuntu container (the same base as
# the llama.cpp image):
#   podman run --rm -v $PWD/build-turnip.sh:/build.sh:ro -v $PWD/turnip:/out docker.io/library/ubuntu:26.04 /build.sh
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git ca-certificates build-essential meson ninja-build pkg-config python3-mako python3-yaml python3-packaging \
  libdrm-dev glslang-tools bison flex libexpat1-dev zlib1g-dev libzstd-dev libelf-dev >/dev/null
git clone -q --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git /src
cd /src && git log -1 --format='%H %cd'
meson setup build --prefix=/out -Dbuildtype=release -Dvulkan-drivers=freedreno -Dgallium-drivers= -Dplatforms= \
  -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dllvm=disabled \
  -Dfreedreno-kmds=msm -Dvulkan-layers= -Dtools= >/dev/null
ninja -C build install >/dev/null
ls /out/share/vulkan/icd.d
