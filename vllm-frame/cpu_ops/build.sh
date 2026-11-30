#!/bin/sh -e
# Builds the CPU ops of frame_ops.cpp as the extension vllm/_C_frame.abi3.so against the PyTorch of the image. Run in
# the image (see ../Dockerfile); takes ~30 s.
# usage: build.sh OUTPUT_SO
OUT=$1
DIR=$(dirname "$0")
TORCH=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
# OpenMP as in ../cpu_attn_fp8/build.sh: the GOMP symbols are left to the libgomp that PyTorch loads, so that
# VLLM_CPU_OMP_THREADS_BIND binds the threads of these ops too.
g++ -shared -fPIC -O3 -std=c++20 -fopenmp -march=armv8.2-a+bf16+dotprod+fp16 -D_GLIBCXX_USE_CXX11_ABI=1 \
    -DCPU_CAPABILITY=DEFAULT -DAT_BUILD_ARM_VEC256_WITH_SLEEF -DTORCH_EXTENSION_NAME=_C_frame \
    -I "$TORCH/include" -I "$TORCH/include/torch/csrc/api/include" \
    "$DIR/frame_ops.cpp" -L "$TORCH/lib" -lc10 -ltorch_cpu -ltorch -o "$OUT"
