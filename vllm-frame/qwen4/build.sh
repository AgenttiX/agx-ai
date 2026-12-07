#!/bin/sh
# Builds _C_frame_qwen4.abi3.so (qwen4_ops.cpp) against the PyTorch of the vLLM image: sh build.sh OUTPUT.so
set -e
OUT=$1
DIR=$(cd "$(dirname "$0")" && pwd)
TORCH=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
g++ -shared -fPIC -O3 -std=c++20 -fopenmp -march=armv8.2-a+dotprod+i8mm+bf16 -D_GLIBCXX_USE_CXX11_ABI=1 \
    -DTORCH_EXTENSION_NAME=_C_frame_qwen4 -I "$TORCH/include" -I "$TORCH/include/torch/csrc/api/include" \
    -I "$DIR/../vulkan_gemm" "$DIR/qwen4_ops.cpp" -L "$TORCH/lib" -lc10 -ltorch_cpu -ltorch -o "$OUT"
