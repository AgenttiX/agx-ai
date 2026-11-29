#!/bin/sh -e
# Builds vLLM's CPU attention ops with FP8 KV cache support on Arm (cpu-attn-fp8-neon.patch) as a separate extension,
# vllm/_C_cpu_attn_fp8.abi3.so, against the PyTorch of the image. Run in the image (see ../Dockerfile); takes ~2 min.
# usage: build.sh VLLM_SOURCE_DIR OUTPUT_SO
SRC=$1
OUT=$2
DIR=$(dirname "$0")
cd "$SRC"
git apply --verbose "$DIR/cpu-attn-fp8-neon.patch"
python3 csrc/cpu/generate_cpu_attn_dispatch.py
TORCH=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
# The flags of vLLM's cmake/cpu_extension.cmake for Armv8.2 with BF16. OpenMP: like vLLM's own _C, the GOMP symbols
# are left to the libgomp that PyTorch loads, so that VLLM_CPU_OMP_THREADS_BIND binds the threads of these ops too.
# utils.cpp: the scratchpad of the attention (a separate one from vLLM's _C, as the library is loaded with
# RTLD_LOCAL), without NUMA binding, which is vLLM's.
g++ -shared -fPIC -O3 -std=c++20 -fopenmp -march=armv8.2-a+bf16+dotprod+fp16 -DARM_BF16_SUPPORT \
    -D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_EXTENSION_NAME=_C_cpu_attn_fp8 -DVLLM_NUMA_DISABLED \
    -I csrc -I csrc/cpu -I "$TORCH/include" -I "$TORCH/include/torch/csrc/api/include" \
    csrc/cpu/cpu_attn.cpp csrc/cpu/utils.cpp "$DIR/bindings.cpp" \
    -L "$TORCH/lib" -lc10 -ltorch_cpu -ltorch -o "$OUT"
