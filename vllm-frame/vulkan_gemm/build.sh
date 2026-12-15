#!/bin/sh
set -e
# Builds the Vulkan GEMMs of the prompt processing (frame_vk.cpp and its shaders) as a PyTorch extension,
# vllm/_C_frame_vk.abi3.so, against the PyTorch of the image. Needs glslangValidator >= 15 (GL_EXT_integer_dot_product)
# and the Vulkan headers and loader. Run in the image (see ../Dockerfile); takes ~1 min.
# usage: build.sh OUTPUT_SO, or build.sh --shaders DIR (only DIR/frame_vk_shaders.h, e.g. with the host's
# glslangValidator, then SHADERS_H=DIR/frame_vk_shaders.h build.sh OUTPUT_SO in the vLLM image, which has none)
OUT=$1
DIR=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d)
if [ -n "$SHADERS_H" ]; then
    cp "$SHADERS_H" "$TMP/frame_vk_shaders.h"
else
for s in gemm_q4 gemv_q4 attn_qk attn_norm attn_pv attn_out moe_act moe_sum; do
    glslangValidator -V --target-env vulkan1.3 "$DIR/$s.comp" -o "$TMP/$s.spv"
done
glslangValidator -V --target-env vulkan1.3 -DOUT_BF16 "$DIR/gemm_q4.comp" -o "$TMP/gemm_q4_bf16.spv"
# Qwen4's hyper-connections (int8 weights)
glslangValidator -V --target-env vulkan1.3 "$DIR/gemm_q8.comp" -o "$TMP/gemm_q8.spv"
glslangValidator -V --target-env vulkan1.3 -DOUT_BF16 "$DIR/gemm_q8.comp" -o "$TMP/gemm_q8_bf16.spv"
# The routed experts of Qwen4's prompts (kMoeBM, kMoeBN of frame_vk.cpp)
glslangValidator -V --target-env vulkan1.3 -DGROUPED -DGATHER -DBM=32 -DBN=128 "$DIR/gemm_q4.comp" -o "$TMP/moe_gu.spv"
glslangValidator -V --target-env vulkan1.3 -DGROUPED -DBM=32 -DBN=128 "$DIR/gemm_q4.comp" -o "$TMP/moe_dn.spv"
# The SPIR-V as C arrays, like `xxd -i`.
python3 - "$TMP" > "$TMP/frame_vk_shaders.h" <<'EOF'
import sys
for name in ("gemm_q4", "gemm_q4_bf16", "gemm_q8", "gemm_q8_bf16", "gemv_q4", "attn_qk", "attn_norm", "attn_pv", "attn_out", "moe_gu", "moe_dn",
             "moe_act", "moe_sum"):
    data = open(f"{sys.argv[1]}/{name}.spv", "rb").read()
    print(f"static const unsigned char {name}_spv[] = {{{','.join(str(b) for b in data)}}};")
    print(f"static const unsigned int {name}_spv_len = {len(data)};")
EOF
fi
if [ "$OUT" = --shaders ]; then
    cp "$TMP/frame_vk_shaders.h" "$2/"
    rm -rf "$TMP"
    exit 0
fi
TORCH=$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')
# -fopenmp: at::parallel_for is inlined from ATen's headers, and runs on one thread without it; the GOMP symbols are
# left to the libgomp that PyTorch loads, as in ../cpu_attn_quant/build.sh.
# I8MM and the dot products for kai8.h (the Snapdragon 8 Gen 3 has both).
g++ -shared -fPIC -O2 -std=c++20 -fopenmp -march=armv8.2-a+dotprod+i8mm -D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_EXTENSION_NAME=_C_frame_vk \
    -I "$TMP" -I "$TORCH/include" -I "$TORCH/include/torch/csrc/api/include" "$DIR/frame_vk.cpp" \
    -L "$TORCH/lib" -lc10 -ltorch_cpu -ltorch -lvulkan -o "$OUT"
rm -rf "$TMP"
