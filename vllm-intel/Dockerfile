# vLLM v0.35.0 for Intel GPUs without XMX matrix engines, e.g. the Meteor Lake iGPU (Xe-LPG) of the ThinkPad L14
# Gen 5 (see README.md): vLLM's official XPU image (PyTorch XPU, Level Zero, no CUDA) with
# - the patches of the generic image (../vllm/v0.35.patch and its Python modules: Gemma 4 and Qwen3.5/3.6 fixes,
#   quantized embeddings, fast prefill of the KV-shared layers, ...), which apply to the same vLLM version,
# - vllm-intel.patch, which calls the OpenCL C kernels of kernels/ where vLLM's XPU kernels need XMX (DPAS) or
#   more shared memory than these GPUs have,
# - the kernels themselves and their Python modules (agx_ai/vllm/intel), installed as the package vllm.agx_intel.
#   The OpenCL C is compiled at run time for the GPU that is present (by SYCL's kernel compiler with the image's
#   ocloc), and the small launcher (ocl.cpp, host code only) by g++ on first use.
# The build context is the root of the repository (Dockerfile.dockerignore).
# Built by ../.github/workflows/deploy-docker-vllm-intel.yml; local build:
#   docker build -t ghcr.io/agenttix/agx-ai/vllm-intel:latest -f vllm-intel/Dockerfile .

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM vllm/vllm-openai-xpu:v0.35.0
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

ARG VLLM=/opt/venv/lib/python3.14/site-packages/vllm
ARG SRC=agx_ai/vllm/patches
# The new modules of the generic image's patch, as in ../vllm/Dockerfile (the CUDA kernels are not used on XPU, but
# v0.35.patch imports some of the modules).
COPY ${SRC}/dp4a_w4a8.py vllm/patches/dp4a_w4a8.cu vllm/patches/dp4a_w4a8_cpu.cpp \
     ${VLLM}/model_executor/kernels/linear/mixed_precision/
COPY ${SRC}/dp4a_moe.py ${VLLM}/model_executor/layers/fused_moe/experts/
COPY ${SRC}/attn_i8.py vllm/patches/attn_i8.cu ${SRC}/qsa_cc.py vllm/patches/qsa_cc.cu ${VLLM}/v1/attention/ops/
COPY ${SRC}/gdn_rec.py vllm/patches/gdn_rec.cu ${SRC}/gdn_state_cache.py ${VLLM}/model_executor/layers/mamba/ops/
COPY ${SRC}/cpu_vision.py ${VLLM}/models/qwen4_exp/nvidia/
COPY ${SRC}/cpu_vision_gemma4.py ${VLLM}/model_executor/models/gemma4_cpu_vision.py
COPY ${SRC}/cc_tower.py vllm/patches/cc_gemm.cu ${VLLM}/model_executor/models/
COPY vllm/v0.35.patch vllm-intel/vllm-intel.patch /tmp/
RUN patch -p1 -d ${VLLM} < /tmp/v0.35.patch \
    && patch -p1 -d ${VLLM} < /tmp/vllm-intel.patch \
    && rm /tmp/v0.35.patch /tmp/vllm-intel.patch
COPY agx_ai/vllm/intel/*.py vllm-intel/kernels/ ${VLLM}/agx_intel/
# PyTorch's SYCL kernels from memory-mapped cache files instead of decompressed copies (README.md#memory, see
# Dockerfile.qwen4).
COPY vllm-intel/sycl_image_cache.c /tmp/
RUN gcc -O2 -Wall -shared -fPIC -o /usr/local/lib/libsycl_image_cache.so /tmp/sycl_image_cache.c -ldl -l:libzstd.so.1 \
    && rm /tmp/sycl_image_cache.c
# The checkpoint scripts as commands, named after their directories. The quantize ones import
# agx_ai.vllm.repack.gemma4_qat, which is therefore also installed as a module.
COPY --chmod=755 agx_ai/vllm/repack/gemma4_qat.py /usr/local/bin/repack_gemma4_qat.py
COPY agx_ai/vllm/repack/gemma4_qat.py ${VLLM}/../agx_ai/vllm/repack/
COPY --chmod=755 agx_ai/vllm/quantize/gemma4_ct_embedding.py /usr/local/bin/quantize_gemma4_ct_embedding.py
# Level Zero settings of the Unified Runtime, measured on the Meteor Lake iGPU (README.md of ../vllm-l14):
# - Batched command lists (not immediate ones): generation 22.9 vs. 14.5 t/s for Gemma 4 E2B and 13.4 vs. 9.6 t/s for
#   26B-A4B. With them, the MTP drafter of Gemma 4 hung the engine at the second request (and crashed in
#   executeOpenCommandList at startup before the read-back of copy_weight_ in vllm-intel.patch), so the
#   configurations do not use MTP; with immediate command lists (UR_L0_USE_IMMEDIATE_COMMANDLISTS=1), E2B with MTP
#   generated 17.5 t/s.
# - Relaxed allocation limits: single allocations over 4 GiB (the KV cache, the 26B and 35B models' expert weights).
ENV UR_L0_USE_IMMEDIATE_COMMANDLISTS=0 \
    UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
# The image starts in its source checkout /vllm-workspace, whose vllm package shadows the installed (patched) one in
# Python subprocesses.
WORKDIR /
ENV LD_PRELOAD=/usr/local/lib/libsycl_image_cache.so
