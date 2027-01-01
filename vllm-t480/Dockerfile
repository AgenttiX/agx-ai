# vLLM v0.36.0 for Pascal GPUs (compute capability 6.1, e.g. the NVIDIA GeForce MX150 of the ThinkPad T480), built
# from source, with the patches of the generic image (../vllm, see its README.md).
#
# The official vLLM v0.36.0 cannot run on Pascal: its wheels and images are built with CUDA 13 (libcudart.so.13), which
# cannot compile for Pascal, and its PyTorch (2.14.0+cu130) has kernels only for sm_75 and newer ("no kernel image is
# available for execution on the device"). This image therefore uses
# - PyTorch 2.14.0 (the version vLLM v0.36.0 requires) from the CUDA 12.6 index, the newest CUDA build of PyTorch that
#   still has kernels for Pascal (sm_60, which runs on sm_61),
# - and vLLM v0.36.0 compiled from its release source with CUDA 12.6 for sm_61. vLLM's CMakeLists.txt accepts only
#   7.0 and newer with CUDA < 12.8, so 6.1 is added to that list; the kernels that need newer GPUs (Marlin, CUTLASS,
#   FlashAttention, FP8, ...) are left out by vLLM's own per-kernel architecture checks.
#   Three of its kernel files use sm_70+ instructions unconditionally; pascal.patch adds Pascal fallbacks.
# Triton 3.8 (PyTorch's) works on the MX150 with triton-pascal.patch (its atomics), but PyTorch's compiler (Inductor)
# refuses GPUs older than sm_70, so the configurations run without torch.compile (see README.md).
#
# The build context is the root of the repository (Dockerfile.dockerignore), as the Python modules of the generic
# image's patches are in agx_ai/vllm. Built by ../.github/workflows/deploy-docker-vllm-pascal.yml. Compiling vLLM takes
# 20 min with 4 jobs on the ThinkPad T480 (i7-8550U, v0.36.0), without the FlashAttention 3 kernels, which only Hopper
# GPUs use (with them, v0.34.0 took 107 min, and 85 min on GitHub's runner, 64 of them for these kernels).

ARG CUDA_VERSION=12.6.3

# ---------------------------------------------------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build-deps

ARG VLLM_VERSION=0.36.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
ARG MAX_JOBS=4

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates ccache curl git python3 python3-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH UV_LINK_MODE=copy
RUN uv venv --python /usr/bin/python3 /opt/venv

WORKDIR /workspace
RUN curl -fsSL "https://github.com/vllm-project/vllm/archive/refs/tags/v${VLLM_VERSION}.tar.gz" | tar xz --strip-components=1
# Add Pascal (6.0, 6.1) to the architectures that vLLM accepts with CUDA < 12.8.
RUN grep -q 'set(CUDA_SUPPORTED_ARCHS "7.0;7.5;8.0;8.6;8.7;8.9;9.0")' CMakeLists.txt \
    && sed -i 's/set(CUDA_SUPPORTED_ARCHS "7.0;7.5;8.0;8.6;8.7;8.9;9.0")/set(CUDA_SUPPORTED_ARCHS "6.0;6.1;7.0;7.5;8.0;8.6;8.7;8.9;9.0")/' \
        CMakeLists.txt

# Leave out FlashAttention 3 (_vllm_fa3_C), which only Hopper GPUs (sm_90) use: its CMake target has no architectures
# for sm_61 (FA3_ARCHS is empty), but its host code still took 64 of the 85 min of vLLM's build on GitHub's runner.
# vLLM imports it in a try block (vllm_flash_attn/flash_attn_interface.py). FlashAttention 2 (_vllm_fa2_C, sm_80+,
# 11 min) is kept, as its install component also copies the Python files of vllm-flash-attn.
RUN grep -q '^        ext_modules.append(CMakeExtension(name="vllm.vllm_flash_attn._vllm_fa3_C"))$' setup.py \
    && sed -i 's/^        ext_modules.append(CMakeExtension(name="vllm.vllm_flash_attn._vllm_fa3_C"))$/        pass/' setup.py \
    && ! grep -q '_vllm_fa3_C"))' setup.py

# Pascal fallbacks for the three kernel files that use sm_70+ instructions unconditionally (pascal.patch): the acquire and
# release accesses of decode context parallelism (multi-GPU; volatile accesses with fences instead), the 16-bit
# atomicAdd of the moe_wna16 GEMM (a compare-and-swap loop instead), and the tanh instruction of the fused Gated DeltaNet
# convolution (only for BF16; tanhf instead).
COPY vllm-t480/pascal.patch /tmp/pascal.patch
RUN patch -p1 < /tmp/pascal.patch \
    && rm /tmp/pascal.patch

# The CUDA 12 variants of the CuTe DSL and the humming kernels instead of the CUDA 13 ones, as in vLLM's own Dockerfile
# for CUDA 12 (the wheel's requirements are taken from requirements/cuda.txt).
RUN sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/; s/^humming-kernels\[cu13\]/humming-kernels[cu12]/' \
        requirements/cuda.txt \
    && ! grep -n 'cu13' requirements/cuda.txt

# PyTorch with Pascal kernels, then vLLM's build requirements without its own torch pin (use_existing_torch.py).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install torch==2.14.0 torchvision==0.29.1 torchaudio==2.11.0 --index-url ${TORCH_INDEX} \
    && python3 tools/use_existing_torch.py \
    && uv pip install -r requirements/build/cuda.txt

ENV TORCH_CUDA_ARCH_LIST=6.1 VLLM_TARGET_DEVICE=cuda MAX_JOBS=${MAX_JOBS} NVCC_THREADS=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION=${VLLM_VERSION}

# ---------------------------------------------------------------------------------------------------------------------
FROM build-deps AS build
# With ccache (which vLLM's setup.py uses if it is installed), so that a local build continues after a failed one.
RUN --mount=type=cache,target=/root/.cache/ccache \
    CCACHE_DIR=/root/.cache/ccache python3 -m build --wheel --no-isolation --outdir /dist . \
    && ls -l /dist/vllm-*.whl

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

# ---------------------------------------------------------------------------------------------------------------------
# The devel image, as the kernels of the generic image's patches (dp4a, CUDA-core attention) are compiled with nvcc on
# first use.
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126

# (The devel image has gcc for Triton's launchers and the C++ kernels of the patches.)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl patch python3 python3-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH UV_LINK_MODE=copy
RUN uv venv --python /usr/bin/python3 /opt/venv

# The wheel's requirements have no torch pin (use_existing_torch.py), so PyTorch stays the CUDA 12.6 build.
# The audio extra (av, scipy, soundfile, soxr), as in the official image: Gemma 4's audio input (E2B's audio tower on
# the CPU, GEMMA4_VISION_DEVICE=cpu).
RUN --mount=type=bind,from=build,source=/dist,target=/dist \
    --mount=type=cache,target=/root/.cache/uv \
    uv pip install torch==2.14.0 torchvision==0.29.1 torchaudio==2.11.0 --index-url ${TORCH_INDEX} \
    && uv pip install "$(echo /dist/vllm-*.whl)[audio]" --extra-index-url ${TORCH_INDEX} --index-strategy unsafe-best-match \
    && python3 -c "import torch; assert torch.version.cuda.startswith('12.'), torch.__version__"

# Triton puts memory-order qualifiers (acq_rel by default) on every atomic, which PTX supports only from sm_70 on, so
# vLLM's Triton kernels with atomics (e.g. the penalties of the sampler) failed in ptxas. triton-pascal.patch replaces
# them for sm_6x by plain atomics with membar fences, and drops the cache eviction hints (eviction_policy=, e.g. in
# Qwen4Exp's QSA indexer), which also need sm_70.
COPY vllm-t480/triton-pascal.patch /tmp/triton-pascal.patch
RUN patch -p1 -d /opt/venv/lib/python3.12/site-packages < /tmp/triton-pascal.patch \
    && rm /tmp/triton-pascal.patch

# The patches of the generic image (../vllm/Dockerfile).
ARG VLLM=/opt/venv/lib/python3.12/site-packages/vllm
ARG SRC=agx_ai/vllm/patches
COPY ${SRC}/dp4a_w4a8.py vllm/patches/dp4a_w4a8.cu vllm/patches/dp4a_w4a8_cpu.cpp \
     ${VLLM}/model_executor/kernels/linear/mixed_precision/
COPY ${SRC}/dp4a_moe.py ${VLLM}/model_executor/layers/fused_moe/experts/
COPY ${SRC}/attn_i8.py vllm/patches/attn_i8.cu ${SRC}/qsa_cc.py vllm/patches/qsa_cc.cu ${VLLM}/v1/attention/ops/
COPY ${SRC}/gdn_rec.py vllm/patches/gdn_rec.cu ${SRC}/gdn_state_cache.py ${VLLM}/model_executor/layers/mamba/ops/
COPY ${SRC}/cpu_vision.py ${VLLM}/models/qwen4_exp/nvidia/
COPY ${SRC}/cpu_vision_gemma4.py ${VLLM}/model_executor/models/gemma4_cpu_vision.py
COPY ${SRC}/cc_tower.py vllm/patches/cc_gemm.cu ${VLLM}/model_executor/models/
# Not used here (VLLM_STREAM_VISION_TOWER, VLLM_EMBED_TOKENS_UVA), but v0.36.patch imports it in the Qwen3 models.
COPY ${SRC}/streamed_tower.py ${VLLM}/model_executor/models/
COPY ${SRC}/ple_rows.py vllm/patches/ple_rows.cpp vllm/patches/ple_rows_gpu.cu ${VLLM}/models/qwen4_exp/nvidia/
# Qwen4Exp on Ampere GPUs: the experts and the vision tower on a Radeon VII (QWEN4_RVII_LAYERS, QWEN38_VISION_DEVICE=rvii),
# decode kernels, and drafting from the most frequent tokens of draft_vocab.txt (QWEN4_DRAFT_VOCAB), all off or unused on
# other GPUs (../vllm-rtx3090/qwen4.md): not used here,
# but v0.36.patch imports them.
COPY ${SRC}/qwen4_exp/draft_vocab.py ${SRC}/qwen4_exp/moe_decode.py ${SRC}/qwen4_exp/rvii.py \
     ${SRC}/qwen4_exp/rvii_vision.py ${VLLM}/models/qwen4_exp/nvidia/
COPY ${SRC}/qwen4_exp/ops/hc_small_m.py ${SRC}/qwen4_exp/ops/moe_route.py ${SRC}/qwen4_exp/ops/qsa_prefill_topk.py \
     ${VLLM}/models/qwen4_exp/nvidia/ops/
COPY ${SRC}/malloc_trim.py ${VLLM}/../agx_malloc_trim.py
RUN echo "import agx_malloc_trim" > ${VLLM}/../agx_malloc_trim.pth
# v0.36.patch has all patches of the generic image, also those that only the laptops use (Qwen4Exp in FP16 with its KV
# cache in RAM, also in NVFP4, the experts on the CPU, the recurrent Gated DeltaNet prefill).
COPY vllm/v0.36.patch /tmp/
RUN patch -p1 -d ${VLLM} < /tmp/v0.36.patch \
    && rm /tmp/v0.36.patch
# The embedding models of ../vllm-t480-embedding (embedding.patch, README.md there): the bidirectional attention of
# EmbeddingGemma 2 with PyTorch's SDPA below sm_70 (encoder_sdpa.py), as Triton's prefill kernel does not fit its heads
# of 512 into Pascal's 48 KiB of shared memory, and Qwen3-Embedding's causal attention with it (VLLM_PREFILL_SDPA=1).
COPY ${SRC}/encoder_sdpa.py ${VLLM}/v1/attention/ops/
COPY vllm-t480/embedding.patch /tmp/
RUN patch -p1 -d ${VLLM} < /tmp/embedding.patch \
    && rm /tmp/embedding.patch
# The checkpoint scripts as commands, named after their directories. The quantize ones import
# agx_ai.vllm.repack.gemma4_qat, which is therefore also installed as a module.
COPY --chmod=755 agx_ai/vllm/repack/gemma4_qat.py /usr/local/bin/repack_gemma4_qat.py
COPY agx_ai/vllm/repack/gemma4_qat.py ${VLLM}/../agx_ai/vllm/repack/
COPY --chmod=755 agx_ai/vllm/quantize/gemma4_ct_embedding.py /usr/local/bin/quantize_gemma4_ct_embedding.py

ENTRYPOINT ["vllm", "serve"]
