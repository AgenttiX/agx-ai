# vLLM v0.34.0 (CUDA 13.0) with the fixes of v0.34.patch (see README.md):
# - Qwen3.5/3.8 passes its quantization config to the token embedding, so that checkpoints with a quantized embedding
#   load, e.g. JRamirez-UAB/Qwen3.8-27B-GPTQ-W4A16-embed-int4-24GB for a single 16 GB GPU,
# - the native CPU KV offloading is allowed with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
# - Triton attention uses larger prefill blocks on sm_86,
# - UVA weight offloading works for MoE models with experts in RAM on small GPUs, e.g. Qwen3.8-Flash-Next on 8 GB,
# - native CPU KV offloading restores sliding-window models with an MTP drafter in the full-attention group (Gemma 4),
# - Qwen3.8-Flash-Next and Qwen3.5/3.6/3.8 can run their vision tower on the CPU (QWEN38_VISION_DEVICE=cpu) for
#   image and video input,
# - and Gemma 4 E2B/E4B run on a 4 GB Turing GPU (the T550): embedding offloading, Triton attention tiles for head
#   size 512 on sm_75, a faster exllama kernel without tensor cores (VLLM_EXLLAMA_MAX_SCRATCH_MB,
#   VLLM_EXLLAMA_ROW_CHUNK), and CUDA-core kernels for int4 x int8 linear layers (VLLM_DP4A_W4A8=1) and attention over
#   the int8 KV cache (VLLM_CUDA_CORE_ATTN=1), compiled with the image's nvcc on first use (nvdisasm is added for
#   reading their machine code).
# The new modules of these are separate files: the Python ones in agx_ai/vllm/patches, the CUDA and C++ kernels in
# patches/. It also includes the Gemma 4 checkpoint scripts of agx_ai/vllm/repack and agx_ai/vllm/quantize as
# commands (repack_gemma4_qat.py, quantize_gemma4_ct_embedding.py, quantize_gemma4_assistant.py), and on x86-64 the
# pth-flash-attn kernel (an attention backend plugin, --attention-backend CUSTOM) for int8 KV caches on sm_80/86/89.
# The build context is the root of the repository (Dockerfile.dockerignore), as the Python modules are in agx_ai/vllm.
#
# The tags v0.35 and latest (vLLM v0.35.0, Python 3.14, CUDA 13.2, x86-64) have the patch ported to v0.35.0:
# v0.35.patch (Gemma 4, Qwen3.5/3.8) and, on top of it, v0.35-offload.patch (Qwen4Exp, the experts on the CPU, the
# recurrent Gated DeltaNet prefill), whose parts for small GPUs are active only with their environment variables, and
# v0.35-streamed-tower.patch (Qwen3-VL's vision tower and token embedding in RAM, also only with theirs; see README.md). Used by ../vllm-rtx3090, ../vllm-t550 and ../vllm-rtx-a4000. The default stays v0.34.0 (tag v0.34) for
# the configurations that have not been tested with v0.35.0 yet:
#   docker build -f vllm/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm:v0.35 --build-arg VERSION=v0.35.0-x86_64 \
#       --build-arg PYTHON=3.14 --build-arg CUDA=13-2 \
#       --build-arg PATCH="v0.35.patch v0.35-offload.patch v0.35-streamed-tower.patch" .
# The tag v0.36 (vLLM v0.36.0, PyTorch 2.14, x86-64) has all three in one patch, v0.36.patch, and since 2027-01-01 the
# Qwen4 changes for the RTX 3090 (until then an image of its own). Used by ../vllm-rtx3090, ../vllm-t550 and ../vllm-rtx-a4000.
#   docker build -f vllm/Dockerfile -t ghcr.io/agenttix/agx-ai/vllm:v0.36 --build-arg VERSION=v0.36.0-x86_64 \
#       --build-arg PYTHON=3.14 --build-arg CUDA=13-2 --build-arg PATCH=v0.36.patch .
ARG VERSION=v0.34.0

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.15-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM vllm/vllm-openai:${VERSION}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy
ARG PYTHON=3.12
ARG CUDA=13-0
# The patches of this directory to apply, in this order (several are separated by spaces).
ARG PATCH=v0.34.patch

# nvdisasm (4.9 MB), which the image lacks: cuobjdump -sass needs it, for reading the machine code of the kernels of
# v0.34.patch that are compiled on first use.
# Debugging and profiling tools (~170 MB), which cannot be mounted from the host (README.md#debugging-and-profiling):
# compute-sanitizer (memory and race checks of the CUDA kernels), gdb and cuda-gdb (cuda-gdb-minimal: its TUI builds
# need an older Python than the image's), and perf (Ubuntu's build for its own kernel, which also works on others when
# called directly, e.g. under WSL 2, where only software events such as cpu-clock are available). Nsight Systems and
# Nsight Compute are mounted from the host's installation instead.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-nvdisasm-${CUDA} cuda-sanitizer-${CUDA} cuda-gdb-${CUDA} gdb \
        linux-tools-generic \
    && ln -s "$(ls /usr/lib/linux-tools/*/perf | head -n 1)" /usr/local/bin/perf \
    && rm -rf /var/lib/apt/lists/*

# pth-flash-attn v0.1.0 (https://github.com/noon-at-cgn/pth-flash-attn), the commit vendored by HyperQwen. The CUDA
# build takes ~1 min with 4 jobs. Not on ARM64: it would be compiled under QEMU, and it has no kernels for the
# GPUs of the ARM64 machines (sm_90+). Before the patches, as it does not depend on them (pip --no-deps, and its ops
# module imports only torch), so that a change of the patches does not rebuild it.
ARG TARGETARCH
ARG PTH_FLASH_ATTN_COMMIT=b0d4f7ee228448ecc3d85a2015db208ed8d21954
RUN if [ "$TARGETARCH" = amd64 ]; then \
        TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9" MAX_JOBS=4 pip install --no-cache-dir --no-deps --no-build-isolation \
            "https://github.com/noon-at-cgn/pth-flash-attn/archive/${PTH_FLASH_ATTN_COMMIT}.tar.gz" \
        && python3 -c "import pth_flash_attn.ops"; \
    fi

ARG VLLM=/usr/local/lib/python${PYTHON}/dist-packages/vllm
ARG SRC=agx_ai/vllm/patches
# The dp4a kernels (VLLM_DP4A_W4A8, VLLM_DP4A_CPU_MOE), the CUDA-core attention (VLLM_CUDA_CORE_ATTN) and the
# recurrent Gated DeltaNet prefill (VLLM_GDN_RECURRENT_PREFILL), whose Python modules compile the .cu and .cpp files
# next to them on first use, the CPU vision tower of Qwen3.8-Flash-Next and Qwen3.5/3.6/3.8
# (QWEN38_VISION_DEVICE=cpu), the CPU vision and audio towers of Gemma 4 (GEMMA4_VISION_DEVICE=cpu), and its towers on
# the CUDA cores (VLLM_CUDA_CORE_TOWER, cc_tower.py compiles cc_gemm.cu next to it).
COPY ${SRC}/dp4a_w4a8.py vllm/patches/dp4a_w4a8.cu vllm/patches/dp4a_w4a8_cpu.cpp \
     ${VLLM}/model_executor/kernels/linear/mixed_precision/
COPY ${SRC}/dp4a_moe.py ${VLLM}/model_executor/layers/fused_moe/experts/
COPY ${SRC}/attn_i8.py vllm/patches/attn_i8.cu ${SRC}/qsa_cc.py vllm/patches/qsa_cc.cu ${VLLM}/v1/attention/ops/
COPY ${SRC}/gdn_rec.py vllm/patches/gdn_rec.cu ${SRC}/gdn_state_cache.py ${VLLM}/model_executor/layers/mamba/ops/
COPY ${SRC}/cpu_vision.py ${VLLM}/models/qwen4_exp/nvidia/
COPY ${SRC}/cpu_vision_gemma4.py ${VLLM}/model_executor/models/gemma4_cpu_vision.py
COPY ${SRC}/cc_tower.py vllm/patches/cc_gemm.cu ${VLLM}/model_executor/models/
# Qwen3-VL's vision tower with its weights in RAM (VLLM_STREAM_VISION_TOWER) and the token embedding in RAM
# (VLLM_EMBED_TOKENS_UVA), used by v0.35-streamed-tower.patch.
COPY ${SRC}/streamed_tower.py ${VLLM}/model_executor/models/
# The direct-I/O reader of Qwen4's PLE n-gram table on the SSD (VLLM_PLE_DIRECT_IO, compiles ple_rows.cpp and
# ple_rows_gpu.cu next to it).
COPY ${SRC}/ple_rows.py vllm/patches/ple_rows.cpp vllm/patches/ple_rows_gpu.cu ${VLLM}/models/qwen4_exp/nvidia/
# Qwen4Exp on Ampere GPUs: the experts and the vision tower on a Radeon VII (QWEN4_RVII_LAYERS, QWEN38_VISION_DEVICE=rvii),
# decode kernels, and drafting from the most frequent tokens of draft_vocab.txt (QWEN4_DRAFT_VOCAB), all off or unused on
# other GPUs (../vllm-rtx3090/qwen4.md).
COPY ${SRC}/qwen4_exp/draft_vocab.py ${SRC}/qwen4_exp/moe_decode.py ${SRC}/qwen4_exp/rvii.py \
     ${SRC}/qwen4_exp/rvii_vision.py ${VLLM}/models/qwen4_exp/nvidia/
COPY ${SRC}/qwen4_exp/ops/hc_small_m.py ${SRC}/qwen4_exp/ops/moe_route.py ${SRC}/qwen4_exp/ops/qsa_prefill_topk.py \
     ${VLLM}/models/qwen4_exp/nvidia/ops/
COPY vllm/qwen4_draft_vocab.txt ${VLLM}/models/qwen4_exp/nvidia/draft_vocab.txt
# malloc_trim in every Python process (VLLM_MALLOC_TRIM_INTERVAL), imported by a .pth file at startup.
COPY ${SRC}/malloc_trim.py /usr/local/lib/python${PYTHON}/dist-packages/agx_malloc_trim.py
RUN echo "import agx_malloc_trim" > /usr/local/lib/python${PYTHON}/dist-packages/agx_malloc_trim.pth
COPY vllm/v0.3*.patch /tmp/patches/
RUN for p in ${PATCH}; do patch -p1 -d ${VLLM} < /tmp/patches/$p || exit 1; done \
    && rm -r /tmp/patches
# The checkpoint scripts as commands, named after their directories. The quantize ones import
# agx_ai.vllm.repack.gemma4_qat, which is therefore also installed as a module.
COPY --chmod=755 agx_ai/vllm/repack/gemma4_qat.py /usr/local/bin/repack_gemma4_qat.py
COPY agx_ai/vllm/repack/gemma4_qat.py ${VLLM}/../agx_ai/vllm/repack/
COPY --chmod=755 agx_ai/vllm/quantize/gemma4_ct_embedding.py /usr/local/bin/quantize_gemma4_ct_embedding.py
COPY --chmod=755 agx_ai/vllm/quantize/gemma4_assistant.py /usr/local/bin/quantize_gemma4_assistant.py
