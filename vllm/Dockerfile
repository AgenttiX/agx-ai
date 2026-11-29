# vLLM v0.33.0 (CUDA 13.0) with the fixes of vllm.patch (see README.md):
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
# It also includes the Gemma 4 checkpoint scripts (repack_gemma4_qat.py, quantize_gemma4_ct_embedding.py) as commands,
# and on x86-64 the pth-flash-attn kernel (an attention backend plugin, --attention-backend CUSTOM) for int8 KV caches
# on sm_80/86/89.
FROM vllm/vllm-openai:v0.33.0

# nvdisasm (4.9 MB), which the image lacks: cuobjdump -sass needs it, for reading the machine code of the kernels of
# vllm.patch that are compiled on first use.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cuda-nvdisasm-13-0 \
    && rm -rf /var/lib/apt/lists/*

COPY vllm.patch /tmp/vllm.patch
RUN patch -p1 -d /usr/local/lib/python3.12/dist-packages/vllm < /tmp/vllm.patch \
    && rm /tmp/vllm.patch
# pth-flash-attn v0.1.0 (https://github.com/noon-at-cgn/pth-flash-attn), the commit vendored by HyperQwen. The CUDA
# build takes ~1 min with 4 jobs. Not on ARM64: it would be compiled under QEMU, and it has no kernels for the
# GPUs of the ARM64 machines (sm_90+).
ARG TARGETARCH
ARG PTH_FLASH_ATTN_COMMIT=b0d4f7ee228448ecc3d85a2015db208ed8d21954
RUN if [ "$TARGETARCH" = amd64 ]; then \
        TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9" MAX_JOBS=4 pip install --no-cache-dir --no-deps --no-build-isolation \
            "https://github.com/noon-at-cgn/pth-flash-attn/archive/${PTH_FLASH_ATTN_COMMIT}.tar.gz" \
        && python3 -c "import pth_flash_attn.ops"; \
    fi
# quantize_gemma4_ct_embedding.py imports repack_gemma4_qat from its own directory.
COPY --chmod=755 repack_gemma4_qat.py quantize_gemma4_ct_embedding.py /usr/local/bin/
