# vLLM for gfx906 (Radeon VII, MI50, MI60) with the fixes of vllm-gfx906.patch (see README.md):
# - exllama GEMM in column chunks for very large matrices (the lm_head), whose scratch buffer would otherwise take
#   1.4-2.4 GiB of the 16 GB,
# - quantized embeddings in the Qwen3.5/3.8 MTP module,
# - the Triton attention backend, which crashed on a missing CommonAttentionMetadata._seq_lens_cpu,
# - the video loader for checkpoints without a video preprocessor config (Gemma 4), which failed on the
#   {backend: class name} mapping of transformers 5.19,
# and with kernels.patch: the kernels of agx_gfx906 for attention over the int8 KV cache and for linear layers with a few
# tokens, less VRAM (the KV cache of Gemma 4's full-attention layers, RoPE tables, the embedding in RAM), and Gemma 4's
# MTP drafter in int4 with a reduced vocabulary.

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM aiinfos/vllm-gfx906-mobydick:v0.30.0.x-rocm7.14-pytorch2.13.0-260726fedb27
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

# llm-compressor for the checkpoint scripts of ../agx_ai/vllm/quantize. It pins compressed-tensors 0.20.1, which
# replaces the 0.17.0 that this vLLM pins (see README.md).
# Their Triton kernels call CUDA's libdevice, which does not compile for AMD; tl.extra.libdevice has the same functions
# for both.
RUN uv pip install --no-cache -p /opt/vllm-venv/bin/python llmcompressor==0.15.0 \
    && cd /opt/vllm-venv/lib/python3.12/site-packages \
    && grep -rlF --include='*.py' tl.extra.cuda.libdevice compressed_tensors llmcompressor \
        | xargs sed -i 's/tl\.extra\.cuda\.libdevice/tl.extra.libdevice/g'

COPY vllm-gfx906.patch /tmp/vllm-gfx906.patch
RUN patch -p1 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/vllm-gfx906.patch \
    && rm /tmp/vllm-gfx906.patch

# The vision towers of Gemma 4 and Qwen3.8 on the CPU (GEMMA4_VISION_DEVICE=cpu, QWEN38_VISION_DEVICE=cpu), so that
# images and videos need no VRAM for them, see README.md.
COPY cpu_onednn.py /opt/vllm-venv/lib/python3.12/site-packages/vllm/model_executor/models/agx_cpu_onednn.py
COPY cpu_vision_gemma4.py /opt/vllm-venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_cpu_vision.py
COPY cpu_vision_qwen.py /opt/vllm-venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_vl_cpu_vision.py
COPY cpu-vision.patch /tmp/cpu-vision.patch
RUN patch -p1 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/cpu-vision.patch \
    && rm /tmp/cpu-vision.patch

# The kernels for gfx906 in HIP (agx_gfx906), compiled here, and the changes that use them. Triton's autotuner allocates a
# buffer of 256 MiB to clear the cache between its runs, which does not fit next to the model: 32 MiB are 8 times the L2
# cache of the Radeon VII.
COPY agx_gfx906 /opt/vllm-venv/lib/python3.12/site-packages/vllm/agx_gfx906
COPY kernels.patch /tmp/kernels.patch
RUN patch -p1 -d /opt/vllm-venv/lib/python3.12/site-packages/vllm < /tmp/kernels.patch \
    && rm /tmp/kernels.patch \
    && cd /opt/vllm-venv/lib/python3.12/site-packages/vllm/agx_gfx906 \
    && for k in attn gemv; do \
        hipcc -O3 --offload-arch=gfx906 -std=c++17 -fPIC -shared -ffast-math -fhonor-infinities \
            -o libagx_$k.so $k.hip || exit 1; \
    done \
    && sed -i 's/cache_size = 256 \* 1024 \* 1024/cache_size = 32 * 1024 * 1024/' \
        /opt/vllm-venv/lib/python3.12/site-packages/triton/backends/amd/driver.py \
    && grep -q 'cache_size = 32 \* 1024 \* 1024' /opt/vllm-venv/lib/python3.12/site-packages/triton/backends/amd/driver.py

# The driver wipes mapped memory (expandable_segments) when the VRAM is almost full, e.g. while Triton's autotuner runs at
# the first start: vram_guard.c refuses the last 48 MiB (VRAM_GUARD_MIB).
COPY vram_guard.c /tmp/vram_guard.c
RUN gcc -O2 -Wall -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -o /usr/local/lib/libvram_guard.so \
        /tmp/vram_guard.c -ldl \
    && rm /tmp/vram_guard.c
ENV LD_PRELOAD=/usr/local/lib/libvram_guard.so

# The first start of a configuration compiles the kernels in a process of its own (README.md), once per image build.
COPY --chmod=755 vllm_serve_warm.py /usr/local/bin/vllm-serve-warm
RUN date +%s%N > /usr/local/share/agx-build-id
