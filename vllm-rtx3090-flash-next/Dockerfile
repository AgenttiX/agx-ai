# The single-RTX-3090 runtime of Qwen3.8-Flash-Next (https://github.com/DominikBucko/qwen38-flash-next-3090, v0.1.0
# release image) with image and video input and agx-ai's changes, see README.md:
# - flash-next.patch: the model (vision on the CPU, int8 lm_head: int8_skinny.py, the optional Triton kernel of the
#   Gated DeltaNet's MTP decode: gdn_mtp_triton.py, the hyper-connections' mix in two launches in decode:
#   decode_kernels.py), the serve script and the optional decode-only torch.compile,
# - vllm-mm.patch: image and video inputs that stay on the CPU, and a pixel budget of their own for videos,
# - cpu-moe.patch: the hooks of the CPU expert kernel and the GPU bridge for the code in cpu_moe/ (integer activation
#   modes, thread priority, prefetch and loader threads, the Radeon VII worker of rvii_experts/, pre-gating hints,
#   8-token decode requests in BF16, the optional skipping of experts with a small routing weight),
# - cpu-experts.patch: the Python side of those (cpu_experts.py), the Radeon VII in prefill (rvii_prefill.py), 1 GiB
#   huge pages for the expert arena (expert_store.py),
# - mtp-adaptive.patch: the optional adaptive MTP depth in the scheduler (mtp_adaptive.py), the model runner and the
#   drafter.
# The build context is the root of the repository (Dockerfile.dockerignore), as the Python modules are in
# agx_ai/vllm/flash_next.

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.15-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM ghcr.io/dominikbucko/qwen38-flash-next-3090@sha256:7f176605b59c462af21b1b62fd854f9f3cca96e3d11a295581297483d45490a3
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

ARG VLLM=/usr/local/lib/python3.12/dist-packages/vllm
ARG SRC=agx_ai/vllm/flash_next
COPY ${SRC}/cpu_vision.py ${SRC}/abliteration.py ${SRC}/int8_skinny.py ${VLLM}/models/qwen3_8_flash_next/nvidia/
# Optional refusal-direction removal (QWEN38_ABLITERATION, README.md): the shipped directions
COPY vllm-rtx3090-flash-next/abliteration /opt/qwen38/abliteration
COPY ${SRC}/mtp_adaptive.py ${VLLM}/v1/core/sched/agx_mtp_adaptive.py
COPY ${SRC}/host_kv.py ${VLLM}/v1/agx_host_kv.py
COPY ${SRC}/route_bias.py ${VLLM}/models/qwen3_8_flash_next/nvidia/agx_route_bias.py
# Fewer launches in decode (QWEN38_DECODE_KERNELS, changelog.md: Decode kernels): imported by the patched hyperconnection.py
COPY ${SRC}/decode_kernels.py ${VLLM}/models/qwen3_8_flash_next/nvidia/agx_decode_kernels.py
COPY ${SRC}/gdn_mtp_triton.py ${VLLM}/model_executor/layers/mamba/gdn/agx_gdn_mtp_triton.py
COPY vllm-rtx3090-flash-next/rvii_experts/rvii_protocol.h vllm-rtx3090-flash-next/cpu_moe/ ${SRC}/rvii_prefill.py \
     ${VLLM}/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/
COPY vllm-rtx3090-flash-next/flash-next.patch vllm-rtx3090-flash-next/vllm-mm.patch \
     vllm-rtx3090-flash-next/cpu-moe.patch vllm-rtx3090-flash-next/cpu-experts.patch \
     vllm-rtx3090-flash-next/mtp-adaptive.patch vllm-rtx3090-flash-next/host-kv.patch /tmp/patches/
RUN for p in flash-next vllm-mm cpu-moe cpu-experts mtp-adaptive host-kv; do patch -p1 -d / < /tmp/patches/$p.patch || exit 1; done \
    && rm -r /tmp/patches
