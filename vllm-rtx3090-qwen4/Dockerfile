# vLLM's nightly of 2026-12-11 (commit b94097132, CUDA 13.2) with the fixes of qwen4.patch for Qwen4-35B-A3B on a single
# 24 GB GPU (see README.md). A nightly, as v0.35.0 has an older Qwen4 implementation than the special image
# vllm/vllm-openai:qwen4 used before (no GatedSharedMoEOutput, no compressed top-k blocks); the nightly has all of it.
# - the token embedding can stay in pinned RAM (--offload-backend uva --cpu-offload-params embed_tokens),
# - the mixing projections of the hyper-connections get the checkpoint's quantization config (an optional int8
#   checkpoint, for the 262k variant),
# - pinned memory of exactly their size for the UVA-offloaded weights, and experts offloaded with UVA stay in RAM after
#   the Marlin repack,
# - the vision tower outside the RTX 3090 (QWEN38_VISION_DEVICE=rvii: the Radeon VII's vision service, else the CPU;
#   cpu_vision.py of ../agx_ai/vllm/hyperqwen), so that images and videos take no VRAM of the context, or on vLLM's GPU
#   with its weights in RAM (stream, streamed_vision.py; ../vllm-rtx-a4000-hyperqwen-qwen4),
# and the Radeon VII expert worker's side (rvii.py in the patch) and the micro-batches of offload-overlap, and decode
# kernels for the RTX 3090: the hyper-connections' mixing projections, the MoE routing and the requests to the Radeon
# VII in fewer launches, and drafting from the 49152 most frequent tokens of draft_vocab.txt (QWEN4_DRAFT_VOCAB, see
# README.md).
# The drafter that shares the target's embedding and lm_head, the lm_head's quantization config and the exactly sized PLE
# table are in the nightly now. The base image is pinned by tag and digest. Built by
# ../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml. The build context is the root of the repository
# (Dockerfile.dockerignore), as cpu_vision.py is in agx_ai/vllm/hyperqwen; locally, from there:
#   docker build -f vllm-rtx3090-qwen4/Dockerfile -t <the image> .

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM vllm/vllm-openai:nightly-b94097132064dde40977bb3fd8d4dc211c30f623@sha256:61491ab159c9dfb39994afc38e6994804bd849a2def3430406f630ba375559dc
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

COPY vllm-rtx3090-qwen4/qwen4.patch /tmp/qwen4.patch
COPY agx_ai/vllm/hyperqwen/cpu_vision.py agx_ai/vllm/hyperqwen/streamed_vision.py \
     vllm-rtx3090-qwen4/draft_vocab.txt \
     /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/
RUN cd /usr/local/lib/python3.14/dist-packages \
    && patch -p1 --fuzz 0 < /tmp/qwen4.patch \
    && rm /tmp/qwen4.patch \
    && python3 -m compileall -q vllm/models/qwen4_exp vllm/v1/worker/gpu/mm/encoder_runner.py vllm/utils/torch_utils.py \
       vllm/model_executor/layers/linear.py vllm/model_executor/offloader/uva.py vllm/model_executor/model_loader/utils.py
