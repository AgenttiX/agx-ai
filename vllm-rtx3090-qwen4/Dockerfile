# vLLM's Qwen4 release image (vllm/vllm-openai:qwen4, vLLM commit f247de72b, CUDA 13.2, 2026-12-04) with the fixes of
# qwen4.patch for Qwen4-35B-A3B on a single 24 GB GPU (see README.md):
# - the MTP drafter shares the target's token embedding and lm_head instead of allocating its own BF16 copies
#   (2 x 0.97 GiB, which did not fit next to the model),
# - the token embedding can stay in pinned RAM (--offload-backend uva --cpu-offload-params embed_tokens),
# - the lm_head gets the checkpoint's quantization config, so that an int8 lm_head loads,
# - the mixing projections of the hyper-connections too (an optional int8 checkpoint, for the 262k variant),
# - pinned memory of exactly its size for the PLE table (41.9 GB, which PyTorch rounded up to 64 GiB) and the
#   UVA-offloaded weights, and experts offloaded with UVA stay in RAM after the Marlin repack,
# - the vision tower outside the RTX 3090 (QWEN38_VISION_DEVICE=rvii: the Radeon VII's vision service, else the CPU;
#   cpu_vision.py of ../agx_ai/vllm/hyperqwen), so that images and videos take no VRAM of the context,
# and the Radeon VII expert worker's side (rvii.py in the patch) and the micro-batches of offload-overlap, and decode
# kernels for the RTX 3090: the hyper-connections' mixing projections, the MoE routing and the requests to the Radeon
# VII in fewer launches, and drafting from the 49152 most frequent tokens of draft_vocab.txt (QWEN4_DRAFT_VOCAB, see
# README.md).
# The base image is pinned by the digest of the qwen4 tag of 2026-12-04. Built by
# ../.github/workflows/deploy-docker-vllm-rtx3090-qwen4.yml. The build context is the root of the repository
# (Dockerfile.dockerignore), as cpu_vision.py is in agx_ai/vllm/hyperqwen; locally, from there:
#   docker build -f vllm-rtx3090-qwen4/Dockerfile -t <the image> .
FROM vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286

COPY vllm-rtx3090-qwen4/qwen4.patch /tmp/qwen4.patch
COPY agx_ai/vllm/hyperqwen/cpu_vision.py vllm-rtx3090-qwen4/draft_vocab.txt \
     /usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/
RUN cd /usr/local/lib/python3.14/dist-packages \
    && patch -p1 < /tmp/qwen4.patch \
    && rm /tmp/qwen4.patch \
    && python3 -m compileall -q vllm/models/qwen4_exp vllm/v1/worker/gpu/mm/encoder_runner.py vllm/utils/torch_utils.py \
       vllm/model_executor/layers/linear.py vllm/model_executor/offloader/uva.py vllm/model_executor/model_loader/utils.py
