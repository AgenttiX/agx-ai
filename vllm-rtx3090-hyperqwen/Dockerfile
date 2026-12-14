# HyperQwen (https://github.com/syv-ai/HyperQwen, the image of its commit 5db33c8, vLLM 0.34.0) with image and video input: the
# vision tower of Qwen3.8-27B runs on the Radeon VII (rvii_vision/server.py) or the CPU (cpu_vision.py, both in
# agx_ai/vllm/hyperqwen), and its inputs
# stay on the CPU (hyperqwen-vision.patch), so that it takes no VRAM. Its pth-flash-attn kernel can also read vLLM's
# int4_per_token_head KV cache (pthfa-int4/), for twice the context: PTH_KV_DTYPE=int4_per_token_head (with PTH_FA=1)
# selects it in the launcher; unset, the KV cache stays int8_per_token_head. See README.md.
# The build context is the root of the repository (Dockerfile.dockerignore), as cpu_vision.py is in agx_ai/vllm/hyperqwen.

# The base image, pinned by digest: HyperQwen's commit 5db33c8 (2026-12-14, vLLM 0.34.0), the tag 5db33c8 (agx-z2e since
# 2026-12-15, ../vllm-rtx-a4000 since 2026-12-14). Upstream built the commit twice (08:41 and 21:07 UTC, the digest of the
# tag sha-5db33c8 is the later build) with the same layers; this is the earlier one. Until 2026-12-15 the default was
# a174374 (sha256:fb08c1dace236a9256264a8980600474a166dde0423e3fb4e7eefbcc3e6475ff), the tag v0.34 of agx-z2e.
ARG HYPERQWEN=ghcr.io/syv-ai/hyperqwen@sha256:dce64983a0ad12edf2e4d2e5802328b0c15fffb62e6d5f439e477e44c32e7eb8

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM ${HYPERQWEN}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

COPY agx_ai/vllm/hyperqwen/cpu_vision.py /app/venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_vl_cpu_vision.py
COPY vllm-rtx3090-hyperqwen/hyperqwen-vision.patch /tmp/
RUN patch -p1 --fuzz 0 -d /app/venv/lib/python3.12/site-packages/vllm < /tmp/hyperqwen-vision.patch \
    && rm /tmp/hyperqwen-vision.patch

# The int4 KV cache in pth-flash-attn (pthfa-int4/README.md). install.sh skips the build when its stamp matches the
# (unchanged) pinned sources, so the stamp is removed first; the int8 kernels are compiled unchanged.
COPY vllm-rtx3090-hyperqwen/pthfa-int4/pthfa-int4.patch /tmp/
RUN patch -p1 -d pthfa < /tmp/pthfa-int4.patch && rm /tmp/pthfa-int4.patch \
    && rm -f venv/lib/python3.12/site-packages/pth_flash_attn/.pthfa-stamp \
    && PY=venv/bin/python bash pthfa/install.sh \
    && sed -i 's/--attention-backend CUSTOM --kv-cache-dtype int8_per_token_head"/--attention-backend CUSTOM --kv-cache-dtype ${PTH_KV_DTYPE:-int8_per_token_head}"/' \
        single-user/start_qwen.sh \
    && grep -q 'kv-cache-dtype ${PTH_KV_DTYPE:-int8_per_token_head}' single-user/start_qwen.sh
