# Mistral 5 Nano (NemoChonk 95B-A7B) on Ampere GPUs, with the experts that do not fit in the VRAM in RAM, see README.md.
# Shared by ../vllm-rtx3090-mistral5 (one RTX 3090) and ../vllm-rtx-a4000-mistral5 (two RTX A4000).
# - Base: vLLM v0.36.0, which is 24 commits after the commit that Mistral's fork is based on (5443de9, 2026-12-15).
# - Mistral's fork of vLLM (https://github.com/mistral/Mistral5-NemoChonk-Preview), pinned by commit. It differs from its
#   base only in Python code, mistral_common and the FlashMLA version (whose new kernels are only for Blackwell), so the
#   difference of the two Python packages is applied to the one of the image as a patch (without fuzz: the build fails if a
#   newer vLLM changes the same lines).
# - nemochonk.patch and agx_ai/vllm/nemochonk: Ampere (the fork supports only Hopper and Blackwell) and the offloaded experts.
# The build context is the root of the repository (Dockerfile.dockerignore).
ARG VLLM_IMAGE=vllm/vllm-openai:v0.36.0-x86_64

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM docker.io/library/alpine:3 AS fork
ARG NEMOCHONK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
# The commit of vLLM that the fork is based on
ARG FORK_BASE=5443de9e975463966b139b7d0432f074b3f0cfc2
ADD https://github.com/mistral/Mistral5-NemoChonk-Preview.git#${NEMOCHONK_COMMIT} /fork
ADD https://github.com/vllm-project/vllm.git#${FORK_BASE} /base
RUN apk add --no-cache diffutils && cd / && { diff -ruN base/vllm fork/vllm > /fork.patch; [ $? -eq 1 ]; } \
    && ! grep -q '^Binary files' /fork.patch

FROM ${VLLM_IMAGE}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy
COPY --from=fork /fork.patch /tmp/
COPY vllm-mistral5/nemochonk.patch /tmp/
COPY agx_ai/vllm/nemochonk/ /tmp/nemochonk/
# The CPU experts and their CUDA bridge (AVX2 for the Zen 2 CPUs, sm_86 for the Ampere GPUs), and the ranking of the experts
COPY vllm-mistral5/experts/ /opt/nemochonk/
# The token ids of the MTP head's drafts, the most frequent first (agx_draft.py)
COPY vllm-mistral5/draft_vocab.txt /opt/nemochonk/
RUN cd /opt/nemochonk && g++ -std=c++20 -O3 -march=znver2 -fPIC -c server.cpp -o /tmp/server.o \
    && nvcc -std=c++20 -O3 -shared -Xcompiler -fPIC -arch=sm_86 bridge.cu indexer.cu hot.cu placement.cu predict.cu push.cu /tmp/server.o -o libexperts.so \
    && rm /tmp/server.o
# The package directory is looked up, as the working directory of the image may have a source checkout.
RUN cd / && SITE="$(python3 -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')" \
    && patch -p1 --fuzz 0 -d "$SITE/.." < /tmp/fork.patch \
    && patch -p1 --fuzz 0 -d "$SITE/.." < /tmp/nemochonk.patch \
    && cp /tmp/nemochonk/*.py "$SITE/models/mistral/mistral_large5/nvidia/" \
    && mv "$SITE/models/mistral/mistral_large5/nvidia/agx_draft_count.py" "$SITE/v1/spec_decode/dynamic/" \
    && python3 -m compileall -q "$SITE/models/mistral" \
    && rm -r /tmp/nemochonk /tmp/fork.patch /tmp/nemochonk.patch \
    && (uv pip install --system --no-cache "mistral_common[image]==2.0.0rc1" \
        || python3 -m pip install --no-cache-dir "mistral_common[image]==2.0.0rc1")
