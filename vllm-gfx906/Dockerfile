# syntax=docker/dockerfile:1.7
# The base image of the vLLM configurations for gfx906 (Radeon VII, MI50, MI60): vLLM v0.36.0 for gfx906 from
# KIntegrated/vllm-gfx906-mobydick (branch gfx906/v0.36.0, a fork of ai-infos/vllm-gfx906-mobydick, see README.md),
# built like ai-infos's docker/Dockerfile.gfx906 of v0.30.0.x with the same pins: PyTorch 2.13.0 for gfx906 with
# ROCm 7.14 (mixa3607/pytorch-gfx906), Triton v3.8.0 and ai-infos/flash-attention-gfx906.
#
# Built by ../.github/workflows/deploy-docker-vllm-radeon-vii.yml when this file changes (tag v<vLLM version>,
# ~1.5-2.5 h with MAX_JOBS=4), before the image of ../vllm-radeon-vii on it.
# Locally, from the root of the repository (~25 min with MAX_JOBS=12 on a Threadripper 3970X):
#   docker build --build-arg MAX_JOBS=12 -t ghcr.io/agenttix/agx-ai/vllm-gfx906-base:v0.36.0 vllm-gfx906
# ../vllm-radeon-vii/Dockerfile uses it.

# mixa3607/pytorch-gfx906:v2.13.0-rocm-7.14
ARG BASE_IMAGE=docker.io/mixa3607/pytorch-gfx906@sha256:269e24c70e22b1f9cd948c4b18e6f78a2183370739ea56da6b9d2c45e6932e77

FROM ${BASE_IMAGE} AS base
ARG UV_VERSION=0.12.23
ARG UV_SHA256=9167d72b3319674b6303c4cbe071854bba13ebdf3d76b1a7cbdc175471fb66d6
ADD --checksum=sha256:${UV_SHA256} https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 uv-x86_64-unknown-linux-gnu/uv && rm /tmp/uv.tar.gz
ENV VIRTUAL_ENV=/opt/vllm-venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
ENV USE_ROCM=1 PYTORCH_ROCM_ARCH=gfx906 VLLM_TARGET_DEVICE=rocm
ENV FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
RUN uv venv --python 3.12 --system-site-packages "$VIRTUAL_ENV"
# Keep the gfx906 builds of PyTorch of the base image: upstream v0.36.0 wants torch 2.14.0, which the fork does not use.
RUN "$VIRTUAL_ENV/bin/python" -c "import torch; assert torch.__version__.split('.')[:2] == ['2', '13'], torch.__version__; assert torch.version.hip and torch.version.hip.startswith('7.14'), torch.version.hip; open('/opt/gfx906-constraints.txt', 'w').write('torch==' + torch.__version__ + '\ntriton==3.8.0\n')" \
    && printf 'torch\ntorchvision\ntorchaudio\n' > /opt/gfx906-excludes.txt
ENV UV_CONSTRAINT=/opt/gfx906-constraints.txt UV_EXCLUDE=/opt/gfx906-excludes.txt

FROM base AS build_base
ARG MAX_JOBS=16
ENV MAX_JOBS=${MAX_JOBS} CMAKE_BUILD_PARALLEL_LEVEL=${MAX_JOBS}
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl ninja-build pkg-config protobuf-compiler \
    libprotobuf-dev libdrm-dev ca-certificates && rm -rf /var/lib/apt/lists/*
RUN uv pip install build ninja 'cmake>=3.26.1,<4' pybind11 packaging \
    'setuptools>=77.0.3,<80.0.0' setuptools-scm setuptools-rust wheel jinja2 psutil einops

# Official Triton v3.8.0, with code generation for gfx906.
FROM build_base AS build_triton
ARG TRITON_REV=c01b6774b1865984607d89d89d3a10833de92037
RUN git init /src/triton && git -C /src/triton remote add origin https://github.com/triton-lang/triton.git \
    && git -C /src/triton fetch --depth=1 origin "$TRITON_REV" && git -C /src/triton checkout --detach FETCH_HEAD
WORKDIR /src/triton
RUN uv pip install -r python/requirements.txt
RUN TRITON_APPEND_CMAKE_ARGS="-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON" TRITON_CODEGEN_BACKENDS=amd \
    uv build --wheel --no-build-isolation --out-dir /wheels/triton

FROM build_base AS build_flash_attn
ARG FLASH_ATTN_REV=0ac8e77b2a6cf773ecf17bc486e1a11fe1e066e0
COPY --from=build_triton /wheels/triton /wheels/triton
RUN uv pip install --no-deps /wheels/triton/*.whl
RUN git init /src/flash-attention && git -C /src/flash-attention remote add origin https://github.com/ai-infos/flash-attention-gfx906.git \
    && git -C /src/flash-attention fetch --depth=1 origin "$FLASH_ATTN_REV" && git -C /src/flash-attention checkout --detach FETCH_HEAD \
    && git -C /src/flash-attention submodule update --init --recursive
WORKDIR /src/flash-attention
RUN FLASH_ATTENTION_FORCE_BUILD=TRUE uv build --wheel --no-build-isolation --out-dir /wheels/flash-attn

FROM build_flash_attn AS build_vllm
RUN uv pip install --no-deps /wheels/flash-attn/*.whl
# gfx906/v0.36.0 (2026-12-26): upstream v0.36.0 merged into the gfx906 fork, the commit of the fork's own image. The later
# commits of the branch change only Mistral 5's sparse attention.
ARG VLLM_REPO=https://github.com/KIntegrated/vllm-gfx906-mobydick.git
ARG VLLM_SOURCE_COMMIT=21a5dc65cd7cf169b455d86881b0b2e970767076
RUN git init /src/vllm && git -C /src/vllm remote add origin "$VLLM_REPO" \
    && git -C /src/vllm fetch --depth=1 origin "$VLLM_SOURCE_COMMIT" && git -C /src/vllm checkout --detach FETCH_HEAD
WORKDIR /src/vllm
ARG VLLM_VERSION=0.36.0+gfx906.21a5dc65cd7c
ENV VLLM_VERSION_OVERRIDE=${VLLM_VERSION} VLLM_RS_BUILD_VERSION=${VLLM_VERSION} VLLM_REQUIRE_RUST_FRONTEND=1
RUN uv pip install -r requirements/rocm.txt \
    && "$VIRTUAL_ENV/bin/python" -c "import torch; assert 'torch==' + torch.__version__ in open('/opt/gfx906-constraints.txt').read().splitlines(), torch.__version__"
RUN bash tools/build_rust.sh
RUN uv build --wheel --no-build-isolation --out-dir /wheels/vllm
RUN "$VIRTUAL_ENV/bin/python" -c "import glob, runpy, zipfile; w=zipfile.ZipFile(glob.glob('/wheels/vllm/*.whl')[0]); names=w.namelist(); assert any(n.startswith('vllm/_gfx906_fa_C') and n.endswith('.so') for n in names); assert 'vllm/gfx906_fa/gfx906_fa_backend.py' in names; assert 'vllm/vllm-rs' in names; modules=runpy.run_path('tools/build_rust.py')['rust_py_extension_module_names'](); assert all(any(n.startswith('vllm/'+m+'.') and n.endswith('.so') for n in names) for m in modules)"
RUN uv pip freeze > /wheels/vllm/build-dependencies.txt

FROM base AS final
ARG VLLM_SOURCE_COMMIT=21a5dc65cd7cf169b455d86881b0b2e970767076
ARG VLLM_VERSION=0.36.0+gfx906.21a5dc65cd7c
ARG TRITON_REV=c01b6774b1865984607d89d89d3a10833de92037
ARG FLASH_ATTN_REV=0ac8e77b2a6cf773ecf17bc486e1a11fe1e066e0
LABEL org.opencontainers.image.source="https://github.com/AgenttiX/agx-ai" \
    org.opencontainers.image.description="vLLM v0.36.0 for gfx906 (KIntegrated/vllm-gfx906-mobydick)" \
    org.opencontainers.image.revision=${VLLM_SOURCE_COMMIT} \
    org.opencontainers.image.version=${VLLM_VERSION} \
    io.gfx906.triton.revision=${TRITON_REV} \
    io.gfx906.flash-attention.revision=${FLASH_ATTN_REV}
COPY --from=build_triton /wheels/triton /wheels/triton
COPY --from=build_vllm /wheels /wheels
RUN uv pip install /wheels/triton/*.whl /wheels/flash-attn/*.whl /wheels/vllm/*.whl \
    && "$VIRTUAL_ENV/bin/python" -c "import torch, triton; from vllm import _gfx906_fa_C; assert 'torch==' + torch.__version__ in open('/opt/gfx906-constraints.txt').read().splitlines(), torch.__version__; assert torch.version.hip and triton.__version__ == '3.8.0'; print(_gfx906_fa_C.forward)" \
    && mkdir -p /usr/share/vllm-gfx906 \
    && cp /wheels/vllm/build-dependencies.txt /usr/share/vllm-gfx906/ \
    && uv pip freeze > /usr/share/vllm-gfx906/runtime-dependencies.txt \
    && rm -rf /wheels
WORKDIR /workspace
CMD ["/bin/bash"]
