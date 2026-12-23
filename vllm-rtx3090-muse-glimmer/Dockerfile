# Muse Glimmer 1.5 30B on one RTX 3090: vLLM's image for the model with a plugin for Meta's INT4 checkpoint, see README.md.
# The build context is the root of the repository (Dockerfile.dockerignore), as the plugin is in agx_ai/vllm/muse_glimmer.
# The base: vllm/vllm-openai:muse-glimmer-15 of 2026-12-21 (vLLM 0.36.0rc1.dev494+g3f8ad8ccd). The tag muse-glimmer is
# from before version 1.5 of the model.
ARG VLLM_IMAGE=vllm/vllm-openai@sha256:7c2f42c2f79cecbca77046bd57f0c61c43295b1d7d48cf63148d7b190f49940f

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM ${VLLM_IMAGE}
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy
# The attention over the 4-bit KV cache of the global layers (sm_86: RTX 3090, RTX A4000)
COPY vllm-rtx3090-muse-glimmer/kernels/ /opt/muse-glimmer/
RUN cd /opt/muse-glimmer && nvcc -std=c++20 -O3 -shared -Xcompiler -fPIC -arch=sm_86 ./*.cu -o libmuse.so
COPY agx_ai/__init__.py /tmp/plugin/agx_ai/
COPY agx_ai/vllm/__init__.py /tmp/plugin/agx_ai/vllm/
COPY agx_ai/vllm/muse_glimmer/ /tmp/plugin/agx_ai/vllm/muse_glimmer/
# The package directory is looked up, as the working directory of the image may have a source checkout.
RUN cd / && SITE="$(python3 -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')/.." \
    && cp -r /tmp/plugin/agx_ai "$SITE/" && rm -r /tmp/plugin \
    && mkdir "$SITE/agx_muse_glimmer-1.0.dist-info" \
    && printf 'Metadata-Version: 2.1\nName: agx-muse-glimmer\nVersion: 1.0\n' > "$SITE/agx_muse_glimmer-1.0.dist-info/METADATA" \
    && printf '[vllm.general_plugins]\nagx_muse_glimmer = agx_ai.vllm.muse_glimmer:register\n' \
        > "$SITE/agx_muse_glimmer-1.0.dist-info/entry_points.txt" \
    && python3 -m compileall -q "$SITE/agx_ai"
