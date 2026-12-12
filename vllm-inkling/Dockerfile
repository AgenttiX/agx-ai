# vLLM v0.35.0 with Inkling 2 Mini (vllm-project/vllm#69028), which runs on Ampere (sm_80/86/89, e.g. the RTX 3090) by
# itself since then, and inkling-sm86.patch: below SM90, the bf16 projections of decoding steps use the Triton low-M
# kernels of SM12x instead of cuBLAS, without programmatic dependent launch.
# inkling-cpu-vision.patch runs the vision encoder on the CPU with INKLING2_VISION_DEVICE=cpu (PyTorch versions of its
# Triton ops, fp32), so that images take no VRAM.
# inkling-int8-cpu-experts.patch adds two options (additional-config of the configurations): int8 attention
# projections, LM head and embedding (inkling2_int8_weights: 1.46 GiB less, decoding 1.35 times as fast), and the
# routed experts of some layers in pinned RAM, read over PCIe (inkling2_cpu_expert_layers).
# Other GPUs take the same paths as upstream. ../vllm/v0.35.patch is not applied: its fixes are for Qwen3.5/3.8, Gemma 4,
# Triton attention and CPU KV offloading, none of which Inkling 2 uses (it has its own attention).

# py-spy for seeing what the Python processes do, e.g. `docker exec --privileged <container> py-spy dump --pid <pid>`.
# It is a static binary that reads the memory of the Python process from the outside, so the Python version of this
# stage does not have to match that of the image. The version of py-spy is the same as in uv.lock.
FROM docker.io/library/python:3.14-slim AS py-spy
RUN pip install --no-cache-dir --root-user-action=ignore py-spy==0.4.4

FROM vllm/vllm-openai:v0.35.0
COPY --from=py-spy /usr/local/bin/py-spy /usr/local/bin/py-spy

COPY inkling-sm86.patch inkling-cpu-vision.patch inkling-int8-cpu-experts.patch /tmp/
# The package directory is looked up, as the Python version changes between releases. find_spec does not import vllm.
RUN VLLM_DIR="$(python3 -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')" \
    && test -f "$VLLM_DIR/models/inkling2/quant_config.py" \
    && patch -p1 --fuzz 0 -d "$VLLM_DIR" < /tmp/inkling-sm86.patch \
    && patch -p1 --fuzz 0 -d "$VLLM_DIR" < /tmp/inkling-cpu-vision.patch \
    && patch -p1 --fuzz 0 -d "$VLLM_DIR" < /tmp/inkling-int8-cpu-experts.patch \
    && rm /tmp/inkling-*.patch
