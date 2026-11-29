"""Code of the vLLM configurations of this repository that runs inside their images or next to them.

The modules of :mod:`agx_ai.vllm.flash_next` are copied into the vLLM of the Qwen3.8-Flash-Next image or the Radeon
VII expert worker's image (``vllm-rtx3090-flash-next``), or are scripts for the host. Their dependencies (vLLM, PyTorch,
Triton) are in the ``vllm`` extra of this project, for linting: ``uv sync --extra vllm``.
"""
