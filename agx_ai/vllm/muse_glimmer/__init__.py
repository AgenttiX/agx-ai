"""Muse Glimmer 1.5 30B on one Ampere GPU with vLLM: Meta's INT4 checkpoint as it is published.

A plugin of vLLM (``vllm.general_plugins``), which vLLM loads in each of its processes:

- ``fq4``: the quantization method ``fractional_q4`` of the checkpoint and its drafter (int4 weights with fractional
  zero points, int8 activations), with the Triton kernels of ``fq4_kernels``.
- ``model``: vLLM's model with the vision tower's weights unpacked at load and kept in RAM (``streamed_vision``).
- ``encoder_ram``: the pixels and embeddings of images and videos in RAM.
- ``kv_cache``: the 4-bit KV cache of the global attention layers that the checkpoint was trained with.
- ``lookup``: drafts from the request's own tokens, next to those of the DFlash2 drafter.

See ``vllm-rtx3090-muse-glimmer/README.md``.
"""

from __future__ import annotations

_STATE: dict[str, bool] = {"registered": False}


def register() -> None:
    """Register everything in vLLM. Called by vLLM in each of its processes, possibly more than once."""
    if _STATE["registered"]:
        return
    _STATE["registered"] = True
    from agx_ai.vllm.muse_glimmer import (  # noqa: PLC0415 (vLLM exists only in the image)
        encoder_ram,
        fq4,
        kv_cache,
        lookup,
    )

    fq4.register()
    kv_cache.register()
    encoder_ram.register()
    lookup.register()
    from vllm import ModelRegistry  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    for name in ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM"):
        ModelRegistry.register_model(name, "agx_ai.vllm.muse_glimmer.model:AgxMuseGlimmerForCausalLM")
