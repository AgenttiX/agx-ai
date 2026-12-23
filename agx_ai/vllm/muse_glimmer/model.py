"""vLLM's model of Muse Glimmer 1.5 for Meta's INT4 checkpoint, with the vision tower's weights in RAM."""

from __future__ import annotations

from collections.abc import Iterable
import os
from typing import Any

import torch
from vllm.logger import init_logger  # pyrefly: ignore[missing-import]
from vllm.model_executor.models import muse_glimmer as vllm_muse_glimmer  # pyrefly: ignore[missing-import]

from agx_ai.vllm.muse_glimmer import fq4, host_tensor, streamed_vision, vision_weights

logger: Any = init_logger(__name__)
#: vLLM's module, whose newer functions the type checker's version of vLLM does not have
muse_glimmer: Any = vllm_muse_glimmer

_vllm_can_pack_output_gate = muse_glimmer._can_pack_output_gate  # noqa: SLF001


def _can_pack_output_gate(vllm_config: Any, prefix: str) -> bool:
    """Compute the attention's gate with Q, K and V, as they have the same (quantized) input."""
    quant = vllm_config.quant_config
    if quant is not None and quant.get_name() == fq4.NAME:
        return vllm_config.parallel_config.tensor_parallel_size == 1
    return _vllm_can_pack_output_gate(vllm_config, prefix)


muse_glimmer._can_pack_output_gate = _can_pack_output_gate  # noqa: SLF001



class _RopeRows:
    """The rows of the RoPE table (in RAM) for the tokens of a step, read once instead of in each of the 39 layers."""

    def __init__(self) -> None:
        self.rows: torch.Tensor | None = None
        self.index: torch.Tensor | None = None
        self.qk_norm_rope: Any = muse_glimmer.fused_weightless_qk_norm_rope
        self.forward: Any = muse_glimmer.MuseGlimmerModel.forward

    def patched_forward(self, model: Any, *args: Any, **kwargs: Any) -> Any:
        """``MuseGlimmerModel.forward``, for a new step."""
        self.rows = self.index = None
        try:
            return self.forward(model, *args, **kwargs)
        finally:
            self.rows = self.index = None

    def patched_qk_norm_rope(self, qkv: Any, positions: torch.Tensor, table: torch.Tensor | None, *args: Any) -> Any:
        """``fused_weightless_qk_norm_rope`` with the rows of the step as the table."""
        if table is None:
            return self.qk_norm_rope(qkv, positions, table, *args)
        if self.rows is None:
            self.rows = table.index_select(0, positions)
            self.index = torch.arange(positions.shape[0], device=positions.device, dtype=positions.dtype)
        return self.qk_norm_rope(qkv, self.index, self.rows, *args)


_rope_rows = _RopeRows()
muse_glimmer.fused_weightless_qk_norm_rope = _rope_rows.patched_qk_norm_rope


def _forward(model: Any, *args: Any, **kwargs: Any) -> Any:
    return _rope_rows.patched_forward(model, *args, **kwargs)


muse_glimmer.MuseGlimmerModel.forward = _forward
# The patches of 14 x 14 pixels that the tower encodes at once (an image or two frames of a video are never split)
muse_glimmer._VISION_MAX_PATCHES_PER_CHUNK = int(os.environ.get("MUSE_VISION_PATCHES", "8192"))  # noqa: SLF001


class AgxMuseGlimmerForCausalLM(vllm_muse_glimmer.MuseGlimmerForCausalLM):
    """Muse Glimmer with the packed vision weights of the INT4 checkpoint and the tower streamed from RAM."""

    def __init__(self, *, vllm_config: Any, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.stream_vision: bool = False
        tower: Any = self.vision_encoder
        if not streamed_vision.enabled() or not isinstance(tower, muse_glimmer.MuseGlimmerVisionEncoder):
            return
        weight = next(iter(tower.transformer.parameters()), None)
        if weight is None:  # language-model-only
            return
        self.stream_vision = True
        for layer in tower.transformer:
            streamed_vision.chunk_mlp(layer.mlp)
        self.vision_device: torch.device = weight.device
        # The layers never are in the VRAM, also not while the weights are loaded.
        for param in tower.transformer.parameters():
            param.data = param.data.cpu()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the weights of the checkpoint."""
        loaded = super().load_weights(vision_weights.unpack(weights))
        if self.stream_vision:
            tower: Any = self.vision_encoder
            streamed_vision.StreamedTower(tower, tower.transformer, self.vision_device)
            for module in (tower.conv1_linear, self.vision_adapter, self.vision_projection):
                host_tensor.parameters_to_ram(module)
            logger.info("The weights of the vision tower's %d layers are in pinned RAM.", len(tower.transformer))
        # The table of 1M positions takes 256 MiB. The drafter uses the same one.
        logger.info("RoPE tables of %.0f MiB are in pinned RAM.", host_tensor.ropes_to_ram() / 2**20)
        torch.cuda.empty_cache()
        return loaded
