# SPDX-License-Identifier: Apache-2.0
"""The vision tower of Qwen4Exp (Qwen3.8-Flash-Next) on the CPU (agx-ai, see ../vllm/README.md).

On a small GPU, every MiB of VRAM is needed for the language model and its KV cache: the vision tower would need
0.84 GiB for its weights and ~1 GiB of activations for a 1280x960 image. Here it runs with transformers' Qwen3-VL
vision model (the same architecture and weight names) in FP32 on the CPU, outside vLLM's memory accounting, CUDA graphs
and torch.compile. Selected with QWEN38_VISION_DEVICE=cpu, with QWEN38_VISION_THREADS threads (default: PyTorch's).
The model sets mm_encoder_inputs_on_cpu, so that the encoder runner leaves the pixel values on the CPU, and only the
embeddings (2560 values per token in BF16) are copied to the GPU. Zen 2 has no fast BF16, so FP32 is 3.5 times as fast
as BF16 there. With mm_device_do_normalize (the default since vLLM v0.33), the processor sends raw uint8 pixels,
and the model's input normalization (input_norm) is applied here on the CPU too. The same module is used by the
qwen38-flash-next-3090 runtime image of ../vllm-rtx3090-flash-next.

QWEN38_VISION_GPU_ATTENTION=1 (default 0): the tower's attention on the GPU (PyTorch's SDPA in FP32, the queries, keys
and values copied over PCIe), the rest on the CPU. On the ThinkPad T480 (4 cores, MX150; 2026-12-21) the attention took
42 % of the tower's 29 s for a 1-megapixel image on the CPU; with it on the GPU, 23 s, with 72 MiB of VRAM at most
(the whole tower streamed to the GPU in FP32: 13.6 s but 334 MiB, more than the server leaves free) and outputs within
3e-6 of the CPU's (../vllm-t480/README.md#images-and-video-2026-12-21).
"""

from collections.abc import Iterable
import os
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]
from transformers.models.qwen3_vl.configuration_qwen3_vl import (  # pyrefly: ignore[missing-import]
    Qwen3VLVisionConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel  # pyrefly: ignore[missing-import]

DEVICE_ENV = "QWEN38_VISION_DEVICE"
THREADS_ENV = "QWEN38_VISION_THREADS"
GPU_ATTENTION_ENV = "QWEN38_VISION_GPU_ATTENTION"
#: The name of the attention implementation below in transformers' registry
GPU_ATTENTION = "agx_gpu_sdpa"


def cpu_vision_enabled() -> bool:
    """Whether the vision tower should run on the CPU (QWEN38_VISION_DEVICE=cpu)."""
    return os.environ.get(DEVICE_ENV, "gpu").strip().lower() == "cpu"


def _register_gpu_attention() -> None:
    """Register transformers' SDPA attention on the GPU for CPU tensors as GPU_ATTENTION."""
    from transformers import AttentionInterface  # noqa: PLC0415  # pyrefly: ignore[missing-import]
    from transformers.integrations.sdpa_attention import (  # noqa: PLC0415  # pyrefly: ignore[missing-import]
        sdpa_attention_forward,
    )

    def gpu_sdpa(
        module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        attention_mask: torch.Tensor | None, **kwargs: Any,
    ) -> tuple[torch.Tensor, Any]:
        device = torch.device("cuda", torch.cuda.current_device())
        mask = None if attention_mask is None else attention_mask.to(device)
        out, weights = sdpa_attention_forward(
            module, query.to(device), key.to(device), value.to(device), mask, **kwargs
        )
        return out.to("cpu"), weights

    AttentionInterface.register(GPU_ATTENTION, gpu_sdpa)


class CpuVisionTower(nn.Module):
    """Drop-in replacement for vLLM's Qwen3_VisionTransformer that computes on the CPU."""

    input_norm: nn.Module | None

    def __init__(self, vision_config: Any, input_norm: nn.Module | None = None) -> None:
        super().__init__()
        cfg_dict = vision_config.to_dict() if hasattr(vision_config, "to_dict") else dict(vision_config)
        cfg_dict.pop("model_type", None)
        attention = "sdpa"
        if os.environ.get(GPU_ATTENTION_ENV, "0") == "1" and torch.cuda.is_available():
            _register_gpu_attention()
            attention = GPU_ATTENTION
        cfg = Qwen3VLVisionConfig(**cfg_dict, attn_implementation=attention)
        if cfg.deepstack_visual_indexes:
            raise ValueError("The CPU vision tower does not implement deepstack features")
        # vLLM builds the model under a CUDA default device and a BF16 default dtype.
        with torch.device("cpu"):
            model = Qwen3VLVisionModel(cfg).to(dtype=torch.float32).eval()
        # Not a registered submodule: vLLM must neither see these parameters nor move them.
        object.__setattr__(self, "_hf", model)
        # vLLM's pixel normalization with CPU buffers (build_mm_input_norm under torch.device("cpu")), or None. Not
        # registered either, so that it stays on the CPU.
        object.__setattr__(self, "input_norm", input_norm)
        self.spatial_merge_size: int = cfg.spatial_merge_size
        self.out_hidden_size: int = cfg.out_hidden_size
        self.threads: int | None = int(os.environ.get(THREADS_ENV, "0")) or None

    @property
    def dtype(self) -> torch.dtype:
        """The dtype that the caller casts the pixel values to."""
        return torch.float32

    @property
    def device(self) -> torch.device:
        """Where the vision tower computes."""
        return torch.device("cpu")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the checkpoint's visual.* weights (names relative to the tower) in FP32."""
        params = dict(self._hf.named_parameters())
        loaded = set()
        for name, tensor in weights:
            param = params.get(name)
            if param is None:
                raise KeyError(f"unexpected vision tower weight {name!r}")
            with torch.no_grad():
                param.copy_(tensor.to(device="cpu", dtype=torch.float32))
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise KeyError(f"vision tower weights missing from the checkpoint: {sorted(missing)[:5]}")
        return loaded

    def forward(self, pixel_values: torch.Tensor, grid_thw: Any = None, **kwargs: Any) -> torch.Tensor:
        """Image or video embeddings (merged patches) in BF16 on the GPU."""
        if grid_thw is None:
            raise ValueError("the CPU vision tower needs grid_thw")
        target = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else pixel_values.device
        grid = torch.as_tensor(grid_thw).to("cpu")
        previous = torch.get_num_threads()
        if self.threads:
            torch.set_num_threads(self.threads)
        try:
            with torch.inference_mode():
                pixel_values = pixel_values.to("cpu")
                if hasattr(self.input_norm, "forward_native"):
                    pixel_values = self.input_norm.forward_native(pixel_values, torch.float32)
                out = self._hf(pixel_values.to(torch.float32), grid_thw=grid)
        finally:
            torch.set_num_threads(previous)
        embeds = out.pooler_output if hasattr(out, "pooler_output") else out
        # BF16 on the CPU first: half the bytes over PCIe and no FP32 copy on the GPU.
        return embeds.to(dtype=torch.bfloat16).to(device=target, non_blocking=False)
