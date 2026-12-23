# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tech2wild (the parameters and the custom op, from overlay/glimmer_q4/quant.py of
# https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090, commit 8c15c4d). Changed for agx-ai: it loads
# Meta's repositories without a conversion, only for one GPU, and can keep the token embedding in RAM.
"""vLLM's quantization method for ``fractional_q4``, the format of Meta's INT4 checkpoints of Muse Glimmer 1.5.

The linear layers and the lm_head of the model have int8 activations (W4A8), as it was trained, and those of the
DFlash2 drafter bf16 ones (W4A16). ``MUSE_ACT=a16`` gives the model bf16 activations too.
The token embedding stays in pinned RAM (0.64 GiB), from which the GPU reads the rows of its tokens;
``MUSE_EMBED_RAM=0`` puts it into the VRAM.
"""

from __future__ import annotations

import os
import re
from typing import Any

import torch
from torch.nn import Parameter
from vllm.logger import init_logger  # pyrefly: ignore[missing-import]
from vllm.model_executor.layers.linear import (  # pyrefly: ignore[missing-import]
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import (  # pyrefly: ignore[missing-import]
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import (  # pyrefly: ignore[missing-import]
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (  # pyrefly: ignore[missing-import]
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (  # pyrefly: ignore[missing-import]
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import set_weight_attrs  # pyrefly: ignore[missing-import]
from vllm.utils.torch_utils import direct_register_custom_op  # pyrefly: ignore[missing-import]

from agx_ai.vllm.muse_glimmer import fq4_kernels as kernels
from agx_ai.vllm.muse_glimmer import gemm_q4

logger: Any = init_logger(__name__)

NAME: str = "fractional_q4"
#: The quantized layers of the model and the drafter, by the names of vLLM's (fused) modules
QUANTIZED = re.compile(r"(?:^|\.)(?:qkv_proj|o_proj|output_gate_proj|gate_up_proj|down_proj|fc)$")
LAYER_INDEX = re.compile(r"\blayers\.(\d+)\.")


def _linear_a16_fake(x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], qw.shape[0]), dtype=torch.bfloat16)


def _linear_a8_fake(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], w.shape[0] * gemm_q4.OUT), dtype=torch.bfloat16)


def _embedding_fake(
    ids: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    return torch.empty((ids.shape[0], 2 * packed.shape[1]), dtype=torch.bfloat16, device=ids.device)


class FractionalQ4Config(QuantizationConfig):
    """The quantization config of a checkpoint in the format ``fractional_q4``."""

    def __init__(self, a8: bool, model: bool) -> None:
        super().__init__()
        self.a8: bool = a8
        #: The model, not the drafter
        self.model: bool = model

    def __repr__(self) -> str:
        return f"FractionalQ4Config(a8={self.a8}, model={self.model})"

    def get_name(self) -> Any:
        """The name of the method in vLLM."""
        return NAME

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        """The data types of the activations between the layers."""
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        """Ampere, for bf16 on the tensor cores."""
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        """No separate config files."""
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FractionalQ4Config:
        """Read the ``quantization_config`` of a checkpoint. The drafter's has no entry for a vision encoder."""
        if int(config["group_size"]) != kernels.GROUP or int(config["bits"]) != 4:
            raise ValueError(f"{NAME} supports only 4 bits with the group size {kernels.GROUP}")
        model = "vision_encoder" in config
        act = os.environ.get("MUSE_ACT", "a8") if model else os.environ.get("MUSE_DRAFT_ACT", "a8")
        return cls(a8=act == "a8", model=model)

    def get_kv_cache_dtype(self, prefix: str) -> Any:
        """The type of the KV cache of a layer with ``kv-cache-dtype: auto``: 4 bits in the model's global layers."""
        index = LAYER_INDEX.search(prefix)
        if not self.model or index is None or "vision" in prefix or int(index[1]) % 4 != 3:
            return None
        return os.environ.get("MUSE_GLOBAL_KV", "fq4")

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        """The method of a layer. The vision tower is dequantized to bf16 when it is loaded (``model``)."""
        if isinstance(layer, ParallelLMHead):
            return FractionalQ4LinearMethod(self.a8, vocab=True)
        if isinstance(layer, VocabParallelEmbedding):
            return FractionalQ4EmbeddingMethod()
        if isinstance(layer, LinearBase):
            if "vision" not in prefix and QUANTIZED.search(prefix):
                return FractionalQ4LinearMethod(self.a8)
            return UnquantizedLinearMethod()
        return None


def _register_vocab_params(layer: torch.nn.Module, rows: int, cols: int, attrs: dict[str, Any]) -> None:
    for name, width, dtype in (
        ("weight_packed", cols // 2, torch.uint8),
        ("weight_scale", cols // kernels.GROUP, torch.float16),
        ("weight_offset", cols // kernels.GROUP, torch.float16),
    ):
        param = Parameter(torch.empty((rows, width), dtype=dtype), requires_grad=False)
        set_weight_attrs(param, {"output_dim": 0, "input_dim": 1, **attrs})
        layer.register_parameter(name, param)


@register_weight_loader_v2_supported_method
class FractionalQ4LinearMethod(LinearMethodBase):
    """A linear layer or the lm_head."""

    def __init__(self, a8: bool, vocab: bool = False) -> None:
        self.a8: bool = a8
        self.vocab: bool = vocab

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        """Create the parameters in the layout of the checkpoint."""
        k = input_size_per_partition
        n = sum(output_partition_sizes)
        if self.vocab:
            _register_vocab_params(layer, n, k, extra_weight_attrs)
            return
        loader = extra_weight_attrs["weight_loader"]
        layer.register_parameter("weight_packed", PackedvLLMParameter(
            data=torch.empty(n, k // 2, dtype=torch.uint8), input_dim=1, output_dim=0,
            packed_dim=1, packed_factor=2, weight_loader=loader))
        for name in ("weight_scale", "weight_offset"):
            layer.register_parameter(name, GroupQuantScaleParameter(
                data=torch.empty(n, k // kernels.GROUP, dtype=torch.float16),
                input_dim=1, output_dim=0, weight_loader=loader))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Permute the weights to the layout of the kernels."""
        if not hasattr(layer, "weight_packed"):  # the drafter shares the lm_head of the model
            return
        parts = (layer.weight_packed.data, layer.weight_scale.data, layer.weight_offset.data)
        with torch.no_grad():
            weights: tuple[torch.Tensor, ...] = gemm_q4.pack(*parts) if self.a8 else kernels.repack(*parts)
        for name in ("weight_packed", "weight_scale", "weight_offset"):
            delattr(layer, name)
        for name, data in zip(("w", "scale", "shift") if self.a8 else ("qw", "ws", "wo"), weights, strict=True):
            layer.register_parameter(name, Parameter(data, requires_grad=False))

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the outputs of the layer."""
        flat = x.reshape(-1, x.shape[-1])
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        if self.a8:
            out = torch.ops.vllm.agx_fq4_linear_a8(flat, layer.w, layer.scale, layer.shift)
        else:
            out = torch.ops.vllm.agx_fq4_linear_a16(flat, layer.qw, layer.ws, layer.wo)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """The token embedding, by default in pinned RAM."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        """Create the parameters in the layout of the checkpoint."""
        _register_vocab_params(layer, sum(output_partition_sizes), input_size_per_partition, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Move the table to pinned RAM."""
        if os.environ.get("MUSE_EMBED_RAM", "1") != "1":
            return
        for name in ("weight_packed", "weight_scale", "weight_offset"):
            param = getattr(layer, name)
            param.data = param.data.cpu().pin_memory()
        logger.info("The token embedding is in pinned RAM.")

    def apply(self, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Not a linear layer."""
        raise RuntimeError("the token embedding is not a linear layer")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        """The rows of the tokens."""
        out = torch.ops.vllm.agx_fq4_embedding(
            input_.reshape(-1), layer.weight_packed, layer.weight_scale, layer.weight_offset)
        return out.reshape(*input_.shape, out.shape[-1])


def register() -> None:
    """Register the quantization method and its custom ops in vLLM."""
    register_quantization_config(NAME)(FractionalQ4Config)
    direct_register_custom_op(
        op_name="agx_fq4_linear_a8", op_func=gemm_q4.linear, mutates_args=[], fake_impl=_linear_a8_fake)
    direct_register_custom_op(
        op_name="agx_fq4_linear_a16", op_func=kernels.gemm_a16, mutates_args=[], fake_impl=_linear_a16_fake)
    direct_register_custom_op(
        op_name="agx_fq4_embedding", op_func=kernels.embedding, mutates_args=[], fake_impl=_embedding_fake)
