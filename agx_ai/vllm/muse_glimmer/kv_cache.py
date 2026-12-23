"""The 4-bit KV cache of Muse Glimmer's 13 global attention layers in vLLM, as a KV cache type and an attention backend.

``fq4`` is the format that the INT4 checkpoint was trained with (``attn_q4``): 320 bytes per token and layer instead of
1024 in bf16. The 39 layers with a sliding window and the drafter keep bf16, also as trained. vLLM needs pages of the
same size in all layers: 81920 bytes hold 256 tokens of a global layer, 80 of a layer with a sliding window, and 16 of
the drafter (of 20 that would fit, as the sizes have to be multiples of ``block-size: 16``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch
from vllm.config.cache import register_kv_cache_dtype  # pyrefly: ignore[missing-import]
from vllm.v1.attention.backend import (  # pyrefly: ignore[missing-import]
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    MultipleOf,
)
from vllm.v1.attention.backends.registry import (  # pyrefly: ignore[missing-import]
    AttentionBackendEnum,
    register_backend,
)
from vllm.v1.core import kv_cache_planning  # pyrefly: ignore[missing-import]
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode  # pyrefly: ignore[missing-import]

from agx_ai.vllm.muse_glimmer import attn_q4

NAME: str = "fq4"
#: The bytes of a page in all layers
PAGE_BYTES: int = attn_q4.PAGE_TOKENS * attn_q4.KV_HEADS * attn_q4.CELL
#: The block size of vLLM that all blocks have to be multiples of
BASE_BLOCK: int = 16


class FQ4Handler:
    """The KV cache type for vLLM. Its layout is only known to the attention backend below."""

    name: str = NAME

    def torch_dtype(self) -> torch.dtype:
        """The type of the tensors of the cache."""
        return torch.uint8

    def quant_mode(self) -> Any:
        """The backend manages its kernels itself."""
        return KVQuantMode.CUSTOM


@dataclass
class Q4AttentionMetadata(AttentionMetadata):
    """The metadata of a step for the global layers."""

    num_actual_tokens: int
    sequences: int
    max_query_len: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor


class Q4AttentionMetadataBuilder(AttentionMetadataBuilder):
    """Builds the metadata. All tensors are vLLM's persistent buffers, so a CUDA graph reads the current values."""

    _cudagraph_support: ClassVar[Any] = AttentionCGSupport.ALWAYS
    supports_draft_decode_metadata_update = True

    def __init__(self, kv_cache_spec: Any, layer_names: list[str], vllm_config: Any, device: torch.device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len: int, common_attn_metadata: Any, fast_build: bool = False) -> Q4AttentionMetadata:
        """The metadata of a step."""
        common = common_attn_metadata
        return Q4AttentionMetadata(
            num_actual_tokens=common.num_actual_tokens,
            sequences=common.num_reqs,
            max_query_len=common.max_query_len,
            query_start_loc=common.query_start_loc,
            seq_lens=common.seq_lens,
            block_table=common.block_table_tensor,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata: Any) -> Q4AttentionMetadata:
        """The metadata of a captured step, with short sequences for a fast warm-up."""
        metadata = self.build(0, common_attn_metadata)
        metadata.seq_lens.fill_(common_attn_metadata.max_query_len)
        return metadata

    def update_draft_decode_metadata(self, metadata: Q4AttentionMetadata) -> None:
        """Nothing to do, as the metadata has only references to vLLM's buffers."""


class Q4AttentionImpl(AttentionImpl):
    """The attention of a global layer."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = NAME,
        logits_soft_cap: float | None = None,
        attn_type: str = "decoder",
        kv_sharing_target_layer_name: str | None = None,
        **_kwargs: Any,
    ) -> None:
        if (num_heads, num_kv_heads, head_size) != (attn_q4.HEADS, attn_q4.KV_HEADS, attn_q4.DIM):
            raise ValueError(f"the {NAME} attention does not support {num_heads=}, {num_kv_heads=}, {head_size=}")
        if sliding_window or alibi_slopes or logits_soft_cap or kv_cache_dtype != NAME:
            raise ValueError(f"the {NAME} attention supports only the global layers of Muse Glimmer 1.5")
        self.num_heads: int = num_heads
        self.head_size: int = head_size
        self.scale: float = float(scale)
        self.num_kv_heads: int = attn_q4.KV_HEADS
        self.sliding_window: int | None = None
        self.kv_cache_dtype: str = kv_cache_dtype
        self.attn_type: str = attn_type
        self.kv_sharing_target_layer_name: str | None = kv_sharing_target_layer_name

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Q4AttentionMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the attention of the tokens of the step, whose K and V are in the cache already."""
        if attn_metadata is None:  # memory profiling
            return output.fill_(0)
        n = attn_metadata.num_actual_tokens
        attn_q4.attention(
            query[:n].contiguous(), kv_cache, page_stride(kv_cache), attn_metadata.block_table,
            attn_metadata.query_start_loc, attn_metadata.seq_lens, self.scale, attn_metadata.sequences,
            attn_metadata.max_query_len, output[:n],
        )
        return output

    def do_kv_cache_update(
        self,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Quantize the K and V of the tokens into the cache."""
        n = min(key.shape[0], slot_mapping.shape[0])
        attn_q4.store(key[:n].contiguous(), value[:n].contiguous(), kv_cache, page_stride(kv_cache), slot_mapping[:n])


def page_stride(kv_cache: torch.Tensor) -> int:
    """The bytes from one page to the next one."""
    return kv_cache.stride(0) * kv_cache.element_size()


class Q4AttentionBackend(AttentionBackend):
    """The attention backend CUSTOM for the global layers."""

    supported_kv_cache_dtypes: ClassVar[list[Any]] = [NAME]
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[Any]:
        """The kernels have a fixed page size. vLLM's block size only has to divide it."""
        return [MultipleOf(BASE_BLOCK)] if kv_cache_spec is None else [attn_q4.PAGE_TOKENS]

    @staticmethod
    def get_name() -> str:
        """The name in vLLM's registry."""
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type[Q4AttentionImpl]:
        """The implementation."""
        return Q4AttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Q4AttentionMetadataBuilder]:
        """The builder of the metadata."""
        return Q4AttentionMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: Any) -> Any:
        """K, V and their scales of a token and KV head take 160 bytes."""
        return replace(spec, state_content_bytes=attn_q4.CELL)


def _unify(original: Callable[[dict[str, Any]], dict[str, Any]]) -> Any:
    """Give all layers pages of 81920 bytes if there are layers with the 4-bit cache."""
    def unify(layer_configs: dict[str, Any]) -> dict[str, Any]:
        if not any(c.spec.kv_quant_mode == KVQuantMode.CUSTOM for c in layer_configs.values()):
            return original(layer_configs)
        unified = {}
        for name, config in layer_configs.items():
            spec = config.spec
            if not isinstance(spec, AttentionSpec):
                raise NotImplementedError(f"{name}: only attention layers can be next to the {NAME} KV cache")
            per_token = spec.unpadded_page_size_bytes // spec.block_size
            tokens = PAGE_BYTES // per_token // BASE_BLOCK * BASE_BLOCK
            padded = None if tokens * per_token == PAGE_BYTES else PAGE_BYTES
            unified[name] = replace(config, spec=replace(spec, block_size=tokens, page_size_padded=padded))
        return unified

    return unify


def register() -> None:
    """Register the KV cache type and the backend, and the page sizes."""
    register_kv_cache_dtype(NAME)(FQ4Handler)
    register_backend(AttentionBackendEnum.CUSTOM, "agx_ai.vllm.muse_glimmer.kv_cache.Q4AttentionBackend")
    kv_cache_planning.unify_kv_cache_spec_page_size = _unify(kv_cache_planning.unify_kv_cache_spec_page_size)
