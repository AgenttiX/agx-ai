"""Qwen4's sparse attention (QSA) on the CPU.

Each full-attention layer has an indexer that scores the compressed keys (the mean of each group of 4 tokens' indexer
keys, normed and rotated) against its own queries, and attends to the tokens of the 512 best groups plus the open
group (at most 2048 + 3 tokens). Up to 2048 tokens of context, every token is selected, so this is causal attention.

The caches and their metadata are vLLM's (`vllm.models.qwen4_exp.common`): the main K/V cache (`FullAttentionManager`),
the raw indexer keys of the open group (a ring per request, `QSARawKeyCache`) and the compressed keys
(`QSACompressedKeyCache`, one row per complete group). This module computes the indexer, the selection and the sparse
attention with PyTorch and the ops of `torch.ops.frame_qwen4` where they exist (../../../../vllm-frame/qwen4).
"""

from collections.abc import Iterable
import dataclasses
from typing import ClassVar, NoReturn, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSACompressedKeyCache,
    QSAIndexerMetadata,
    QSARawKeyCache,
)
from vllm.v1.attention.backend import AttentionBackend, AttentionType, MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, KVCacheSpec, get_kv_quant_mode

from .ops import HAS_OPS, run

# Rows of queries scored against the compressed keys at once in prompts (bounds the score matrix [rows, groups]).
_SCORE_ROWS = 256

# The rotary embedding's cos_sin_cache in float32, by the id of the cache: the layers share one rotary embedding
# (get_rope caches it), and the table has max_model_len rows (64 floats each for Qwen4-35B-A3B: 32 MiB at 131072).
_COS_SIN_F32: dict[int, torch.Tensor] = {}


def nvfp4_row_bytes(head_size: int) -> int:
    """Bytes of an NVFP4 K or V row of one head (kv-cache-dtype nvfp4).

    head_size / 2 bytes of E2M1 pairs and an E4M3 scale per 16 values (Qwen4's QAT format, written and read by
    qwen4_ops.cpp).
    """
    return head_size // 2 + head_size // 16


class Qwen4ExpCPUQSABackend(AttentionBackend):
    """The main K/V cache of a QSA layer on the CPU: BF16, or NVFP4 rows (kv-cache-dtype nvfp4; nvfp4_row_bytes)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16", "nvfp4"]
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """NVFP4 pages hold rows of nvfp4_row_bytes for K and V (vLLM sizes them as FP8 bytes otherwise).

        The hybrid block size of the attention layers is set from this page per token (the Gated DeltaNet's state
        fills one page), so with NVFP4 a block holds ~3.6 times as many tokens as with BF16.
        """
        if spec.kv_quant_mode.is_nvfp4 and spec.state_content_bytes is None:
            return dataclasses.replace(
                spec, state_content_bytes=nvfp4_row_bytes(spec.head_size) + nvfp4_row_bytes(spec.head_size_v))
        return spec

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_CPU"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: KVCacheSpec | None = None) -> list[int | MultipleOf]:  # noqa: ARG004
        # vLLM's hybrid block is then a multiple of 128 tokens (its default block size on the CPU), the smallest that
        # holds a Gated DeltaNet page: 1152 with BF16, 3840 with NVFP4 (customize_spec). The indexer's ring of raw keys
        # (4 tokens + the drafted ones, rounded up to groups of 4: 20 with up to 15 n-gram drafts) must divide it. (20
        # does not divide BF16's 1152: with a BF16 cache, use up to 7 drafts, a ring of 12.)
        # (MultipleOf(48) gave blocks of 1056 and 3744 tokens: BF16 prompts in chunks of 2112 instead of 2304.)
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> NoReturn:
        raise NotImplementedError("the QSA layer runs its attention itself")

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAMetadataBuilder]:
        return Qwen4ExpQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


def _rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first rotary_dim channels of x [T, H, D] (NeoX style) with cos, sin [T, rotary_dim / 2]."""
    half = cos.shape[-1]
    x = x.float()
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1)


def _gather_rows(cache: torch.Tensor, block_table: torch.Tensor, positions: torch.Tensor,
                 rows_per_block: int) -> torch.Tensor:
    """Rows of a [blocks, rows_per_block, ...] cache at the logical positions of one request's block table row."""
    blocks = block_table[torch.div(positions, rows_per_block, rounding_mode="floor")].long()
    return cache[blocks, positions % rows_per_block]


class QSAIndexerCPU(nn.Module):
    """The indexer's weights, its caches and the selection of tokens (the CPU version of nvidia/qsa_indexer.py)."""

    def __init__(self, *, vllm_config: VllmConfig, config: Qwen4ExpTextConfig, prefix: str) -> None:
        super().__init__()
        self.index_n_heads: int = int(config.indexer_n_heads)
        self.index_kv_heads: int = int(config.indexer_kv_heads)
        self.index_head_dim: int = int(config.indexer_head_dim)
        self.token_topk: int = int(config.indexer_budget)
        self.compress_ratio: int = int(config.indexer_compress_ratio)
        self.block_topk: int = self.token_topk // self.compress_ratio
        assert self.index_kv_heads == 1
        # BF16 in the checkpoint
        self.index_qk_proj: ReplicatedLinear = ReplicatedLinear(
            int(config.hidden_size), (self.index_n_heads + self.index_kv_heads) * self.index_head_dim, bias=False,
            quant_config=None, prefix=f"{prefix}.index_qk_proj")
        self.q_layernorm: GemmaRMSNorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm: GemmaRMSNorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        cache_config = vllm_config.cache_config
        self.raw_key_cache: QSARawKeyCache = QSARawKeyCache(
            head_size=self.index_head_dim, dtype=torch.bfloat16, cache_rope_positions=False,
            prefix=f"{prefix}.raw_key_cache", cache_config=cache_config, compress_ratio=self.compress_ratio,
            vllm_config=vllm_config)
        self.compressed_key_cache: QSACompressedKeyCache = QSACompressedKeyCache(
            head_size=self.index_head_dim, dtype=torch.bfloat16, compress_ratio=self.compress_ratio,
            prefix=f"{prefix}.compressed_key_cache", cache_config=cache_config, vllm_config=vllm_config)

    @property
    def output_width(self) -> int:
        return self.token_topk + self.compress_ratio - 1

    def update_caches(self, raw_keys: torch.Tensor, cos_sin: torch.Tensor, raw: QSAIndexerMetadata,
                      comp: QSAIndexerMetadata) -> None:
        """Store the compressed keys of the groups that the batch completes, and the raw keys of the open groups."""
        ratio = self.compress_ratio
        ring = self.raw_key_cache.key_cache[:, :, 0]  # [blocks, ring capacity, 128]
        capacity = ring.shape[1]
        compressed = self.compressed_key_cache.kv_cache[:, :, 0]  # [blocks, rows per block, 128]
        qsl = raw.query_start_loc.tolist()
        seq_lens = raw.seq_lens.tolist()
        for r in range(len(qsl) - 1):
            start, end = qsl[r], qsl[r + 1]
            if end <= start:
                continue
            first = seq_lens[r] - (end - start)  # logical position of the batch's first token
            group_start = first - first % ratio
            last_group = seq_lens[r] // ratio  # groups below this are complete after the batch
            keys = raw_keys[start:end]
            if group_start < first:  # the open group's earlier keys are in the ring
                ring_block = int(raw.block_table[r, 0])
                old = ring[ring_block, torch.arange(group_start, first) % capacity]
                keys = torch.cat([old, keys])
            num_groups = last_group - group_start // ratio
            if num_groups > 0:
                pooled = keys[: num_groups * ratio].float().view(num_groups, ratio, -1).mean(1).to(keys.dtype)
                normed = self.k_layernorm(pooled)
                groups = torch.arange(group_start // ratio, last_group)
                pos = groups * ratio
                cos, sin = cos_sin[pos].float().chunk(2, dim=-1)
                rotated = _rope_neox(normed.unsqueeze(1), cos, sin).squeeze(1).to(keys.dtype)
                rows = compressed.shape[1]
                blocks = comp.block_table[r, torch.div(groups, rows, rounding_mode="floor")].long()
                compressed[blocks, groups % rows] = rotated
        # The raw keys of the batch's last `capacity` tokens per request (the others have slot -1). The ring is a
        # strided view (its blocks are those of the main cache), so not through a reshape, which would copy it.
        slots = raw.slot_mapping[: raw.num_actual_tokens]
        keep = slots >= 0
        ring[torch.div(slots[keep], capacity, rounding_mode="floor"), slots[keep] % capacity] = raw_keys[
            : raw.num_actual_tokens][keep]

    def _runs(self, comp: QSAIndexerMetadata) -> list[tuple[int, int, int]]:
        """Runs (start, end, request) of up to _SCORE_ROWS queries of one request."""
        n = comp.num_actual_tokens
        token_to_req = comp.token_to_req[:n].tolist()
        runs = []
        t = 0
        while t < n:
            r = token_to_req[t]
            u = t
            while u < n and token_to_req[u] == r and u - t < _SCORE_ROWS:
                u += 1
            runs.append((t, u, r))
            t = u
        return runs

    def _keys(self, comp: QSAIndexerMetadata, r: int, max_visible: int) -> torch.Tensor:
        """The compressed keys of groups 0..max_visible of request r, bf16 [max_visible, 128] (contiguous)."""
        compressed = self.compressed_key_cache.kv_cache[:, :, 0]
        return _gather_rows(compressed, comp.block_table[r], torch.arange(max_visible), compressed.shape[1])

    def _scores(self, q: torch.Tensor, keys: torch.Tensor, max_visible: int) -> torch.Tensor:
        """[queries, max_visible] scores of the queries q [queries, heads, 128] against keys (_keys).

        The sum over the heads of relu(q . compressed key) over the first max_visible keys.
        """
        return torch.relu(torch.einsum("thd,bd->thb", q.float(), keys[:max_visible].float())).sum(1)

    def select_rows(self, q: torch.Tensor, comp: QSAIndexerMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        """The tokens that each query attends to, as qsa_attention takes them (qsa_select of qwen4_ops.cpp).

        Returns [n, width] int32 request-relative positions, and their count [n] int32.
        """
        n = comp.num_actual_tokens
        rows = torch.empty(n, self.output_width, dtype=torch.int32)
        count = torch.empty(n, dtype=torch.int32)
        visible = comp.visible_blocks[:n]
        positions = comp.logical_positions[:n]
        keys: dict[int, torch.Tensor] = {}  # by request, gathered once for all its runs
        token_to_req = comp.token_to_req[:n]
        for t, u, r in self._runs(comp):
            max_visible = int(visible[t:u].max())
            scores = torch.empty(0)
            if max_visible > self.block_topk:
                if r not in keys:
                    keys[r] = self._keys(comp, r, int(visible[token_to_req == r].max()))
                # BF16 matrix instructions with the ReLU and the sum over the heads fused (qwen4_ops.cpp; the
                # float32 einsum of _scores took ~6 times as long, 0.62 s per layer of 2304 queries x 32768 groups)
                scores = torch.ops.frame_qwen4.qsa_scores_mmla(q[t:u].contiguous(), keys[r][:max_visible])
            rows[t:u], count[t:u] = torch.ops.frame_qwen4.qsa_select(
                scores, visible[t:u], positions[t:u], self.block_topk, self.compress_ratio, self.output_width)
        return rows, count

    def select(self, q: torch.Tensor, comp: QSAIndexerMetadata) -> list[torch.Tensor]:
        """Request-relative token indices that each query attends to (int64, unsorted), without the ops."""
        ratio = self.compress_ratio
        n = comp.num_actual_tokens
        positions = comp.logical_positions[:n].tolist()
        visible = comp.visible_blocks[:n].tolist()
        result: list[torch.Tensor] = []
        offsets = torch.arange(ratio)
        for t, u, r in self._runs(comp):
            max_visible = max(visible[t:u])
            scores = (self._scores(q[t:u], self._keys(comp, r, max_visible), max_visible)
                      if max_visible > self.block_topk else None)
            for i in range(t, u):
                vb = visible[i]
                if vb > self.block_topk:
                    assert scores is not None
                    blocks = scores[i - t, :vb].topk(self.block_topk).indices
                else:
                    blocks = torch.arange(vb)
                tokens = (blocks.unsqueeze(1) * ratio + offsets).flatten()
                tail = torch.arange(vb * ratio, positions[i] + 1)
                result.append(torch.cat([tokens, tail]))
        return result


class Qwen4ExpCPUQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Qwen4's full attention with the QSA indexer, on the CPU."""

    def __init__(self, *, vllm_config: VllmConfig, config: Qwen4ExpTextConfig, quant_config: QuantizationConfig | None,
                 prefix: str) -> None:
        nn.Module.__init__(self)
        model_config = vllm_config.model_config
        self.config: Qwen4ExpTextConfig = config
        self.hidden_size: int = int(config.hidden_size)
        self.total_num_heads: int = int(config.num_attention_heads)
        self.num_heads: int = self.total_num_heads
        self.total_num_kv_heads: int = int(config.num_key_value_heads)
        self.num_kv_heads: int = self.total_num_kv_heads
        self.head_dim: int = int(config.head_dim)
        self.q_size: int = self.num_heads * self.head_dim
        self.kv_size: int = self.num_kv_heads * self.head_dim
        self.scaling: float = self.head_dim**-0.5
        self.dual_chunk_attention_config: dict | None = None
        self.attn_output_gate: bool = True
        self.use_fused_qk_norm_rope_gate: bool = False
        self.qkv_proj: QKVParallelLinear = QKVParallelLinear(
            self.hidden_size, self.head_dim, self.total_num_heads * 2, self.total_num_kv_heads, bias=False,
            quant_config=quant_config, prefix=f"{prefix}.qkv_proj")
        self.o_proj: RowParallelLinear = RowParallelLinear(
            self.total_num_heads * self.head_dim, self.hidden_size, bias=False, quant_config=quant_config,
            prefix=f"{prefix}.o_proj")
        # Text only: the three MRoPE axes are the same position, so this is plain RoPE.
        rope_parameters = dict(config.rope_parameters)
        rope_parameters.pop("mrope_section", None)
        rope_parameters.pop("mrope_interleaved", None)
        self.rotary_emb: nn.Module = get_rope(
            head_size=self.head_dim, max_position=model_config.max_model_len, rope_parameters=rope_parameters)
        self.q_norm: GemmaRMSNorm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm: GemmaRMSNorm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.layer_name: str = f"{prefix}.attn"
        self.attn_type: AttentionType = AttentionType.DECODER
        self.kv_sharing_target_layer_name: str | None = None
        self.kv_cache: torch.Tensor = torch.tensor([])
        # Registered before the indexer's caches: vLLM sizes the hybrid block from the first attention backend in this
        # order (Qwen4ExpCPUQSABackend.customize_spec), and the indexer's would size NVFP4 rows as FP8 bytes.
        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self
        self.indexer: QSAIndexerCPU = QSAIndexerCPU(vllm_config=vllm_config, config=config, prefix=f"{prefix}.indexer")

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Qwen4ExpCPUQSABackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        cache_config = vllm_config.cache_config
        if cache_config.cache_dtype == "nvfp4":
            spec = Qwen4ExpCPUQSABackend.customize_spec(AttentionSpec(
                block_size=cache_config.block_size, num_kv_heads=self.num_kv_heads, head_size=self.head_dim,
                head_size_v=self.head_dim, dtype=torch.uint8, kv_quant_mode=get_kv_quant_mode("nvfp4")))
        elif cache_config.cache_dtype in ("auto", "bfloat16"):
            spec = AttentionSpec(
                block_size=cache_config.block_size, num_kv_heads=self.num_kv_heads, head_size=self.head_dim,
                head_size_v=self.head_dim, dtype=torch.bfloat16)
        else:
            raise ValueError(f"Qwen4's QSA on the CPU has a bf16 or nvfp4 K/V cache, not {cache_config.cache_dtype}")
        return FullAttentionManager.layer_config(spec)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(weights)

    def _cos_sin_f32(self) -> torch.Tensor:
        """The rotary embedding's cos_sin_cache in float32 (for qsa_prepare), one copy for all layers."""
        cache = self.rotary_emb.cos_sin_cache
        if cache.dtype != torch.float32:
            f32 = _COS_SIN_F32.get(id(cache))
            if f32 is None or f32.shape != cache.shape:
                f32 = _COS_SIN_F32[id(cache)] = cache.float().contiguous()
            return f32
        return cache

    def _positions(self, positions: torch.Tensor) -> torch.Tensor:
        return positions[0] if positions.ndim == 2 else positions

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        positions = self._positions(positions)
        qkv, _ = self.qkv_proj(hidden_states)
        projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        assert gate is not None
        num_tokens = hidden_states.shape[0]
        output = run(self.layer_name, q.new_empty(num_tokens, self.num_heads, self.head_dim),
                     q.view(num_tokens, self.num_heads, self.head_dim),
                     k.view(num_tokens, self.num_kv_heads, self.head_dim),
                     v.view(num_tokens, self.num_kv_heads, self.head_dim), projected_qk, positions)
        output = output * torch.sigmoid(gate.view(num_tokens, self.num_heads, self.head_dim))
        out, _ = self.o_proj(output.view(num_tokens, -1))
        return out

    def run_op(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, projected_qk: torch.Tensor,
               positions: torch.Tensor, *, out: torch.Tensor) -> None:
        """The caches, the indexer and the sparse attention (opaque to torch.compile, see ops.py)."""
        out.zero_()
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if isinstance(metadata, dict):
            self._attend(q, k, v, projected_qk, positions, metadata, out)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, projected_qk: torch.Tensor,
                positions: torch.Tensor, metadata: dict, output: torch.Tensor) -> None:
        main = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        raw = cast(QSAIndexerMetadata, metadata[self.indexer.raw_key_cache.prefix])
        comp = cast(QSAIndexerMetadata, metadata[self.indexer.compressed_key_cache.prefix])
        n = main.num_actual_tokens
        indexer = self.indexer
        # [blocks, heads, block_size, 2 * row] -> [blocks, block_size, heads, row] each: row = head_dim bf16 values, or
        # nvfp4_row_bytes(head_dim) bytes
        row = self.kv_cache.shape[-1] // 2
        key_cache, value_cache = self.kv_cache.transpose(1, 2).split(row, dim=-1)
        if HAS_OPS:
            # The caches and the indexer's queries in one op (~0.7 ms per layer in PyTorch while decoding)
            iq = torch.ops.frame_qwen4.qsa_prepare(
                k[:n], v[:n], key_cache, value_cache, main.slot_mapping[:n], projected_qk[:n], positions[:n],
                self._cos_sin_f32(), indexer.q_layernorm.weight, indexer.k_layernorm.weight,
                indexer.q_layernorm.variance_epsilon, indexer.raw_key_cache.key_cache[:, :, 0], raw.query_start_loc,
                raw.seq_lens, raw.block_table, raw.slot_mapping, raw.num_actual_tokens,
                indexer.compressed_key_cache.kv_cache[:, :, 0], comp.block_table, indexer.compress_ratio,
                indexer.index_n_heads)
            rows, count = indexer.select_rows(iq, comp)
            out = torch.ops.frame_qwen4.qsa_attention(
                q[:n].float(), key_cache, value_cache, main.block_table.to(torch.int32),
                raw.token_to_req[:n].to(torch.int32), rows, count, self.scaling)
            output[:n] = out.to(output.dtype)
            return
        if key_cache.dtype == torch.uint8:
            raise NotImplementedError("the NVFP4 K/V cache needs the ops of qwen4_ops.cpp")
        block_size = key_cache.shape[1]
        slots = main.slot_mapping[:n]
        keep = slots >= 0
        blocks, offsets = torch.div(slots[keep], block_size, rounding_mode="floor"), slots[keep] % block_size
        key_cache[blocks, offsets] = k[:n][keep]
        value_cache[blocks, offsets] = v[:n][keep]

        # The indexer: queries normed and rotated, keys pooled into the compressed cache.
        cos_sin = self.rotary_emb.cos_sin_cache
        iq, raw_keys = projected_qk[:n].split(
            [indexer.index_n_heads * indexer.index_head_dim, indexer.index_head_dim], dim=-1)
        iq = indexer.q_layernorm(iq.reshape(n, indexer.index_n_heads, indexer.index_head_dim))
        cos, sin = cos_sin[positions[:n]].float().chunk(2, dim=-1)
        iq = _rope_neox(iq, cos, sin)
        indexer.update_caches(raw_keys.contiguous(), cos_sin, raw, comp)

        # Sparse attention, one query at a time (grouped by the KV heads).
        selected = indexer.select(iq, comp)
        token_to_req = raw.token_to_req[:n].tolist()
        group = self.num_heads // self.num_kv_heads
        for t in range(n):
            table = main.block_table[token_to_req[t]]
            tokens = selected[t]
            ks = _gather_rows(key_cache, table, tokens, block_size).float()  # [m, kv heads, d]
            vs = _gather_rows(value_cache, table, tokens, block_size).float()
            qt = q[t].float().view(self.num_kv_heads, group, self.head_dim)
            scores = torch.einsum("hgd,mhd->hgm", qt, ks) * self.scaling
            probs = torch.softmax(scores, dim=-1)
            output[t] = torch.einsum("hgm,mhd->hgd", probs, vs).reshape(self.num_heads, self.head_dim).to(
                output.dtype)
