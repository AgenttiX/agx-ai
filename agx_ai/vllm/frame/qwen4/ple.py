"""Qwen4's PLE layer (hashed n-gram embeddings injected into the hyper-connection streams) on the CPU.

The n-gram table (41 GB in BF16, 16 rows of 256 bytes per token) is not loaded: it is memory-mapped from the
checkpoint's safetensors file (`ple.safetensors` of convert_qwen4.py), and the rows of each step are read from the SSD
through the page cache: with `pread` on the I/O threads of the ops (`read_rows`, ~16 reads at a time), else from the
memory map after `posix_fadvise(WILLNEED)` for all of them, as nvidia/ngram_embedding.py's disk offload does.

The short convolution's history is vLLM's short-conv Mamba state (`PleShortConvAttentionBackend`).
"""

from collections.abc import Sequence
import json
import math
import mmap
import os
from pathlib import Path
import struct
from typing import Any, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import _build_layer_multipliers, _find_nth_prime_after
from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
)

from . import spec
from .ops import HAS_OPS, readonly_tensor, run

_PAGE = mmap.PAGESIZE


class NGramTable:
    """The memory-mapped n-gram table: the shards `...{prefix}.ngram_embedding.shard_N.weight` of a safetensors file."""

    def __init__(self, path: Path, prefix: str) -> None:
        self.fd: int = os.open(path, os.O_RDONLY)
        with path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        shards = sorted(
            (int(name.rsplit("shard_", 1)[1].split(".")[0]), info)
            for name, info in header.items()
            if f"{prefix}.ngram_embedding.shard_" in name
        )
        assert shards, "no PLE shards"
        assert [i for i, _ in shards] == list(range(len(shards))), "missing PLE shards"
        self.dim: int
        rows, self.dim = shards[0][1]["shape"]
        assert all(info["shape"] == [rows, self.dim] and info["dtype"] == "BF16" for _, info in shards)
        self.shard_rows: int = rows
        self.num_rows: int = rows * len(shards)
        self.row_bytes: int = self.dim * 2
        self.bases: torch.Tensor = torch.tensor([data_start + info["data_offsets"][0] for _, info in shards],
                                                dtype=torch.int64)
        # The rows are random: no readahead around them
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        self.mm: mmap.mmap = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
        self.bytes: torch.Tensor = readonly_tensor(self.mm)

    def _offsets(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.flatten()
        shard = torch.div(flat, self.shard_rows, rounding_mode="floor")
        return self.bases[shard] + (flat - shard * self.shard_rows) * self.row_bytes

    def lookup_start(self, ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Starts reading the rows of `ids` [T, heads]: [T, heads * dim] (BF16) after read_rows_wait(ticket)."""
        rows, ticket = torch.ops.frame_qwen4.read_rows_start(self.fd, self._offsets(ids), self.row_bytes)
        return rows.view(torch.bfloat16).view(ids.shape[0], -1), ticket

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Rows [len(ids), dim] (BF16) of the int64 ids."""
        start = self._offsets(ids)
        if HAS_OPS:
            rows = torch.ops.frame_qwen4.read_rows(self.fd, start, self.row_bytes).view(torch.bfloat16)
            return rows.view(*ids.shape, self.dim)
        # Queue the reads of all pages first, so that the SSD serves them in parallel.
        for page in torch.unique(torch.div(start, _PAGE, rounding_mode="floor")).tolist():
            os.posix_fadvise(self.fd, page * _PAGE, _PAGE, os.POSIX_FADV_WILLNEED)
        index = (start.unsqueeze(1) + torch.arange(self.row_bytes)).flatten()
        rows = self.bytes[index].view(torch.bfloat16)
        return rows.view(*ids.shape, self.dim)


class Qwen4ExpNGramIds:
    """The hashed n-gram ids of each token (`Qwen4ExpTextNGramEmbedding` of transformers)."""

    def __init__(self, config: Qwen4ExpTextConfig) -> None:
        self.ngram_size: int = int(config.ngram_size)
        self.heads_per_ngram: int = int(config.heads_per_ngram)
        self.eos: int = int(config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id)
        # From the checkpoint (layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets)
        self.multipliers: torch.Tensor = torch.empty(self.ngram_size, dtype=torch.int64)
        self.sizes: torch.Tensor = torch.empty((self.ngram_size - 1) * self.heads_per_ngram, dtype=torch.int64)
        self.offsets: torch.Tensor = torch.empty_like(self.sizes)

    def _shift(self, history: torch.Tensor, shift: int) -> torch.Tensor:
        """`_shift_right_ignore_eos` of transformers for one sequence."""
        if shift == 0:
            return history
        n = history.shape[0]
        pos = torch.arange(n)
        eos_pos = torch.where(history == self.eos, pos, -1)
        prev_eos = torch.cat([eos_pos.new_full((1,), -1), torch.cummax(eos_pos, 0).values[:-1]])
        in_segment = pos - (prev_eos + 1)
        source = pos - shift
        shifted = history[source.clamp_min(0)]
        return torch.where((in_segment >= shift) & (source >= 0), shifted, self.eos)

    def __call__(self, input_ids: torch.Tensor, query_start_loc: torch.Tensor,
                 ngram_context: torch.Tensor) -> torch.Tensor:
        """Ids [tokens, heads] of the table for the tokens of each request (after its context tokens)."""
        out = torch.empty(input_ids.shape[0], self.sizes.shape[0], dtype=torch.int64)
        qsl = query_start_loc.tolist()
        for r in range(len(qsl) - 1):
            start, end = qsl[r], qsl[r + 1]
            if end <= start:
                continue
            ctx = ngram_context[r].long()
            history = torch.cat([ctx, input_ids[start:end].long()])
            shifted = [self._shift(history, s) for s in range(self.ngram_size)]
            blocks = []
            for ngram in range(2, self.ngram_size + 1):
                h0 = (ngram - 2) * self.heads_per_ngram
                mixed = shifted[0] * self.multipliers[0]
                for p in range(1, ngram):
                    mixed = torch.bitwise_xor(mixed, shifted[p] * self.multipliers[p])
                sizes = self.sizes[h0 : h0 + self.heads_per_ngram]
                offsets = self.offsets[h0 : h0 + self.heads_per_ngram]
                blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + offsets)
            out[start:end] = torch.cat(blocks, dim=-1)[ctx.shape[0] :]
        return out

    def few(self, tokens: list[int], count: int) -> torch.Tensor:
        """The ids of the last `count` of `tokens` (after at least ngram_size - 1 others), in plain Python.

        The same as __call__ for one request, without its ~60 PyTorch operations.
        """
        sizes, offsets, mult = self.sizes.tolist(), self.offsets.tolist(), self.multipliers.tolist()
        rows = []
        for t in range(len(tokens) - count, len(tokens)):
            mixed = tokens[t] * mult[0]
            valid = True
            for p in range(1, self.ngram_size):
                valid = valid and tokens[t - p] != self.eos
                mixed ^= (tokens[t - p] if valid else self.eos) * mult[p]
                h0 = (p - 1) * self.heads_per_ngram
                signed = (mixed + 2**63) % 2**64 - 2**63  # int64
                rows += [signed % sizes[h] + offsets[h] for h in range(h0, h0 + self.heads_per_ngram)]
        return torch.tensor(rows, dtype=torch.int64).view(count, -1)


class Qwen4ExpCPUPLELayer(nn.Module, MambaBase):
    """PLE: gate the n-gram values by the streams, add a dilated short convolution of them."""

    def __init__(self, config: Qwen4ExpTextConfig, vllm_config: VllmConfig, table_path: Path | None,
                 ple_layer_id: int, prefix: str) -> None:
        super().__init__()
        model_config = vllm_config.model_config
        self.model_config: ModelConfig = model_config
        self.cache_config: CacheConfig = vllm_config.cache_config
        self.prefix: str = prefix
        self.hidden_size: int = int(config.hidden_size)
        self.hc_count: int = int(config.hc_count)
        self.hc_hidden_size: int = self.hidden_size * self.hc_count
        self.conv_kernel_size: int = int(config.ple_conv_kernel_size)
        self.dilation: int = int(config.ngram_size)
        self.conv_state_len: int = (self.conv_kernel_size - 1) * self.dilation
        self.ngram_ids: Qwen4ExpNGramIds = Qwen4ExpNGramIds(config)
        # FRAME_QWEN4_DEBUG_NO_PLE=1: zero n-gram embeddings (for tests without the 41 GB table)
        if os.environ.get("FRAME_QWEN4_DEBUG_NO_PLE") == "1":
            table_path = None
        self.table: NGramTable | None = (None if table_path is None
                                         else NGramTable(table_path, f"layers.{ple_layer_id - 1}.ple.ple_embedding"))
        self.ple_embed_dim: int = int(config.ple_embed_dim)
        dtype = model_config.dtype
        assert isinstance(dtype, torch.dtype)  # resolved from "auto" by then
        self.kv_proj: MergedColumnParallelLinear = MergedColumnParallelLinear(
            self.ple_embed_dim, [self.hc_hidden_size, self.hidden_size], bias=False,
            params_dtype=dtype, quant_config=None, prefix=f"{prefix}.kv_proj", disable_tp=True)
        norm_args = (self.hc_hidden_size, config.rms_norm_eps, self.hidden_size, dtype)
        self.norm_key: GroupedGemmaRMSNorm = GroupedGemmaRMSNorm(*norm_args)
        self.norm_query: GroupedGemmaRMSNorm = GroupedGemmaRMSNorm(*norm_args)
        self.norm_conv: GroupedGemmaRMSNorm = GroupedGemmaRMSNorm(*norm_args)
        self.conv1d: nn.Conv1d = nn.Conv1d(self.hc_hidden_size, self.hc_hidden_size, self.conv_kernel_size,
                                           groups=self.hc_hidden_size, bias=False, dtype=model_config.dtype)
        # The n-gram constants, computed as transformers does (the checkpoint has them too)
        ple_index = config.ple_layer_ids.index(ple_layer_id)
        heads = (int(config.ngram_size) - 1) * int(config.heads_per_ngram)
        sizes = [_find_nth_prime_after(config.ngram_vocab_size_base - 1, ple_index * heads + h + 1)
                 for h in range(heads)]
        offsets = [sum(sizes[:h]) for h in range(heads)]
        self.layer_multipliers: nn.Parameter = nn.Parameter(_build_layer_multipliers(
            config.vocab_size, int(config.ngram_size), ple_index, config.seed), requires_grad=False)
        self.ngram_heads_vocab_sizes: nn.Parameter = nn.Parameter(torch.tensor(sizes), requires_grad=False)
        self.ngram_heads_offsets: nn.Parameter = nn.Parameter(torch.tensor(offsets), requires_grad=False)
        self.process_weights_after_loading()
        self.kv_cache: tuple[torch.Tensor, ...] = (torch.tensor([]),)
        # A verification step's history and inputs, for spec_rollback
        self._spec_saved: tuple[torch.Tensor, int, torch.Tensor] | None = None
        # The n-gram rows that decode_start() is reading, and its ticket
        self._reading: tuple[torch.Tensor, int] | None = None
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    # MambaBase
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:
        return PleShortConvAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype)

    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1, intermediate_size=self.hc_hidden_size, conv_kernel=self.conv_state_len + 1,
            num_spec=0)  # spec.py rolls back

    def process_weights_after_loading(self) -> None:
        self.ngram_ids.multipliers = self.layer_multipliers.data
        self.ngram_ids.sizes = self.ngram_heads_vocab_sizes.data
        self.ngram_ids.offsets = self.ngram_heads_offsets.data

    def _conv(self, x: torch.Tensor, metadata: PleShortConvAttentionMetadata | None) -> torch.Tensor:
        """silu(dilated depthwise convolution) of x [T, C] over each request's history; updates the history."""
        weight = self.conv1d.weight.squeeze(1).float()  # [C, K]
        out = torch.zeros_like(x)
        if metadata is None:
            return out
        assert metadata.num_spec_decodes == 0, "vLLM's speculative path is not supported (spec.py rolls back)"
        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)  # [slots, C, window]
        conv_state = conv_state[..., -self.conv_state_len :] if self.conv_state_len else conv_state
        state_indices = metadata.state_indices_tensor
        assert state_indices is not None
        # Decodes first, then prefills (vLLM's batch order), one row per request
        qsl_tensor = metadata.non_spec_query_start_loc
        if qsl_tensor is None:
            qsl_tensor = metadata.query_start_loc
        assert qsl_tensor is not None
        qsl = qsl_tensor[: metadata.num_decodes + metadata.num_prefills + 1].tolist()
        has_init = ([True] * metadata.num_decodes if metadata.has_initial_states_d is None
                    else metadata.has_initial_states_d.tolist())
        if metadata.num_prefills:
            assert metadata.has_initial_states_p is not None
            has_init += metadata.has_initial_states_p.tolist()
        taps = [k * self.dilation for k in range(self.conv_kernel_size)]  # offsets in [state | inputs]
        for r in range(len(qsl) - 1):
            start, end = qsl[r], qsl[r + 1]
            slot = int(state_indices[r])
            history = conv_state[slot] if has_init[r] else torch.zeros_like(conv_state[slot])
            seq = torch.cat([history.transpose(0, 1), x[start:end]])  # [state_len + n, C]
            n = end - start
            if spec.is_verification(len(qsl) - 1, n, has_init[r]):
                self._spec_saved = (conv_state, slot, seq)
            acc: torch.Tensor = sum(weight[:, k] * seq[taps[k] : taps[k] + n].float()
                                    for k in range(self.conv_kernel_size))
            # F.conv1d rounds its output to the model's dtype before the SiLU.
            acc = acc.to(x.dtype).float()
            out[start:end] = (acc * torch.sigmoid(acc)).to(x.dtype)
            conv_state[slot] = seq[-self.conv_state_len :].transpose(0, 1)
        return out

    def decode_start(self, input_ids: torch.Tensor, ngram_context: torch.Tensor) -> None:
        """Starts reading the n-gram rows of a decoding step (decode.py, before its first layer)."""
        assert self.table is not None
        ids = self.ngram_ids.few(ngram_context[0].tolist() + input_ids.tolist(), input_ids.shape[0])
        self._reading = self.table.lookup_start(ids)

    def decode(self, hyper: torch.Tensor, input_ids: torch.Tensor) -> None:
        """forward() for a decoding step (decode.py) of one request, in place, after decode_start()."""
        assert self._reading is not None
        rows, ticket = self._reading
        self._reading = None
        torch.ops.frame_qwen4.read_rows_wait(ticket)
        n = input_ids.shape[0]
        metadata = cast("dict[str, Any]", get_forward_context().attn_metadata)[self.prefix]
        slot = int(metadata.state_indices_tensor[0])
        conv_state = self.kv_cache[0]
        if is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)  # [slots, window, C]
        state = conv_state[slot, -self.conv_state_len :]
        seq = torch.ops.frame_qwen4.decode_ple(
            hyper, rows, self.kv_proj.weight, self.norm_key.weight, self.norm_query.weight, self.norm_conv.weight,
            self.conv1d.weight.squeeze(1).contiguous(), state, self.norm_key.variance_epsilon)
        self._spec_saved = (conv_state.transpose(-1, -2), slot, seq) if n > 1 else None

    def spec_rollback(self, keep: int) -> None:
        """The history after the first `keep` inputs of the last verification step (spec.py; 0: unchanged)."""
        if keep > 0 and self._spec_saved is not None:
            conv_state, slot, seq = self._spec_saved
            # seq is [history | inputs]
            conv_state[slot] = seq[keep : self.conv_state_len + keep].transpose(0, 1)
        self._spec_saved = None

    def run_op(self, *inputs: torch.Tensor, out: torch.Tensor) -> None:
        """The parts opaque to torch.compile (ops.py).

        With (input_ids, query_start_loc, ngram_context): the n-gram embeddings [T, ple_embed_dim]; with (x,): the
        short convolution of x [T, C] (which updates its history).
        """
        if len(inputs) == 3:
            input_ids, query_start_loc, ngram_context = inputs
            if self.table is None:  # dummy weights
                out.zero_()
                return
            ids = self.ngram_ids(input_ids.reshape(-1)[: out.shape[0]], query_start_loc, ngram_context)
            out.copy_(self.table.lookup(ids).flatten(-2))
        else:
            metadata = get_forward_context().attn_metadata
            layer_metadata = metadata.get(self.prefix) if isinstance(metadata, dict) else None
            out.copy_(self._conv(inputs[0], cast("PleShortConvAttentionMetadata | None", layer_metadata)))

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, query_start_loc: torch.Tensor,
                ngram_context: torch.Tensor) -> torch.Tensor:
        """hidden_states + PLE(hidden_states) [T, hc_count * hidden_size]."""
        num_tokens = hidden_states.shape[0]
        embeddings = run(self.prefix, hidden_states.new_empty(num_tokens, self.ple_embed_dim), input_ids,
                         query_start_loc, ngram_context)
        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split([self.hc_hidden_size, self.hidden_size], dim=-1)
        key_normed = self.norm_key(key).unflatten(-1, (self.hc_count, self.hidden_size))
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        gated_normed = self.norm_conv(gated)
        conv = run(self.prefix, torch.empty_like(gated_normed), gated_normed)
        # transformers: gated_value + short_conv, rounded, then added to the streams
        return hidden_states + (gated + conv)
