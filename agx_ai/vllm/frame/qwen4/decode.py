"""Decoding steps without torch.compile: the layers as C++ ops over whole layers (decode_step.h of vllm-frame/qwen4).

torch.compile's graph ran a decoding step as ~20 small operations per layer, each with its own parallel region and
conversions (README.md of vllm-frame). Here a run of Gated DeltaNet layers is one op with one parallel region
(`decode_layers`), and an attention layer another (`decode_attn`, which calls the QSA ops of qwen4_ops.cpp). Only
for batches of one request with up to MAX_TOKENS tokens after a prior state: decoding and verification steps (whose
recurrent states `decode_rollback` can restore); others (prompts) take the compiled graph.
"""

import os
from typing import Any

import torch
from vllm.forward_context import get_forward_context

from .ops import HAS_OPS
from .quant import pack_int4

# The most tokens of a step for this path (0: off; at most kMaxRows of decode_step.h)
MAX_TOKENS = int(os.environ.get("FRAME_QWEN4_DECODE_TOKENS", "16")) if HAS_OPS else 0


def _int4(layer: Any) -> torch.Tensor:
    """The packed weight of a W4A8 linear layer."""
    return getattr(layer, layer.scheme.kernel.w_q_name)


def _hc(m: Any) -> list[torch.Tensor]:
    down, up = m.input_mix_weight_down, m.input_mix_weight_up
    inject = torch.empty(0) if m.block_inject_weight is None else m.block_inject_weight.weight
    return [m.hc_norm.weight, down.weight_q, down.weight_s, up.weight_q, up.weight_s, inject]


class DecodePath:
    """Registers the layers of a Qwen4ExpCPUModel with the ops, and runs decoding steps through them."""

    def __init__(self, model: Any) -> None:
        self.model: Any = model
        self.caches: list[int] = []
        # The tokens of the last step, if it ran here (for rollback)
        self.last_tokens: int = 0

    def _register(self) -> None:
        # vLLM binds all the caches at once: the first layer's tell whether they changed (all of them: 0.2 ms a step)
        caches = [id(c) for c in self.model.layers[0].linear_attn.kv_cache]
        if caches == self.caches:
            return
        for i, layer in enumerate(self.model.layers):
            gdn, attn = [], []
            if hasattr(layer, "linear_attn"):
                a = layer.linear_attn
                gdn = [_int4(a.in_proj_qkvz), a.in_proj_ba.weight, a.conv1d.weight, a.A_log, a.dt_bias, a.norm.weight,
                       _int4(a.out_proj), a.kv_cache[0], a.kv_cache[1]]
            else:
                a = layer.self_attn
                attn = [_int4(a.qkv_proj), a.indexer.index_qk_proj.weight, a.q_norm.weight, a.k_norm.weight,
                        _int4(a.o_proj)]
            mlp = layer.mlp
            if getattr(mlp, "router_q4", None) is None:
                # The previous layer guesses this layer's experts (to read them ahead) with this copy: a quarter of
                # the BF16 router's bytes
                mlp.router_q4 = pack_int4(mlp.gate.weight)
            torch.ops.frame_qwen4.decode_register_layer(
                i, _hc(layer.attn_hyper_connection) + _hc(layer.mlp_hyper_connection), gdn, attn,
                [mlp.gate.weight, mlp.shared_expert_gate.weight, _int4(mlp.shared_expert.gate_up_proj),
                 _int4(mlp.shared_expert.down_proj), mlp.router_q4],
                mlp.experts.gate_up_bytes, mlp.experts.intermediate, mlp.top_k)
            if not hasattr(layer, "linear_attn"):
                ix = a.indexer
                torch.ops.frame_qwen4.decode_register_qsa(
                    i, a._cos_sin_f32(), ix.q_layernorm.weight.float(), ix.k_layernorm.weight.float(),  # noqa: SLF001
                    ix.q_layernorm.variance_epsilon, a.q_norm.variance_epsilon, ix.compress_ratio, ix.index_n_heads,
                    ix.block_topk, ix.output_width, a.scaling)
        self.caches = caches

    def slots(self, num_tokens: int) -> list[int] | None:
        """Per layer, the slot of the request's recurrent states (-1: attention layers).

        None if the batch is not a decoding step for this path. vLLM puts the Gated DeltaNet layers in several cache
        groups with slots of their own; the layers of a group share the metadata object.
        """
        metadata = get_forward_context().attn_metadata
        if num_tokens > MAX_TOKENS or not isinstance(metadata, dict):
            return None
        slots: list[int] = []
        groups: dict[int, int] = {}
        for layer in self.model.layers:
            if not hasattr(layer, "linear_attn"):
                slots.append(-1)
                continue
            meta: Any = metadata[layer.linear_attn.prefix]
            if id(meta) not in groups:
                if (meta.num_actual_tokens != num_tokens or meta.num_prefills + meta.num_decodes != 1
                        or meta.spec_sequence_masks is not None
                        or (meta.num_prefills and not bool(meta.has_initial_state[0]))):
                    return None
                groups[id(meta)] = int(meta.non_spec_state_indices_tensor[0])
            slots.append(groups[id(meta)])
        return slots

    def __call__(self, input_ids: torch.Tensor, positions: torch.Tensor, ngram_context: torch.Tensor | None,
                 slots: list[int]) -> torch.Tensor:
        """The model's output for a step that `slots` accepts."""
        self._register()
        model = self.model
        ops = torch.ops.frame_qwen4
        for layer in model.layers:  # the n-gram rows are read meanwhile
            if layer.ple is not None:
                layer.ple.decode_start(input_ids, ngram_context)
        hyper = model.embed_input_ids(input_ids).repeat(1, model.config.hc_count)
        pos = positions[0] if positions.ndim == 2 else positions
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)  # slots() accepted the step
        self.last_tokens = input_ids.shape[0]
        first = 0
        for i, layer in enumerate(model.layers):
            if layer.ple is None and hasattr(layer, "linear_attn"):
                continue
            if i > first:
                ops.decode_layers(hyper, first, slots[first:i])
            first = i
            if layer.ple is not None:
                layer.ple.decode(hyper, input_ids)
            if not hasattr(layer, "linear_attn"):
                self._attention(hyper, i, layer.self_attn, pos, metadata)
                first = i + 1
        if first < len(model.layers):
            ops.decode_layers(hyper, first, slots[first:])
        return ops.decode_mixer(hyper, _hc(model.hyper_connection_mixer))

    @staticmethod
    def _attention(hyper: torch.Tensor, i: int, attn: Any, pos: torch.Tensor, metadata: dict) -> None:
        """QSA layer i (qsa.py's caches and metadata) and its MoE half, in place."""
        ix = attn.indexer
        main, raw = metadata[attn.layer_name], metadata[ix.raw_key_cache.prefix]
        comp = metadata[ix.compressed_key_cache.prefix]
        torch.ops.frame_qwen4.decode_attn(
            hyper, i, pos, attn.kv_cache, ix.raw_key_cache.key_cache, ix.compressed_key_cache.kv_cache,
            main.slot_mapping, main.block_table, raw.query_start_loc, raw.seq_lens, raw.block_table, raw.slot_mapping,
            raw.num_actual_tokens, raw.token_to_req, comp.block_table, comp.visible_blocks, comp.logical_positions)

    def rollback(self, keep: int) -> None:
        """The recurrent states after the first `keep` tokens of the last step (0: nothing was rejected)."""
        if keep > 0:
            torch.ops.frame_qwen4.decode_rollback(keep)
