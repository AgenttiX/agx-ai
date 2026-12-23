"""Qwen4-35B-A3B (`qwen4_exp`) on vLLM's CPU backend, for the Steam Frame (../../../../vllm-frame).

vLLM 0.34 implements this model only for CUDA and ROCm (`vllm/models/qwen4_exp/{nvidia,amd}`). This is the text model
of nvidia/model.py with CPU versions of its parts: the Gated DeltaNet layers are vLLM's (with a faster prefill on Arm,
gdn.py), the hyper-connections and the lm_head are in int8 (quant.py), and the sparse attention (qsa.py), the PLE
layer (ple.py) and the MoE block with its experts on the SSD (moe.py) are this package's, with the ops of
../../../../vllm-frame/qwen4. The parts that torch.compile cannot trace are custom ops (ops.py); decoding steps bypass
the compiled graph (decode.py). The checkpoint is
convert_qwen4.py's (`frame_files.json`). Speculative decoding (n-gram drafts of cpu_mtp.py) with one request at a time,
its recurrent states rolled back by spec.py. No vision, no tensor or pipeline parallelism.
"""

from collections.abc import Iterable
import json
import mmap
import os
from pathlib import Path
import struct
from typing import ClassVar, cast

from huggingface_hub import try_to_load_from_cache
import torch
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsMRoPE
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, extract_layer_index, maybe_prefix
from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm, HyperConnectionConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

import vllm

from . import spec
from .decode import MAX_TOKENS, DecodePath
from .gdn import PIPELINE_TOKENS, patch_cpu_ops, pipelined_forward
from .moe import Qwen4ExpCPUSparseMoeBlock
from .ops import readonly_tensor, register_module, run
from .ple import Qwen4ExpCPUPLELayer
from .qsa import Qwen4ExpCPUQSAAttention
from .quant import Int8Linear, TwoStageLMHead, use_frame_bf16_linears

# vLLM's prefill kernel of the Gated DeltaNet layers is slow on Arm (gdn.py).
patch_cpu_ops()

# The hyper-connections' low-rank products of prompts on the GPU (frame_vk's gemm_q8.comp, hc_products): their int8
# weights are moved into Vulkan memory, where the decoding steps read them too (0: on the CPU)
GPU_HC = os.environ.get("FRAME_QWEN4_GPU_HC", "0") == "1"
# The router and the shared expert's gate of each layer as one product in prompts (Qwen4ExpCPUSparseMoeBlock.fuse_gates)
FUSE_GATES = os.environ.get("FRAME_QWEN4_FUSE_GATES", "1") == "1"
_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention", "full_attention")
_IGNORED_SUFFIXES = [".bias", "_bias", ".k_scale", "_k_scale", ".v_scale", "_v_scale", "_weight_scale",
                     "_input_scale"]


def _frame_files(vllm_config: VllmConfig) -> dict | None:
    """convert_qwen4.py's frame_files.json, or None (dummy weights).

    With the model directory as "root", and the paths of the n-gram table and the token embedding in the Hugging Face
    cache.
    """
    root = Path(vllm_config.model_config.model)
    if vllm_config.load_config.load_format == "dummy" or not (root / "frame_files.json").exists():
        return None
    files = json.loads((root / "frame_files.json").read_text())
    for key in ("ple", "embed"):
        source = files[key]
        path = try_to_load_from_cache(source["repo"], source["file"], revision=source["revision"])
        if not isinstance(path, str):
            raise FileNotFoundError(f"{source} is not in the Hugging Face cache (HF_HUB_CACHE)")
        files[key] = path
    return {**files, "root": root}


def _hc_config(config: Qwen4ExpTextConfig) -> HyperConnectionConfig:
    return HyperConnectionConfig(hc_count=config.hc_count, hidden_size=config.hidden_size,
                                 params_dtype=torch.bfloat16, hc_lowrank=config.hc_lowrank,
                                 rms_norm_eps=config.rms_norm_eps, hc_per_branch_norm=True)


class Qwen4ExpCPUGatedResidual(nn.Module):
    """common/hyperconnection.py's GatedResidual with the low-rank projections in int8 (quant.py).

    The mix is one op (hc_mix of qwen4_ops.cpp): PyTorch took ~2 ms for the ~30 ops of each of the 81 hyper-connections
    per token.
    """

    def __init__(self, config: HyperConnectionConfig, name: str, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count: int = config.hc_count
        self.hidden_size: int = config.hidden_size
        width = self.hc_count * self.hidden_size
        self.hc_norm: GroupedGemmaRMSNorm = GroupedGemmaRMSNorm(width, eps=config.rms_norm_eps,
                                                                group_size=self.hidden_size, dtype=config.params_dtype)
        self.input_mix_weight_down: Int8Linear = Int8Linear(width, config.hc_lowrank)
        self.input_mix_weight_up: Int8Linear = Int8Linear(config.hc_lowrank, width)
        self.block_inject_weight: nn.Linear | None = (
            nn.Linear(width, self.hc_count, bias=False, dtype=config.params_dtype) if use_combine else None)
        self.op_name: str = name
        register_module(self, name)

    def run_op(self, hyper_input: torch.Tensor, *, out: torch.Tensor) -> None:
        """Out [T, hidden + hc_count] float32: the mixed input and the injection weights."""
        if not hasattr(self, "_inject"):
            self._inject = (torch.empty(0) if self.block_inject_weight is None
                            else self.block_inject_weight.weight.data.float())
            if GPU_HC:
                self._adopt_for_gpu()
        down, up = self.input_mix_weight_down, self.input_mix_weight_up
        mixed, inject = torch.ops.frame_qwen4.hc_mix(hyper_input, self.hc_norm.weight, down.weight_q, down.weight_s,
                                                      up.weight_q, up.weight_s, self._inject, self.hc_count,
                                                      self.hc_norm.variance_epsilon)
        out[:, : self.hidden_size].copy_(mixed)
        if inject.numel():
            out[:, self.hidden_size :].copy_(inject)

    def _adopt_for_gpu(self) -> None:
        """The low-rank projections' weights into frame_vk's Vulkan memory (hc_products), in place of the CPU's copy."""
        torch.ops.load_library(str(Path(vllm.__file__).parent / "_C_frame_vk.abi3.so"))
        for linear in (self.input_mix_weight_down, self.input_mix_weight_up):
            wq, ws = torch.ops.frame_vk.q8_adopt(linear.weight_q.data, linear.weight_s.data)
            linear.weight_q.data = wq
            linear.weight_s.data = ws

    def mix(self, hyper_input: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        width = self.hidden_size + (self.hc_count if self.block_inject_weight is not None else 0)
        out = run(self.op_name, hyper_input.new_empty(hyper_input.shape[0], width, dtype=torch.float32),
                  hyper_input)
        return out[:, : self.hidden_size].to(hyper_input.dtype), (hyper_input, out[:, self.hidden_size :])

    def combine(self, block_output: torch.Tensor, residuals: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        hyper_input, inject = residuals
        residual = hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
        out = residual + block_output.to(hyper_input.dtype).unsqueeze(-2) * inject.to(hyper_input.dtype).unsqueeze(-1)
        return out.flatten(-2)


EMBED_NAME = "model.language_model.embed_tokens.weight"


class MmapEmbedding(nn.Module):
    """The token embedding (BF16) memory-mapped from the checkpoint's safetensors file.

    Only the rows of the tokens in use are read (1 GiB less memory).
    """

    def __init__(self, path: Path, name: str, op_name: str) -> None:
        super().__init__()
        self.op_name: str = op_name
        register_module(self, op_name)
        with path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            info = json.loads(f.read(header_len))[name]
        assert info["dtype"] == "BF16", info
        self.rows: int
        self.dim: int
        self.rows, self.dim = info["shape"]
        start = 8 + header_len + info["data_offsets"][0]
        self.fd: int = os.open(path, os.O_RDONLY)
        self.mm: mmap.mmap = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
        self.weight: torch.Tensor = readonly_tensor(self.mm)[start : start + self.rows * self.dim * 2].view(
            torch.bfloat16).view(self.rows, self.dim)

    def run_op(self, input_ids: torch.Tensor, *, out: torch.Tensor) -> None:
        out.copy_(self.weight[input_ids.long()])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return run(self.op_name, self.weight.new_empty(input_ids.shape[0], self.dim), input_ids)


class Qwen4ExpCPUDecoderLayer(nn.Module):
    """A decoder layer: (PLE,) hyper-connection, Gated DeltaNet or QSA attention, hyper-connection, MoE."""

    def __init__(self, vllm_config: VllmConfig, layer_type: str, prefix: str) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.layer_idx: int = extract_layer_index(prefix)
        self.layer_type: str = layer_type
        files = _frame_files(vllm_config)
        self.ple: Qwen4ExpCPUPLELayer | None = None
        if self.layer_idx + 1 in config.ple_layer_ids:
            self.ple = Qwen4ExpCPUPLELayer(config, vllm_config, None if files is None else Path(files["ple"]),
                                           self.layer_idx + 1, prefix=f"{prefix}.ple")
        if layer_type == "linear_attention":
            self.linear_attn: QwenGatedDeltaNetAttention = QwenGatedDeltaNetAttention(
                config, vllm_config=vllm_config, prefix=f"{prefix}.linear_attn", gqa_interleaved_layout=False)
            # With drafted tokens, its states are rolled back by spec.py, not by vLLM's speculative path (whose wider
            # convolution states vLLM's CPU runner does not support)
            self.linear_attn.num_spec = 0
            # The whole layer as an op opaque to torch.compile, which pipelines prompt chunks (gdn.py): prompts ~5 %
            # faster, but decoding ~8 % slower outside the compiled graph, so off by default
            self.gdn_op_name: str | None = None
            if PIPELINE_TOKENS > 0:
                self.gdn_op_name = f"{prefix}.linear_attn_pipelined"
                register_module(self, self.gdn_op_name)
        elif layer_type in _QSA_LAYER_TYPES:
            self.self_attn: Qwen4ExpCPUQSAAttention = Qwen4ExpCPUQSAAttention(
                vllm_config=vllm_config, config=config, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")
        experts = None if files is None else files["root"] / files["experts"].format(layer=self.layer_idx)
        self.mlp: Qwen4ExpCPUSparseMoeBlock = Qwen4ExpCPUSparseMoeBlock(
            config, quant_config, experts, 0 if files is None else files["expert_bytes"],
            0 if files is None else files["gate_up_bytes"], prefix=f"{prefix}.mlp")
        self.attn_hyper_connection: Qwen4ExpCPUGatedResidual = Qwen4ExpCPUGatedResidual(
            _hc_config(config), f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection: Qwen4ExpCPUGatedResidual = Qwen4ExpCPUGatedResidual(
            _hc_config(config), f"{prefix}.mlp_hyper_connection")

    def run_op(self, x: torch.Tensor, *, out: torch.Tensor) -> None:
        """The Gated DeltaNet layer, pipelined for prompt chunks (opaque to torch.compile, see ops.py)."""
        y = pipelined_forward(self.linear_attn, x)
        out.copy_(self.linear_attn(hidden_states=x) if y is None else y)

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor, input_ids: torch.Tensor | None,
                query_start_loc: torch.Tensor | None, ngram_context: torch.Tensor | None) -> torch.Tensor:
        if self.ple is not None:
            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(hidden_states, input_ids, query_start_loc, ngram_context)
        block_input, residuals = self.attn_hyper_connection.mix(hidden_states)
        if self.layer_type == "linear_attention":
            if self.gdn_op_name is not None:
                out = run(self.gdn_op_name, block_input.new_empty(block_input.shape), block_input)
            else:
                out = self.linear_attn(hidden_states=block_input)
        else:
            out = self.self_attn(positions=positions, hidden_states=block_input)
        hidden_states = self.attn_hyper_connection.combine(out, residuals)
        block_input, residuals = self.mlp_hyper_connection.mix(hidden_states)
        out = self.mlp(block_input)
        return self.mlp_hyper_connection.combine(out, residuals)


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1, "inputs_embeds": 0, "query_start_loc": 0,
                                         "ngram_context": 0})
class Qwen4ExpCPUModel(nn.Module):
    """The text model: embedding, decoder layers, the final hyper-connection mixer."""

    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_stacked={"ple.key_proj": ("ple.kv_proj", 0), "ple.value_proj": ("ple.kv_proj", 1)},
        orig_to_new_substr={"ple.ple_embedding.layer_multipliers": "ple.layer_multipliers",
                            "ple.ple_embedding.ngram_heads_vocab_sizes": "ple.ngram_heads_vocab_sizes",
                            "ple.ple_embedding.ngram_heads_offsets": "ple.ngram_heads_offsets"},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config: Qwen4ExpTextConfig = config
        files = _frame_files(vllm_config)
        self.embed_tokens: nn.Module = (VocabParallelEmbedding(config.vocab_size, config.hidden_size) if files is None
                                        else MmapEmbedding(Path(files["embed"]), EMBED_NAME,
                                                      f"{prefix}.embed_tokens"))
        self.layers: nn.ModuleList = nn.ModuleList([
            Qwen4ExpCPUDecoderLayer(vllm_config, config.layer_types[i], prefix=f"{prefix}.layers.{i}")
            for i in range(config.num_hidden_layers)
        ])
        self.hyper_connection_mixer: Qwen4ExpCPUGatedResidual = Qwen4ExpCPUGatedResidual(
            _hc_config(config), f"{prefix}.hyper_connection_mixer", use_combine=False)
        for layer, nxt in zip(self.layers, self.layers[1:], strict=False):
            layer.mlp.next_block = (nxt.mlp,)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor,
                inputs_embeds: torch.Tensor | None = None, query_start_loc: torch.Tensor | None = None,
                ngram_context: torch.Tensor | None = None) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        hidden_states = inputs_embeds.repeat(1, self.config.hc_count)
        for layer in self.layers:
            hidden_states = layer(hidden_states, positions, input_ids, query_start_loc, ngram_context)
        mixed, _ = self.hyper_connection_mixer.mix(hidden_states)
        return mixed

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        skip = {"hyper_connection_mixer.block_inject_weight": None}
        mapper = self.hf_to_vllm_mapper | WeightsMapper(orig_to_new_substr=skip)
        loader = AutoWeightsLoader(self, ignore_unexpected_suffixes=_IGNORED_SUFFIXES.copy())
        return loader.load_weights(weights, mapper=mapper)


class Qwen4ExpCPUForCausalLM(nn.Module, HasInnerState, SupportsMRoPE, IsHybrid):
    """Qwen4ExpForCausalLM on the CPU."""

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"model.language_model.": "model."})
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config: Qwen4ExpTextConfig = config
        self.vllm_config: VllmConfig = vllm_config
        self.model: Qwen4ExpCPUModel = Qwen4ExpCPUModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        # int8, the candidates of an int4 copy (quant.py)
        self.lm_head: TwoStageLMHead = TwoStageLMHead(config.hidden_size, config.vocab_size)
        use_frame_bf16_linears(self)
        self.decode: DecodePath = DecodePath(self.model)
        if vllm_config.speculative_config is not None:
            drafts = vllm_config.speculative_config.num_speculative_tokens or 0
            if drafts >= spec.MAX_VERIFY:
                # the states of longer steps would not be kept, and rejected drafts would stay in them
                raise ValueError(f"num_speculative_tokens must be at most {spec.MAX_VERIFY - 1}, not {drafts}")
            spec.enable()

    def frame_spec_rollback(self, num_rejected: torch.Tensor) -> None:
        """After a step with drafted tokens (vllm-cpu.patch): the recurrent states of the accepted tokens only."""
        fast = self.decode.last_tokens  # the step ran in decode.py
        total = fast or spec.verified_tokens()
        rejected = int(num_rejected[0]) if num_rejected.numel() == 1 else 0
        keep = total - rejected if total and rejected else 0
        if fast:
            self.decode.rollback(keep)
        else:
            spec.rollback_gdn(keep)
        for layer in self.model.layers:
            if layer.ple is not None:
                layer.ple.spec_rollback(keep)

    @staticmethod
    def get_cpu_model_state_cls() -> type:
        from .model_state import Qwen4ExpCPUModelState  # noqa: PLC0415 - imports the CPU runner

        return Qwen4ExpCPUModelState

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor, intermediate_tensors: object = None,  # noqa: ARG002
                inputs_embeds: torch.Tensor | None = None, **kwargs: object) -> torch.Tensor:
        query_start_loc = cast("torch.Tensor | None", kwargs.get("query_start_loc"))
        ngram_context = cast("torch.Tensor | None", kwargs.get("ngram_context"))
        # Decoding and verification steps of one request: the layers as whole-layer ops (decode.py)
        if input_ids is not None and input_ids.shape[0] <= MAX_TOKENS:
            slots = self.decode.slots(input_ids.shape[0])
            if slots is not None:
                return self.decode(input_ids, positions, ngram_context, slots)
        self.decode.last_tokens = 0
        return self.model(input_ids, positions, inputs_embeds, query_start_loc=query_start_loc,
                          ngram_context=ngram_context)

    def embed_input_ids(self, input_ids: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.lm_head(hidden_states)

    def get_mrope_input_positions(self, input_tokens: list[int],
                                  mm_features: list) -> tuple[torch.Tensor, int]:  # noqa: ARG002
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    # The Mamba states: the Gated DeltaNet layers' and the PLE layer's short convolution
    @classmethod
    def get_ple_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype)

    @classmethod
    def get_ple_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> tuple[tuple[int, int]]:
        c = vllm_config.model_config.hf_text_config
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1, intermediate_size=c.hidden_size * c.hc_count,
            conv_kernel=(c.ple_conv_kernel_size - 1) * c.ngram_size + 1, num_spec=0)  # spec.py rolls back

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig) -> tuple[torch.dtype, torch.dtype]:
        return cast("tuple[torch.dtype, torch.dtype]", MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype))

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> tuple[tuple[int, int], tuple[int, int, int]]:
        c = vllm_config.model_config.hf_text_config
        shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size, c.linear_num_key_heads, c.linear_num_value_heads,
            c.linear_key_head_dim, c.linear_value_head_dim, c.linear_conv_kernel_dim, 0)  # spec.py rolls back
        return cast("tuple[tuple[int, int], tuple[int, int, int]]", shape)

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types: set[MambaAttentionBackendEnum]) -> MambaStateCopyFuncsByType:
        funcs = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: MambaStateCopyFuncCalculator.short_conv_state_copy_func(),
        }
        return {t: funcs[t] for t in mamba_types}

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig) -> tuple[MambaSpec, ...]:
        return (
            MambaSpec(shapes=cls.get_mamba_state_shape_from_config(vllm_config),
                      dtypes=cls.get_mamba_state_dtype_from_config(vllm_config), block_size=-1),
            MambaSpec(shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                      dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config), block_size=-1,
                      tp_replicated=True),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_prefix={"mtp.": None, "model.visual.": None})
        loader = AutoWeightsLoader(self, ignore_unexpected_suffixes=_IGNORED_SUFFIXES.copy())
        loaded = loader.load_weights(weights, mapper=mapper)
        if FUSE_GATES:
            for layer in self.model.layers:
                if isinstance(layer.mlp, Qwen4ExpCPUSparseMoeBlock):
                    layer.mlp.fuse_gates()
        files = _frame_files(self.vllm_config)
        self.lm_head.finish_loading(None if files is None else _tensor_file(files["root"], "lm_head.weight_q"))
        return loaded


def _tensor_file(root: Path, name: str) -> tuple[Path, str] | None:
    """The safetensors file of the model directory that holds a tensor, and its name."""
    for path in sorted(root.glob("*.safetensors")):
        with path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if name in json.loads(f.read(header_len)):
                return path, name
    return None


class Qwen4ExpCPUForConditionalGeneration(Qwen4ExpCPUForCausalLM):
    """The registered architecture (Qwen4MoeForConditionalGeneration), text only."""
