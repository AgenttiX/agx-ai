"""Qwen4's MoE block on the CPU, with the routed experts read from the SSD.

convert_qwen4.py packs each layer's 256 experts for KleidiAI's int4 x int8 kernel into `experts/layer_NN.bin`
(18.4 GB in all). qwen4_ops.cpp's `moe_experts_cached` keeps the experts in use in a cache of whole experts in memory
(FRAME_QWEN4_EXPERT_CACHE_MB) and reads the others with O_DIRECT, while it computes the cached ones. Each layer also
applies the next layer's router to its own input and starts reading the next layer's likely experts
(FRAME_QWEN4_PREFETCH_K). With FRAME_QWEN4_EXPERT_CACHE_MB=0, the experts are memory-mapped through the page cache
instead (slower: README.md).
"""

import mmap
import os
from pathlib import Path
from typing import cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.utils import extract_layer_index

import vllm

from .ops import HAS_OPS, readonly_tensor, register_module, run

GROUP = 32
# Experts per token that the next layer's router selects for this layer's input, read ahead (0: off)
PREFETCH_K = int(os.environ.get("FRAME_QWEN4_PREFETCH_K", "8"))
# FRAME_QWEN4_MOE_TRACE: qwen4_ops.cpp writes a line per prompt layer (its reads, waits and products) to this file
TRACE = bool(os.environ.get("FRAME_QWEN4_MOE_TRACE"))
# Prompts read the next layer's experts ahead too (FRAME_QWEN4_PROMPT_PREFETCH): "router" those of its router on this
# layer's input (89 % of them, precision 95 % with code, but the router's cost ate the gain, 2026-12-14), "all" all of
# them for chunks of at least 512 tokens (which use ~225 of 256 with code), "0" off
PROMPT_PREFETCH: str = os.environ.get("FRAME_QWEN4_PROMPT_PREFETCH", "0")
# The experts in a cache of whole experts in memory of this size (qwen4_ops.cpp's ExpertCache), read with O_DIRECT;
# 0: memory-mapped through the page cache
EXPERT_CACHE_MB = int(os.environ.get("FRAME_QWEN4_EXPERT_CACHE_MB", "4096"))
# A share of the prompts' experts on the GPU (qwen4_ops.cpp, frame_vk's moe_submit): the GPU's speed relative to the
# CPU's, by which each layer's experts are shared (0: off). The expert cache is then in memory that the GPU reads too
# (frame_vk's host_buffer: a memfd imported as dma-bufs; needs /dev/udmabuf in the container).
GPU_EXPERTS = float(os.environ.get("FRAME_QWEN4_GPU_EXPERTS", "0"))
_cache_memory: list[torch.Tensor] = []


def _use_gpu_memory(expert_bytes: int) -> None:
    """Before the first layer: the expert cache in frame_vk's host_buffer (as many slots as qwen4_ops.cpp makes)."""
    if _cache_memory or GPU_EXPERTS <= 0:
        return
    torch.ops.load_library(str(Path(vllm.__file__).parent / "_C_frame_vk.abi3.so"))
    slots = max(EXPERT_CACHE_MB * 1000000 // expert_bytes, 768)
    _cache_memory.append(torch.ops.frame_vk.host_buffer(slots * expert_bytes, expert_bytes))
    torch.ops.frame_qwen4.expert_cache_use_memory(_cache_memory[0])


class MmapExperts:
    """One layer's routed experts, packed for KleidiAI, in a memory-mapped file."""

    def __init__(self, path: Path, layer: int, num_experts: int, expert_bytes: int, gate_up_bytes: int, hidden: int,
                 intermediate: int) -> None:
        self.fd: int = os.open(path, os.O_RDONLY)
        size = os.fstat(self.fd).st_size
        assert size == num_experts * expert_bytes, (path, size)
        self.mm: mmap.mmap = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
        self.data: torch.Tensor = readonly_tensor(self.mm)
        self.expert_bytes: int = expert_bytes
        self.gate_up_bytes: int = gate_up_bytes
        self.hidden: int = hidden
        self.intermediate: int = intermediate
        self.layer: int = layer
        self.cached: bool = HAS_OPS and EXPERT_CACHE_MB > 0
        if self.cached:
            _use_gpu_memory(expert_bytes)
            torch.ops.frame_qwen4.expert_cache_add_layer(layer, str(path), expert_bytes, num_experts)

    def __call__(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                 prefetch: torch.Tensor | None = None) -> torch.Tensor:
        """sum_k weight_k * expert_k(x) for float32 x [T, hidden]."""
        if self.cached:
            empty = torch.empty(0, dtype=torch.long)
            return torch.ops.frame_qwen4.moe_experts_cached(x, topk_ids, topk_weights, self.layer, self.gate_up_bytes,
                                                            self.intermediate, empty if prefetch is None else prefetch)
        if HAS_OPS:
            return torch.ops.frame_qwen4.moe_experts(x, self.data, topk_ids, topk_weights, self.expert_bytes,
                                                     self.gate_up_bytes, self.intermediate)
        experts = torch.unique(topk_ids).tolist()
        for e in experts:
            self.mm.madvise(mmap.MADV_WILLNEED, e * self.expert_bytes, self.expert_bytes)
        out = torch.zeros_like(x)
        h, i = self.hidden, self.intermediate
        for e in experts:
            rows, k = torch.where(topk_ids == e)
            base = e * self.expert_bytes
            gate_up = self.data[base : base + self.gate_up_bytes]
            down = self.data[base + self.gate_up_bytes : base + self.expert_bytes]
            y = torch.ops.aten._dyn_quant_matmul_4bit(x[rows], gate_up, GROUP, h, 2 * i)  # noqa: SLF001
            y = torch.nn.functional.silu(y[:, :i]) * y[:, i:]
            y = torch.ops.aten._dyn_quant_matmul_4bit(y, down, GROUP, i, h)  # noqa: SLF001
            out.index_add_(0, rows, y * topk_weights[rows, k].unsqueeze(1))
        return out


class Qwen4ExpCPUSharedExpert(nn.Module):
    """The shared expert (int4, W4A8)."""

    def __init__(self, hidden: int, intermediate: int, quant_config: QuantizationConfig | None, prefix: str) -> None:
        super().__init__()
        self.gate_up_proj: MergedColumnParallelLinear = MergedColumnParallelLinear(
            hidden, [intermediate] * 2, bias=False, quant_config=quant_config, prefix=f"{prefix}.gate_up_proj")
        self.down_proj: RowParallelLinear = RowParallelLinear(
            intermediate, hidden, bias=False, quant_config=quant_config, prefix=f"{prefix}.down_proj")
        self.act_fn: SiluAndMul = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.gate_up_proj(x)
        y, _ = self.down_proj(self.act_fn(y))
        return y


class Qwen4ExpCPUSparseMoeBlock(nn.Module):
    """Router, memory-mapped routed experts and the gated shared expert."""

    def __init__(self, config: Qwen4ExpTextConfig, quant_config: QuantizationConfig | None, experts_path: Path | None,
                 expert_bytes: int, gate_up_bytes: int, prefix: str) -> None:
        super().__init__()
        self.num_experts: int = int(config.num_experts)
        self.top_k: int = int(config.num_experts_per_tok)
        self.norm_topk_prob: bool = bool(getattr(config, "norm_topk_prob", True))
        hidden = int(config.hidden_size)
        # BF16 in the checkpoint
        self.gate: ReplicatedLinear = ReplicatedLinear(hidden, int(config.num_experts), bias=False, quant_config=None,
                                                       prefix=f"{prefix}.gate")
        self.shared_expert: Qwen4ExpCPUSharedExpert = Qwen4ExpCPUSharedExpert(
            hidden, int(config.shared_expert_intermediate_size), quant_config, f"{prefix}.shared_expert")
        self.shared_expert_gate: ReplicatedLinear = ReplicatedLinear(hidden, 1, bias=False, quant_config=None,
                                                                     prefix=f"{prefix}.shared_expert_gate")
        # The router and the shared expert's gate as one product, from fuse_gates (None until the weights are loaded)
        self.gates: torch.Tensor | None = None
        self.op_name: str = prefix
        register_module(self, prefix)
        # The next layer's block (in a tuple, not a submodule), for prefetching its experts
        self.next_block: tuple[Qwen4ExpCPUSparseMoeBlock, ...] = ()
        self.experts: MmapExperts | None = None if experts_path is None else MmapExperts(
            experts_path, extract_layer_index(prefix), int(config.num_experts), expert_bytes, gate_up_bytes, hidden,
            int(config.moe_intermediate_size))

    def fuse_gates(self) -> None:
        """Puts the router's and the shared expert's gate's weights into one tensor, of which they become views.

        PyTorch's BF16 product with a single column (the gate) was ~100 times slower per MAC than the router's (prompt
        chunks of 2304 tokens: 1.9 ms per layer for the gate, 4.0 ms for the router), and the graph made a copy of the
        input for it; the padding rows (zeros) keep the product's width a multiple of 16.
        """
        n = self.num_experts
        router, gate = cast("nn.Parameter", self.gate.weight), cast("nn.Parameter", self.shared_expert_gate.weight)
        fused = torch.zeros((n + 16) // 16 * 16, router.shape[1], dtype=router.dtype)
        fused[:n] = router.data
        fused[n] = gate.data[0]
        router.data = fused[:n]
        gate.data = fused[n : n + 1]
        self.gates = fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gates is not None:
            both = (torch.ops.frame_qwen4.gemv_bf16(x, self.gates) if HAS_OPS
                    else torch.nn.functional.linear(x, self.gates))
            logits, gate = both[:, : self.num_experts], both[:, self.num_experts : self.num_experts + 1]
        else:
            logits, _ = self.gate(x)
            gate, _ = self.shared_expert_gate(x)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        weights, ids = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        shared = self.shared_expert(x)
        out = torch.sigmoid(gate) * shared
        if self.experts is not None:
            routed = run(self.op_name, x.new_empty(x.shape, dtype=torch.float32), x.float(), ids,
                         weights.to(x.dtype).float())
            out = out + routed.to(x.dtype)
        return out

    def run_op(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, *, out: torch.Tensor) -> None:
        """The routed experts (opaque to torch.compile, see ops.py).

        First, the next layer's router is applied to this layer's input, and the experts that it selects start being
        read from the SSD meanwhile (most of them are the ones that the next layer selects for its own input).
        """
        assert self.experts is not None
        nxt = self.next_block[0] if self.next_block else None
        predicted = torch.empty(0, dtype=torch.long)
        if PREFETCH_K and HAS_OPS and nxt is not None and nxt.experts is not None and x.shape[0] <= 8:
            predicted = torch.topk(torch.ops.frame_qwen4.gemv_bf16(x, nxt.gate.weight), PREFETCH_K, dim=-1).indices
        elif PROMPT_PREFETCH == "all" and nxt is not None and nxt.experts is not None and x.shape[0] >= 512:
            predicted = torch.arange(nxt.num_experts)
        elif (TRACE or PROMPT_PREFETCH == "router") and nxt is not None and nxt.experts is not None:
            # prompts: the next layer's router on this layer's input (BF16) names ~89 % of the experts that it reads,
            # with a precision of ~95 % (code, 2026-12-14); read ahead (PROMPT_PREFETCH) or only recorded in the trace
            predicted = torch.topk(torch.nn.functional.linear(x.to(nxt.gate.weight.dtype), nxt.gate.weight), self.top_k,
                                   dim=-1).indices
        out.copy_(self.experts(x, ids, weights, predicted))
