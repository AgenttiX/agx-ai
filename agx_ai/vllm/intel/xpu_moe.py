# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ARG002  (vLLM's interface of the experts)
"""agx-ai: int4 MoE experts with DP4A for Intel GPUs without XMX (moe.cl), the XPU counterpart of dp4a_moe.py.

vLLM's XPU MoE kernels (vllm-xpu-kernels) are compiled only for Xe2/Xe3 and do not run on Meteor Lake's iGPU, and
Triton's tl.dot without DPAS runs at ~0.02 TFLOPS. These kernels compute the symmetric int4 experts (group size 32,
64 or 128, compressed-tensors) as W4A8 with int8 dot products, straight from the loaded weights (no repack): see moe.cl.
Selected by the XPU_W4A8 backend of fused_moe/oracle/int_wna16.py (vllm-intel.patch) with VLLM_XPU_W4A8=1 (the
default in this image).
"""

import os

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
    kInt4Static,
    kInt4Static32,
)
from vllm.platforms import current_platform

from . import ocl, xpu_experts

ENABLED = os.environ.get("VLLM_XPU_W4A8", "1") == "1"
ACT = {MoEActivation.SILU: 0, MoEActivation.GELU: 1, MoEActivation.GELU_TANH: 2}
# Up to this many tokens, the GEMV kernels (each slot reads its expert's weights); above, the grouped GEMM. The GEMV
# was faster for up to 8 tokens of both Gemma 4 26B-A4B and Qwen3.6-35B-A3B (e.g. 1.7 vs 2.9 ms for 8 tokens of
# Qwen3.6), whose slots rarely share experts.
DECODE_MAX_M = int(os.environ.get("VLLM_XPU_MOE_DECODE_MAX_M", "8"))
# Decode: gate/up values per subgroup (a work-group of 32 / NPS subgroups computes a block of 32), down outputs per
# subgroup, and the down kernel's work-group size.
NPS = int(os.environ.get("VLLM_XPU_MOE_NPS", "2"))
DOWN_R = int(os.environ.get("VLLM_XPU_MOE_DOWN_R", "2"))
DOWN_LWS = int(os.environ.get("VLLM_XPU_MOE_DOWN_LWS", "64"))
# Prefill: the tiles of BM rows (slots) of one expert, the rows per subgroup of gate/up (TM1) and down (TM2) (a
# work-group of BM / TM subgroups), the columns per lane of down (TN), and extra build options of the GEMMs. Measured
# for Gemma 4 26B-A4B (512 / 2048 tokens): 256 registers per thread 1.0 -> 1.9 / 2.4 TOPS (the 4 x TM accumulators
# of gate/up spill with 128); BM 64, TM 16, TM1 4 or TN 4 were the same or slower.
BM = int(os.environ.get("VLLM_XPU_MOE_BM", "32"))
TM1 = int(os.environ.get("VLLM_XPU_MOE_TM1", "8"))
TM2 = int(os.environ.get("VLLM_XPU_MOE_TM2", "8"))
TN = int(os.environ.get("VLLM_XPU_MOE_TN", "2"))
GEMM_OPTS: str = os.environ.get("VLLM_XPU_MOE_GEMM_OPTS", "-cl-intel-256-GRF-per-thread")


# The kernels of moe_impl() for a few tokens, by activation, blocks per scale (GR in moe.cl) and dtype.
_decode_kernels: dict[tuple[int, int, int, torch.dtype], tuple[int, int, int]] = {}


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize x [M, K] fp16 or bf16 (rows may be strided): the permuted q8 blocks [M, K] int8, (d, d * sum).

    The scales (d, d * sum) are [M, K / 32, 2] float32.
    """
    m, k = x.shape
    qa = torch.empty((m, k), dtype=torch.int8, device=x.device)
    ds = torch.empty((m, k // 32, 2), dtype=torch.float32, device=x.device)
    k_id = ocl.kernel("moe.cl", "moe_quantize", ocl.dtype_opt(x))
    ocl.launch(k_id, [k // 2, m], [16, 1], [x, x.stride(0), qa, ds, k])
    return qa, ds


def moe_impl(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    act: int,
    out: torch.Tensor | None = None,
    max_experts: int | None = None,
) -> torch.Tensor:
    """The MoE output [M, K] in x's dtype (into out if given) for x [M, K] fp16 or bf16.

    w13 [E, 2I, K / 8] and w2 [E, K, I / 8] int32 (compressed-tensors int4), their scales s13 [E, 2I, K / G] and
    s2 [E, K, I / G] fp16 (G: the group size, 32, 64 or 128), the routing topk_weights and topk_ids [M, topk], act
    as in ACT. max_experts: the most different experts in topk_ids, if fewer than E (the cache of xpu_experts.py).
    """
    m, k = x.shape
    e, n2, _ = w13.shape
    i_size = n2 // 2
    topk = topk_ids.shape[1]
    rows = m * topk
    if x.stride(1) != 1:
        x = x.contiguous()
    if out is None:
        out = torch.empty((m, k), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    if m <= DECODE_MAX_M:
        key = (act, k // 32 // s13.shape[2], i_size // 32 // s2.shape[2], x.dtype)
        kernels = _decode_kernels.get(key)
        if kernels is None:
            dt = ocl.dtype_opt(x)
            kernels = _decode_kernels[key] = (
                ocl.kernel("moe.cl", "moe_quantize", dt),
                ocl.kernel("moe.cl", "moe_gate_up_gemv", f"-DACT={act} -DNPS={NPS} -DGR={key[1]} {dt}"),
                ocl.kernel("moe.cl", "moe_down_gemv", f"-DR={DOWN_R} -DGR={key[2]} {dt}"),
            )
        # The allocations and launches in one call of ocl.cpp: decoding is limited by the host's time.
        ocl.ext().moe_decode(*kernels, x, w13, s13, w2, s2, topk_weights, topk_ids, out, 32 // NPS * 16, DOWN_R,
                             DOWN_LWS)
        return out
    ids = topk_ids.reshape(-1).to(torch.int32)
    tw = topk_weights.reshape(-1).to(torch.float32)
    qa, ds = quantize(x)
    # Blocks of 32 per scale (GR in moe.cl): 1 for a group size of 32, 4 for 128.
    gr = f"-DGR={k // 32 // s13.shape[2]} {ocl.dtype_opt(x)}"
    gr2 = f"-DGR={i_size // 32 // s2.shape[2]} {ocl.dtype_opt(x)}"
    hq = torch.empty((rows, i_size), dtype=torch.int8, device=x.device)
    hds = torch.empty((rows, i_size // 32, 2), dtype=torch.float32, device=x.device)
    bm = BM
    sorted_rows = torch.empty(rows, dtype=torch.int32, device=x.device)
    cum = torch.empty(2 * (e + 1), dtype=torch.int32, device=x.device)
    cum_rows, cum_tiles = cum[: e + 1], cum[e + 1 :]
    ocl.launch(ocl.kernel("moe.cl", "moe_sort", f"-DMAX_E={max(e, 1)}"), [256], [256],
               [ids, rows, e, bm, sorted_rows, cum_rows, cum_tiles])
    max_tiles = min(rows // bm + (max_experts or e), rows)
    lws = bm // TM1 * 16
    k_id = ocl.kernel("moe.cl", "moe_gemm1", f"-DACT={act} -DTM={TM1} {GEMM_OPTS} {gr}")
    ocl.launch(k_id, [i_size // 32 * lws, max_tiles], [lws, 1],
               [w13, s13, qa, ds, sorted_rows, cum_rows, cum_tiles, hq, hds, i_size, k, topk, e])
    y2 = torch.empty((rows, k), dtype=torch.float16, device=x.device)
    lws = bm // TM2 * 16
    k_id = ocl.kernel("moe.cl", "moe_gemm2", f"-DTM={TM2} -DTN={TN} {GEMM_OPTS} {gr2}")
    ocl.launch(k_id, [(k + 16 * TN - 1) // (16 * TN) * lws, max_tiles], [lws, 1],
               [w2, s2, hq, hds, sorted_rows, cum_rows, cum_tiles, tw, y2, i_size, k, e])
    ocl.launch(ocl.kernel("moe.cl", "moe_sum", ocl.dtype_opt(x)), [(k // 2 + 63) // 64 * 64, m], [64, 1],
               [y2, out, out.stride(0), k, topk])
    return out


class XpuW4A8Experts(mk.FusedMoEExpertsModular):
    """Symmetric int4 experts (group size 32, 64 or 128) on the DP4A kernels of moe.cl (XPU).

    The weights are the loaded compressed-tensors ones, w13 [E, 2I, K / 8] and w2 [E, K, I / 8] int32, the scales
    [E, N, K / G] fp16 (process_weights_xpu_w4a8).
    """

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        """Standard (not batched) activations."""
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return ENABLED and current_platform.is_xpu()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key: QuantKey | None, activation_key: QuantKey | None) -> bool:
        # Symmetric int4 with fp16 group scales: kInt4Static32, or kInt4Static for the other group sizes (vLLM does not
        # keep their size in the key; process_weights_xpu_w4a8 checks that it is 32, 64 or 128).
        if activation_key is not None or weight_key is None:
            return False
        return weight_key in (kInt4Static32, kInt4Static) or (
            weight_key.dtype == kInt4Static32.dtype and weight_key.symmetric
            and weight_key.scale == ScaleDesc(torch.float16, True, GroupShape(1, 64)))

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in ACT

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return moe_parallel_config.ep_size == 1

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        """The kernels apply the routing weights and sum the top-k experts themselves."""
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """No workspaces (moe_impl allocates its small buffers from PyTorch's cache), the output [M, K]."""
        return (0,), (0,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        """The experts' output for hidden_states into output."""
        if hidden_states.dtype not in (torch.float16, torch.bfloat16) or hidden_states.dim() != 2:
            raise NotImplementedError("XpuW4A8Experts: only 2D float16 or bfloat16 activations")
        if expert_map is not None:
            raise NotImplementedError("XpuW4A8Experts: no expert parallelism")
        if apply_router_weight_on_input:
            if topk_ids.shape[1] != 1:
                raise NotImplementedError("XpuW4A8Experts: router weights on the input only with top-1")
            hidden_states = hidden_states * topk_weights.to(hidden_states.dtype)
            topk_weights = torch.ones_like(topk_weights)
        assert self.w1_scale is not None
        assert self.w2_scale is not None
        if hasattr(w1, "agx_layer"):  # the experts are not in w1 and w2, but read from the SSD
            xpu_experts.store().forward(w1.agx_layer, hidden_states, topk_weights, topk_ids, ACT[activation], output)
            return
        moe_impl(hidden_states, w1, self.w1_scale, w2, self.w2_scale, topk_weights, topk_ids, ACT[activation], output)


def process_weights_xpu_w4a8(layer: torch.nn.Module) -> None:
    """The weights of the XPU_W4A8 backend of fused_moe/oracle/int_wna16.py (compressed-tensors layers).

    The packed weights stay as loaded ([E, N, K / 8] int32, the kernels read the compressed-tensors layout), and the
    scales become fp16 if they are not. Sets the parameters itself instead of returning them to
    replace_parameter(), which would copy every tensor into itself, or into the loaded storage (_in_own_storage): such
    copies of large tensors corrupted the host heap and the weights on Meteor Lake's iGPU (see xpu_w4a8.py).
    """
    for name in ("w13_weight_scale", "w2_weight_scale"):
        old = getattr(layer, name)
        packed = getattr(layer, name.replace("_scale", "_packed"))
        group = packed.shape[-1] * 8 // old.shape[-1]
        if group not in (32, 64, 128) or packed.shape[-1] * 8 != group * old.shape[-1]:
            raise ValueError(f"XpuW4A8Experts: {name} has a group size of {group}, not 32, 64 or 128")
        if old.dtype != torch.float16 or not old.is_contiguous():
            new = torch.nn.Parameter(old.data.to(torch.float16).contiguous(), requires_grad=False)
            if hasattr(old, "weight_loader"):
                new.weight_loader = old.weight_loader  # type: ignore[attr-defined]
            setattr(layer, name, new)
    if not layer.w13_weight_packed.shape[0]:
        layer.w13_weight_packed.agx_layer = xpu_experts.layer_number(layer.layer_name)
        xpu_experts.store()
    layer.w13_weight = layer.w13_weight_packed
    layer.w2_weight = layer.w2_weight_packed
