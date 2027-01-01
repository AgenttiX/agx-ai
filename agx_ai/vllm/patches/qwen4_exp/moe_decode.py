# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the routed experts of a decode step with the routing of ops/moe_route.py (Marlin experts, sm_80/sm_86).

vLLM's MoE runner routes with five kernels (router GEMM, its split-K reduction, softmax/top-k, and the two kernels of
moe_align_block_size), ~19 us per layer and step on the RTX 3090; ``moe_route`` does it in one launch, and the
experts run with vLLM's own ``_fused_marlin_moe`` on the layer's Marlin weights. For 1-16 tokens only; prefill keeps
the runner. The path is set up on the first eager call (after the Marlin repack) if the layer is plain softmax top-k
routing to Marlin experts without an expert map, LoRA or routed scaling, and checked there against the runner's
output; otherwise, or with QWEN4_MOE_ROUTE=0, the runner is used.
"""

import os
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import _fused_marlin_moe, fused_marlin_moe
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType

from .ops.moe_route import MAX_M, moe_route, moe_route_init

logger: Any = init_logger(__name__)

ENABLED: bool = os.environ.get("QWEN4_MOE_ROUTE", "1") != "0"
# fused_marlin_moe's block size for M * top_k / E / block < 0.9 (all decode sizes here).
BLOCK_M = 8


class MoeDecode:
    """The routed experts of a decode step of one layer (ValueError or AttributeError if the path does not apply)."""

    def __init__(self, runner: Any) -> None:
        router = runner.router
        experts = runner.routed_experts
        method = experts.quant_method
        kernel = getattr(method, "moe_kernel", None)
        fe: Any = getattr(kernel, "fused_experts", None)
        gate = getattr(runner, "gate", None)
        weight: Any = getattr(gate, "weight", None)
        reasons = []
        if type(fe).__name__ != "MarlinExperts":
            reasons.append(f"experts {type(fe).__name__}")
        if getattr(method, "is_monolithic", True):
            reasons.append("monolithic")
        if type(router).__name__ != "FusedTopKRouter" or getattr(router, "scoring_func", None) != "softmax":
            reasons.append(f"router {type(router).__name__} {getattr(router, 'scoring_func', None)}")
        if getattr(runner, "routed_scaling_factor", 1.0) != 1.0:
            reasons.append("routed scaling")
        if runner.routed_input_transform is not None or runner.routed_output_transform is not None:
            reasons.append("routed transforms")
        if getattr(experts, "apply_router_weight_on_input", False):
            reasons.append("router weight on input")
        if getattr(experts, "expert_map", None) is not None:
            reasons.append("expert map")
        if getattr(fe, "_lora_context", None) is not None:
            reasons.append("LoRA")
        if weight is None or weight.dtype not in (torch.bfloat16, torch.float16) or weight.dim() != 2:
            reasons.append("gate weight")
        if reasons:
            raise ValueError(", ".join(reasons))
        self.runner: Any = runner
        self.fe: Any = fe
        self.experts: Any = experts
        self.gate_weight: torch.Tensor = weight.contiguous()
        self.top_k: int = router.top_k
        self.renormalize: bool = bool(router.renormalize)
        self.num_experts: int = weight.shape[0]
        self.quant_type: ScalarType = ScalarType.from_id(fe.quant_type_id)
        self.round_logits: bool = False
        moe_route_init(self.num_experts)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of the experts' outputs for 1-16 tokens."""
        m, k = x.shape
        fe = self.fe
        topk_w, topk_ids, sorted_ids, expert_ids, ntpp = moe_route(
            x, self.gate_weight, self.top_k, self.renormalize, BLOCK_M, self.round_logits)
        out = _fused_marlin_moe(
            hidden_states=x,
            w1=self.experts.w13_weight,
            w2=self.experts.w2_weight,
            bias1=fe.w1_bias,
            bias2=fe.w2_bias,
            w1_scale=fe.w1_scale,
            w2_scale=fe.w2_scale,
            topk_weights=topk_w,
            num_topk=self.top_k,
            quant_type=self.quant_type,
            apply_router_weight_on_input=False,
            expert_map=None,
            block_size_m=BLOCK_M,
            sorted_token_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_post_padded=ntpp,
            activation=self.experts.activation,
            activation_func=fe.activation,
            activation_config=getattr(fe, "activation_config", None),
            topk_ids=topk_ids,
            global_scale1=fe.g1_alphas,
            global_scale2=fe.g2_alphas,
            w1_zeros=fe.w1_zp,
            w2_zeros=fe.w2_zp,
        ).view(m, self.top_k, k)
        return out.sum(dim=1)


def maybe_moe_decode(runner: Any, x: torch.Tensor, prefix: str) -> MoeDecode | None:
    """The decode path of ``runner`` set up and checked on ``x`` (an eager call), or None."""
    # Measured on sm_86 (Marlin experts); older GPUs (../../vllm-t550, ../../vllm-t480) keep their own kernels.
    if not current_platform.has_device_capability(80):
        return None
    if not ENABLED or torch.cuda.is_current_stream_capturing() or x.shape[0] == 0 or x.shape[0] > MAX_M:
        return None
    try:
        path = MoeDecode(runner)
    except (AttributeError, ValueError) as e:
        logger.info_once("QWEN4_MOE_ROUTE: not used (%s)", e)
        return None
    # Checked on random hidden states of 16 tokens (the warmup runs may feed zeros, which would check nothing), in
    # two parts, as near-ties of the 8th and 9th expert may fall either way with another summation order: the routing
    # against the runner's router, and the experts against vLLM's fused_marlin_moe with the same routing.
    gen = torch.Generator(device=x.device).manual_seed(0)
    xt = torch.randn((MAX_M, x.shape[1]), generator=gen, device=x.device, dtype=torch.float32).to(x.dtype)
    logits, _ = runner.gate(xt)
    path.round_logits = logits.dtype != torch.float32
    ref_w, ref_ids = runner.router.select_experts(hidden_states=xt, router_logits=logits)
    tw, tid, *_ = moe_route(xt, path.gate_weight, path.top_k, path.renormalize, BLOCK_M, path.round_logits)
    same = (tid.sort(dim=1).values == ref_ids.to(torch.int32).sort(dim=1).values).all(dim=1)
    werr = (tw - ref_w.float())[same].abs().max().item() if bool(same.any()) else 1.0
    fe = path.fe
    ref = fused_marlin_moe(
        xt, path.experts.w13_weight, path.experts.w2_weight, fe.w1_bias, fe.w2_bias, fe.w1_scale, fe.w2_scale,
        tw, tid, fe.quant_type_id, activation=path.experts.activation, activation_func=fe.activation,
        global_scale1=fe.g1_alphas, global_scale2=fe.g2_alphas, w1_zeros=fe.w1_zp, w2_zeros=fe.w2_zp,
        activation_config=getattr(fe, "activation_config", None))
    y = path(xt)
    err = ((y.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30)).item()
    n_same = int(same.sum().item())
    if n_same < MAX_M - 2 or not werr < 1e-2 or not err < 1e-2:
        logger.warning("QWEN4_MOE_ROUTE: %s: routing of %d/%d tokens as the runner's (weights within %.1e), experts "
                       "within %.2e of fused_marlin_moe: not used", prefix, n_same, MAX_M, werr, err)
        return None
    logger.info("QWEN4_MOE_ROUTE: %s: routing of %d/%d tokens as the runner's (weights within %.1e, router logits "
                "%s), experts within %.2e of fused_marlin_moe", prefix, n_same, MAX_M, werr, logits.dtype, err)
    return path
