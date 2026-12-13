# SPDX-License-Identifier: Apache-2.0
"""agx-ai: Qwen4-35B-A3B's hyper-connection projections fused with their elementwise ops (dense.cl).

Each of the 80 hyper-connections per token (GatedResidual in models/qwen4_exp/xpu/hyperconnection.py) ran five kernels
in decoding: the input norm, the down projection (with the injection logits), hc_silu, the up projection and
hc_gate_mix. Decoding on Meteor Lake's iGPU is limited by the host's time per kernel (Triton's launches cost the most),
so the down projection here applies hc_silu to its low-rank outputs, and the up projection mixes the streams with
the gates itself: three kernels instead of five, and no gate tensor (for up to xpu_dense.GEMV_MAX_M rows).
combine_norm() is hc_combine_norm (the combine with the next input norm) in OpenCL C (hc.cl): 80 Triton launches less
per step, 1-3 % faster in RAM, but off by default (VLLM_XPU_HC_COMBINE_OCL=1): together with these two kernels, it
crashed the engine in 2 of 2 benchmarks on a busy, hot laptop, and ran 3 of 3 without a crash on the idle laptop; the
cause is not known (vllm-l14/README.md).
"""

import os
from typing import Any

import torch

from . import ocl, xpu_dense

ENABLED = os.environ.get("VLLM_XPU_HC_FUSED", "1") == "1"
# Gate outputs per subgroup of the up projection (a work-group has one subgroup per stream).
UP_ROWS = int(os.environ.get("VLLM_XPU_HC_UP_ROWS", "2"))
# hc_combine_norm in OpenCL C (hc.cl) instead of Triton: off by default, see combine_norm().
COMBINE = os.environ.get("VLLM_XPU_HC_COMBINE_OCL", "0") == "1"


def supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether x [M, K] can be multiplied by weight [N, K] here."""
    return ENABLED and x.dim() == 2 and xpu_dense.supported(x, weight)


def down_silu(
    xn: torch.Tensor, weight: torch.Tensor, lowrank: int, hc_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """hc_silu(xn W[:lowrank]^T, hc_count) and the raw rest of xn W^T (the injection logits and the padding).

    Both are column slices of one [M, N] tensor (row stride N).
    """
    y = xpu_dense.gemv(xn, weight, f"-DSILU_N={lowrank} -DHC_COUNT={hc_count}")
    return y[:, :lowrank], y[:, lowrank:]


def up_gate_mix(lowrank: torch.Tensor, weight: torch.Tensor, xn: torch.Tensor, hc_count: int) -> torch.Tensor:
    """hc_gate_mix(xn, lowrank W^T, hc_count): [M, D / hc_count] for weight [D, K] and xn [M, D]."""
    m, k = lowrank.shape
    d = weight.shape[0]
    hd = d // hc_count
    if lowrank.stride(1) != 1 or lowrank.stride(0) % 8 or lowrank.data_ptr() % 16:
        lowrank = lowrank.contiguous()
    if xn.stride(1) != 1:
        xn = xn.contiguous()
    y = torch.empty((m, hd), dtype=xn.dtype, device=xn.device)
    r = UP_ROWS
    k_id = ocl.kernel(
        "dense.cl",
        "gemv_gate_mix",
        f"-DMR={1 << (m - 1).bit_length()} -DR={r} -DHC_COUNT={hc_count} {ocl.dtype_opt(xn)}",
    )
    groups = (hd + r - 1) // r
    ocl.launch(
        k_id,
        [groups * hc_count * 16],
        [hc_count * 16],
        [weight, lowrank, lowrank.stride(0), xn, xn.stride(0), y, y.stride(0), m, hd, k],
    )
    return y


def _aligned(t: torch.Tensor | None, dtype: torch.dtype) -> bool:
    """Whether t (if any) has dtype, unit inner stride and 16-byte aligned rows."""
    return t is None or (
        t.dtype == dtype and t.stride(-1) == 1 and (t.dim() == 1 or t.stride(0) % 8 == 0) and t.data_ptr() % 16 == 0
    )


def combine_norm(
    residual: torch.Tensor,
    block_output: Any,
    injection: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """hc_combine_norm() of models/qwen4_exp/xpu/ops/hc.py in one OpenCL C kernel (hc.cl): (out, y) like residual.

    block_output: [N, D], or a GatedSharedMoEOutput (routed + sigmoid(shared_gate) * shared). None if unsupported.
    """
    if not (ENABLED and COMBINE) or residual.dim() != 2 or residual.shape[0] == 0 or residual.device.type != "xpu":
        return None
    shared = gate = None
    block = block_output
    if not isinstance(block_output, torch.Tensor):
        block, shared, gate = block_output.routed, block_output.shared, block_output.shared_gate
    n, dim = residual.shape
    d = dim // hc_count
    dt = residual.dtype
    if not (
        dt in (torch.float16, torch.bfloat16)
        and d % 128 == 0
        and d // 8 <= 1024
        and block.shape == (n, d)
        and all(_aligned(t, dt) for t in (residual, block, shared))
        and weight.dtype == dt
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and weight.numel() in (d, dim)
        and (gate is None or (gate.dtype == dt and gate.is_contiguous()))
        and (injection is None or (injection.dtype == dt and injection.stride(1) == 1))
    ):
        return None
    out = torch.empty_like(residual)
    y = torch.empty_like(residual)
    opts = f"-DHC_COUNT={hc_count} {ocl.dtype_opt(residual)}"
    if shared is not None:
        opts += " -DSHARED"
    if injection is not None:
        opts += " -DINJ"
    if weight.numel() == d:
        opts += " -DW_SHARED"
    ocl.launch(
        ocl.kernel("hc.cl", "hc_combine_norm", opts),
        [n * hc_count * (d // 8)],
        [d // 8],
        [
            block,
            block.stride(0),
            residual,
            residual.stride(0),
            injection,
            injection.stride(0) if injection is not None else 0,
            shared,
            shared.stride(0) if shared is not None else 0,
            gate,
            weight,
            out,
            out.stride(0),
            y,
            y.stride(0),
            d,
            float(eps),
        ],
    )
    return out, y
