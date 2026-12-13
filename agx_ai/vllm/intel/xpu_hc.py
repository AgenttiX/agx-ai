# SPDX-License-Identifier: Apache-2.0
"""agx-ai: Qwen4-35B-A3B's hyper-connection projections fused with their elementwise ops (dense.cl).

Each of the 80 hyper-connections per token (GatedResidual in models/qwen4_exp/xpu/hyperconnection.py) ran five kernels
in decoding: the input norm, the down projection (with the injection logits), hc_silu, the up projection and
hc_gate_mix. Decoding on Meteor Lake's iGPU is limited by the host's time per kernel (Triton's launches cost the most),
so the down projection here applies hc_silu to its low-rank outputs, and the up projection mixes the streams with
the gates itself: three kernels instead of five, and no gate tensor (for up to xpu_dense.GEMV_MAX_M rows).
(The combine with the input norm stays Triton's hc_combine_norm: an OpenCL C version of it, exact in every call, made
the engine crash in 2 of 2 benchmarks together with these two kernels; vllm-l14/README.md.)
"""

import os

import torch

from . import ocl, xpu_dense

ENABLED = os.environ.get("VLLM_XPU_HC_FUSED", "1") == "1"
# Gate outputs per subgroup of the up projection (a work-group has one subgroup per stream).
UP_ROWS = int(os.environ.get("VLLM_XPU_HC_UP_ROWS", "2"))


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
