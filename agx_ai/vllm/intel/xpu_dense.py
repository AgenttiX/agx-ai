# SPDX-License-Identifier: Apache-2.0
"""agx-ai: unquantized fp16/bf16 linear layers for a few rows on Intel GPUs (dense.cl).

oneDNN's GEMV (torch.nn.functional.linear) read unquantized bf16 weights at only ~4.5 GB/s on Meteor Lake's iGPU, which
made e.g. Qwen4-35B-A3B's hyper-connection projections (80 per token, 8.7 MB each) half of the decoding time. vLLM's
unquantized linear layers call unquantized_gemm() on XPU (vllm-intel-qwen4.patch), which uses dense.cl's GEMV for up to
GEMV_MAX_M rows and torch otherwise.
"""

import os

import torch

from . import ocl

ENABLED = os.environ.get("VLLM_XPU_DENSE_GEMV", "1") == "1"
GEMV_MAX_M = 4  # 8 rows: slower than torch (registers)
# Output rows per subgroup, and the work-group size.
GEMV_ROWS = int(os.environ.get("VLLM_XPU_DENSE_GEMV_ROWS", "2"))
GEMV_LWS = int(os.environ.get("VLLM_XPU_DENSE_GEMV_LWS", "64"))


def supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether gemv() can multiply x [..., K] by weight [N, K]."""
    k = x.shape[-1]
    return (
        ENABLED
        and x.device.type == "xpu"
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.dtype == x.dtype
        and weight.dim() == 2
        and weight.shape[1] == k
        and k % 8 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and 0 < x.numel() // k <= GEMV_MAX_M
    )


def gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The product of x [..., K] and weight [N, K] transposed: [..., N] (see supported())."""
    k = x.shape[-1]
    n = weight.shape[0]
    x2 = x.reshape(-1, k)
    if x2.stride(1) != 1 or x2.stride(0) % 8 or x2.data_ptr() % 16:
        x2 = x2.contiguous()
    m = x2.shape[0]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    r = GEMV_ROWS
    k_id = ocl.kernel("dense.cl", "gemv", f"-DMR={1 << (m - 1).bit_length()} -DR={r} {ocl.dtype_opt(x)}")
    gws = (n + r - 1) // r * 16
    gws = (gws + GEMV_LWS - 1) // GEMV_LWS * GEMV_LWS  # uniform work-groups (the kernel skips the rows past N)
    ocl.launch(k_id, [gws], [GEMV_LWS], [weight, x2, x2.stride(0), y, n, m, n, k])
    return y.reshape(*x.shape[:-1], n)


def unquantized_gemm(
    layer: torch.nn.Module, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """The default_unquantized_gemm of vLLM on XPU: dense.cl's GEMV for a few rows, else torch."""
    if supported(x, weight):
        y = gemv(x, weight)
        return y if bias is None else y + bias
    return torch.nn.functional.linear(x, weight, bias)
