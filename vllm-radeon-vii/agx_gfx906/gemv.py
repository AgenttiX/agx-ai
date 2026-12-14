# SPDX-License-Identifier: Apache-2.0
"""agx-ai: linear layers for 1-5 tokens on gfx906 (gemv.hip): int4 weights in exllama's layout, int8, and FP16 weights.

A decode step with an MTP drafter runs every linear layer for a few tokens. exllama's kernel for that took ~44 us per
layer for 3 tokens, whether the layer had 3 or 13 MB: too few workgroups, each reading its part of the weights one
row after the other. Here, K is split into segments, so that ~500 waves read at the same time, and the last segment
of each block of 64 columns adds up the partial sums (an atomic counter that it resets, for CUDA graphs).
VLLM_GFX906_GEMV4=0 turns the kernels off.

Symmetric int8 weights (w8_linear) stay in GPTQ's layout, [K / 4, N] int32. For up to 5 tokens, gemv8_kernel sums
in FP32 (exllama's 8-bit kernel sums in FP16, which overflowed); for more, dequant8_kernel writes the FP16 matrix in
one pass for torch.matmul (FP32 sums). VLLM_GFX906_GEMV4=0 dequantizes them in PyTorch instead.
"""

import ctypes
import functools
import os
from pathlib import Path

import torch
from vllm.utils.torch_utils import direct_register_custom_op  # pyrefly: ignore[missing-import]

from vllm import _custom_ops as ops  # pyrefly: ignore[missing-module-attribute]

ENABLED: bool = os.environ.get("VLLM_GFX906_GEMV4", "1") != "0"
MAX_TOKENS = 5
GROUP = 32
WAVES = 512
MAX_SEGMENTS = 16
_P, _L, _I = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int


class _Args(ctypes.Structure):
    """GArgs of gemv.hip."""

    _fields_ = [("x", _P), ("x_st", _L), ("w", _P), ("s", _P), ("out", _P), ("o_st", _L), ("part", _P), ("cnt", _P),
                ("K", _I), ("N", _I), ("M", _I), ("S", _I), ("GS", _I)]


@functools.cache
def _lib() -> ctypes.CDLL:
    """The compiled kernels. Not named gemv.so, which Python would import instead of this module."""
    return ctypes.CDLL(str(Path(__file__).resolve().parent / "libagx_gemv.so"))


@functools.cache
def init(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The buffers of the partial sums and the counters, to be allocated before graphs are captured.

    All layers share them, as the launches of one stream run one after the other. A launch with several segments has at
    most 1.5 x WAVES waves with 64 sums per token.
    """
    with torch.inference_mode(mode=False):
        return (torch.zeros(2 * WAVES * MAX_TOKENS * 64, device=device, dtype=torch.float32),
                torch.zeros(2 * WAVES, device=device, dtype=torch.int32))


def segments_of(k: int, n: int) -> int:
    """The number of K segments, for ~WAVES waves of 64 columns and one segment each."""
    return max(1, min(MAX_SEGMENTS, round(WAVES / (n // 64)), k // GROUP))


def _launch(
    kernel: str, x: torch.Tensor, w: torch.Tensor, s: torch.Tensor | None, k: int, n: int, segments: int,
    group: int = GROUP,
) -> torch.Tensor:
    """Launch a kernel of gemv.hip for x [M, K] and return its output [M, N]."""
    partial, counters = init(w.device)
    x = x.contiguous()
    out = torch.empty((x.shape[0], n), dtype=torch.float16, device=x.device)
    args = _Args(x.data_ptr(), x.shape[1], w.data_ptr(), None if s is None else s.data_ptr(), out.data_ptr(), n,
                 partial.data_ptr(), counters.data_ptr(), k, n, x.shape[0], segments, group)
    error = getattr(_lib(), kernel)(ctypes.byref(args), _P(torch.cuda.current_stream().cuda_stream))
    if error:
        raise RuntimeError(f"agx_gfx906: HIP error {error} in {kernel}")
    return out


def _gptq_linear_impl(
    x: torch.Tensor, w: torch.Tensor, zeros: torch.Tensor, scales: torch.Tensor, step: int
) -> torch.Tensor:
    """Multiply x [M, K] by symmetric int4 weights, with exllama's kernel for more than MAX_TOKENS tokens.

    With step > 0, exllama computes the matrix in chunks of that many columns, as its scratch buffer (K x N in FP16)
    would otherwise be too large.
    """
    m, k = x.shape
    n = w.shape[1]
    if ENABLED and m <= MAX_TOKENS and n % 64 == 0 and scales.shape[0] * GROUP == k and x.dtype == torch.float16:
        return _launch("agx_gemv4", x, w, scales, k, n, segments_of(k, n))
    if not step:
        return ops.gptq_gemm(x, w, zeros, scales, True, True, 4)
    return torch.cat([
        ops.gptq_gemm(x, w[:, a:a + step].contiguous(), zeros[:, a // 8:(a + step) // 8].contiguous(),
                      scales[:, a:a + step].contiguous(), True, True, 4)
        for a in range(0, n, step)], dim=1)


def _gptq_linear_fake(
    x: torch.Tensor, w: torch.Tensor, zeros: torch.Tensor, scales: torch.Tensor, step: int
) -> torch.Tensor:
    """The shape of the output, for torch.compile."""
    return x.new_empty((x.shape[0], w.shape[1]))


direct_register_custom_op(op_name="agx_gptq_linear", op_func=_gptq_linear_impl, fake_impl=_gptq_linear_fake)


def gptq_linear(
    x: torch.Tensor, w: torch.Tensor, zeros: torch.Tensor, scales: torch.Tensor, step: int
) -> torch.Tensor:
    """Call the custom op, which chooses the kernel at run time (torch.compile traces it for any number of tokens)."""
    return torch.ops.vllm.agx_gptq_linear(x, w, zeros, scales, step)


def dequant8(w: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The FP16 matrix [K, N] of symmetric int8 weights w [K / 4, N] (int32) with the scales [K / group, N]."""
    k, n = w.shape[0] * 4, w.shape[1]
    group = k // scales.shape[0]
    if ENABLED and scales.dtype == torch.float16 and group % GROUP == 0:
        out = torch.empty((k, n), dtype=torch.float16, device=w.device)
        args = _Args(None, 0, w.data_ptr(), scales.data_ptr(), out.data_ptr(), n, None, None, k, n, 0, 1, group)
        error = _lib().agx_dequant8(ctypes.byref(args), _P(torch.cuda.current_stream().cuda_stream))
        if error:
            raise RuntimeError(f"agx_gfx906: HIP error {error} in agx_dequant8")
        return out
    q = w.view(torch.uint8).view(k // 4, n, 4).transpose(1, 2).reshape(k // group, group, n).to(scales.dtype)
    return q.sub_(128).mul_(scales.unsqueeze(1)).view(k, n)


def _w8_linear_impl(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Multiply x [M, K] by symmetric int8 weights w [K / 4, N] (int32, GPTQ's layout) with FP32 sums."""
    m, k = x.shape
    n = w.shape[1]
    group = k // scales.shape[0]
    if (ENABLED and m <= MAX_TOKENS and n % 64 == 0 and k % GROUP == 0 and group % GROUP == 0
            and x.dtype == scales.dtype == torch.float16):
        return _launch("agx_gemv8", x, w, scales, k, n, segments_of(k, n), group)
    wd = dequant8(w, scales)
    return torch.matmul(x.to(wd.dtype), wd)


def _w8_linear_fake(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The shape of the output, for torch.compile."""
    return x.new_empty((x.shape[0], w.shape[1]), dtype=scales.dtype)


direct_register_custom_op(op_name="agx_w8_linear", op_func=_w8_linear_impl, fake_impl=_w8_linear_fake)


def w8_linear(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Call the custom op, which chooses the kernel at run time."""
    return torch.ops.vllm.agx_w8_linear(x, w, scales)


def fp16_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Multiply x [M, K] by a small FP16 matrix [N, K] (Gemma 4's router: 128 x 2816), or None if not supported."""
    n, k = weight.shape
    if not (ENABLED and x.dim() == 2 and x.shape[0] <= MAX_TOKENS and n <= 256 and k >= 1024 and k % 128 == 0
            and x.dtype == weight.dtype == torch.float16 and weight.is_contiguous()):
        return None
    return _launch("agx_gemvh", x, weight, None, k, n, 1)
