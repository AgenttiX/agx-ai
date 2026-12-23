"""The int4 weights of Muse Glimmer times int8 activations with CUDA kernels.

The kernels are in ``vllm-rtx3090-muse-glimmer/kernels/gemm_q4.cu``, which describes the layouts.
"""

from __future__ import annotations

import ctypes
from functools import cache

import torch

from agx_ai.vllm.muse_glimmer import attn_q4

#: The columns per scale and offset
GROUP: int = 256
#: The outputs per tile of the weights
OUT: int = 16


@cache
def library() -> ctypes.CDLL:
    """The compiled kernels."""
    lib = attn_q4.library()
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib.muse_quantize.argtypes = [pointer, pointer, pointer, pointer, integer, integer, pointer]
    lib.muse_gemm.argtypes = [
        pointer, pointer, pointer, pointer, pointer, pointer, pointer, integer, integer, integer, pointer]
    return lib


def pack(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The weights [N, K / 2] of the checkpoint in the kernels' layout, their scales, and the terms of their offsets."""
    n, half = packed.shape
    if n % OUT or 2 * half % GROUP:
        raise ValueError(f"{n} outputs are not a multiple of {OUT}, or {2 * half} inputs not one of {GROUP}")
    groups = 2 * half // GROUP
    w = torch.empty((n // OUT, groups * 128 * OUT), dtype=torch.uint8, device=packed.device)
    # In parts, as the codes take twice the memory of the weights while they are permuted
    step = 512
    for start in range(0, n // OUT, step):
        # The code q - 8 in two's complement is q with its highest bit flipped.
        part = packed[start * OUT:(start + step) * OUT] ^ 0x88
        tiles = part.shape[0] // OUT
        q = torch.stack([part & 0x0F, part >> 4], dim=-1)
        # tile, 8 of 16 outputs, output, group, 64 columns, 32 columns, 16 columns, 4 columns, column
        q = q.reshape(tiles, 2, 8, groups, 4, 2, 2, 4, 4)
        q = q[:, :, :, :, :, :, 0] | (q[:, :, :, :, :, :, 1] << 4)
        w[start:start + step] = q.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(tiles, -1)
    # tile, 8 of 16 outputs, 2 outputs, output, group
    scales = scale.reshape(n // OUT, 2, 4, 2, groups).permute(0, 4, 2, 1, 3).reshape(n // OUT, -1).contiguous()
    shift = torch.zeros((n, -(-groups // 16) * 16), dtype=torch.float16, device=packed.device)
    shift[:, :groups] = 16 * GROUP * scale.float() * (offset.float() + 8)
    return w, scales, shift


def linear(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """``x @ W.T`` for x [tokens, K] in bf16, with x quantized to int8 per token."""
    tokens, k = x.shape
    n = w.shape[0] * OUT
    out = torch.empty((tokens, n), dtype=torch.bfloat16, device=x.device)
    if tokens == 0:
        return out
    lib = library()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    groups = k // GROUP
    rows = -(-tokens // 16) * 16
    q = torch.empty((rows, k), dtype=torch.int8, device=x.device)
    sa = torch.empty((tokens,), dtype=torch.float32, device=x.device)
    asum = torch.empty((rows, groups), dtype=torch.float32, device=x.device)
    error = lib.muse_quantize(x.data_ptr(), q.data_ptr(), sa.data_ptr(), asum.data_ptr(), tokens, groups, stream)
    error = error or lib.muse_gemm(q.data_ptr(), sa.data_ptr(), asum.data_ptr(), w.data_ptr(), scale.data_ptr(),
                                   shift.data_ptr(), out.data_ptr(), tokens, n, groups, stream)
    if error:
        raise RuntimeError(f"the weight kernels failed with the CUDA error {error}")
    return out
