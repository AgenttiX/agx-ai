# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tech2wild (the GEMM kernels, the activation quantization and the weight layout, from
# overlay/glimmer_q4/kernels.py of https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090, commit 8c15c4d).
# Changed for agx-ai: without the parts for tests and for several GPUs, with types, and with the embedding kernel.
"""Triton kernels for ``fractional_q4``, the int4 format of Meta's Muse Glimmer 1.5 checkpoints.

The checkpoint: ``W = (q + offset) * scale`` with codes q of 4 bits (the low nibble is the even column) and one fp16
scale and one *fractional* fp16 offset per row and 256 columns.

The layout of the kernels, a permutation of the same bits: in each chunk of 128 columns, byte j has column j in its low
and column 64 + j in its high nibble, so that a kernel reads 64 bytes per row and two runs of 64 activations.
Scales and offsets are transposed to [K / 256, N].

- A8, as the model was trained: the activations are quantized per token to int8, their products with the 4-bit codes are
  summed as integers per 256 columns on the int8 tensor cores (exactly), and scaled in fp32:
  ``y = sa * sum_g s_g * (sum_k a_k q_k + offset_g * sum_k a_k)``.
- A16, as the drafter was trained: the weights are dequantized in the kernel and multiplied in bf16.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

#: The columns per scale and offset
GROUP: int = 256
#: The bytes of a row in a chunk of 128 columns
CHUNK: int = 64


@triton.jit
def _deq_bf16(nib, offset, scale):
    """Dequantize codes [BN, 64] with the offsets and scales [BN] of their rows, rounded once to bf16."""
    w = (nib.to(tl.float32) + offset[:, None]) * scale[:, None]
    return w.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _i32_to_f32(v):
    """Convert integers below 2^22 exactly: the bits of 1.5 * 2^23 plus v, minus 1.5 * 2^23."""
    return (v + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0


@triton.jit
def _gemm_a16_kernel(
    a_ptr, qw_ptr, ws_ptr, wo_ptr, c_ptr,
    M, N, K,
    stride_am, stride_qn, stride_sg, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    first_pid_m = (pid // num_pid_in_group) * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_j = tl.arange(0, 64)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_j[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + offs_j[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for c in range(K // 128):
        g = c // 2
        s = tl.load(ws_ptr + offs_n + g * stride_sg, mask=mask_n, other=0.0).to(tl.float32)
        o = tl.load(wo_ptr + offs_n + g * stride_sg, mask=mask_n, other=0.0).to(tl.float32)
        p = tl.load(q_ptrs, mask=mask_n[:, None], other=0)
        a_lo = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        a_hi = tl.load(a_ptrs + 64, mask=mask_m[:, None], other=0.0)
        acc = tl.dot(a_lo, tl.trans(_deq_bf16(p & 0xF, o, s)), acc)
        acc = tl.dot(a_hi, tl.trans(_deq_bf16(p >> 4, o, s)), acc)
        a_ptrs += 128
        q_ptrs += 64
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _gemm_a8_kernel(
    a_ptr, sa_ptr, asum_ptr, qw_ptr, ws_ptr, wo_ptr, c_ptr,
    M, N, K,
    stride_am, stride_asum, stride_qn, stride_sg, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    first_pid_m = (pid // num_pid_in_group) * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_j = tl.arange(0, 64)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_j[None, :]
    q_ptrs = qw_ptr + offs_n[:, None] * stride_qn + offs_j[None, :]
    s_ptrs = ws_ptr + offs_n
    o_ptrs = wo_ptr + offs_n
    asum_ptrs = asum_ptr + offs_m * stride_asum
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _g in range(K // 256):
        s = tl.load(s_ptrs, mask=mask_n, other=0.0).to(tl.float32)
        o = tl.load(o_ptrs, mask=mask_n, other=0.0).to(tl.float32)
        # One chunk of 128 columns after the other, for fewer live registers
        p0 = tl.load(q_ptrs, mask=mask_n[:, None], other=0)
        a0 = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        d = tl.dot(a0, tl.trans((p0 & 0xF).to(tl.int8)), out_dtype=tl.int32)
        a1 = tl.load(a_ptrs + 64, mask=mask_m[:, None], other=0)
        d = tl.dot(a1, tl.trans((p0 >> 4).to(tl.int8)), d, out_dtype=tl.int32)
        p1 = tl.load(q_ptrs + 64, mask=mask_n[:, None], other=0)
        a2 = tl.load(a_ptrs + 128, mask=mask_m[:, None], other=0)
        d = tl.dot(a2, tl.trans((p1 & 0xF).to(tl.int8)), d, out_dtype=tl.int32)
        a3 = tl.load(a_ptrs + 192, mask=mask_m[:, None], other=0)
        d = tl.dot(a3, tl.trans((p1 >> 4).to(tl.int8)), d, out_dtype=tl.int32)
        asum = tl.load(asum_ptrs, mask=mask_m, other=0)
        acc += (_i32_to_f32(d) + _i32_to_f32(asum)[:, None] * o[None, :]) * s[None, :]
        asum_ptrs += 1
        a_ptrs += 256
        q_ptrs += 128
        s_ptrs += stride_sg
        o_ptrs += stride_sg
    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0)
    tl.store(
        c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :],
        (acc * sa[:, None]).to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _act_quant_kernel(
    x_ptr, q_ptr, s_ptr, asum_ptr,
    K, stride_xm, stride_qm, stride_asum,
    BLOCK: tl.constexpr, NUM_G: tl.constexpr,
):
    """Quantize a token: scale = fp16(max(amax / 127, 2^-24)), q = round(x / scale), and the sums of q per group."""
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    amax = tl.full([], 0.0, tl.float32)
    for k0 in range(0, K, BLOCK):
        x = tl.load(x_ptr + m * stride_xm + k0 + offs, mask=(k0 + offs) < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    sc = tl.maximum(tl.math.div_rn(amax, 127.0), 5.960464477539063e-08)
    sc = sc.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
    tl.store(s_ptr + m, sc)
    offs_g = tl.arange(0, NUM_G)
    for k0 in range(0, K, BLOCK):
        mask = (k0 + offs) < K
        x = tl.load(x_ptr + m * stride_xm + k0 + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.minimum(tl.maximum(tl.math.div_rn(x, sc), -127.0), 127.0)
        q = ((v + 12582912.0) - 12582912.0).to(tl.int8)
        tl.store(q_ptr + m * stride_qm + k0 + offs, q, mask=mask)
        asum = tl.sum(tl.reshape(q.to(tl.int32), (NUM_G, 256)), axis=1)
        g = (k0 // 256) + offs_g
        tl.store(asum_ptr + m * stride_asum + g, asum, mask=g < K // 256)


@triton.jit
def _embedding_kernel(
    ids_ptr, qw_ptr, ws_ptr, wo_ptr, out_ptr,
    H, stride_q, stride_s, stride_o,
    BLOCK: tl.constexpr,
):
    """Dequantize the rows of the tokens from the checkpoint's layout, also from RAM: one program per 256 values."""
    m = tl.program_id(0)
    g = tl.program_id(1)
    row = tl.load(ids_ptr + m)
    s = tl.load(ws_ptr + row * stride_s + g).to(tl.float32)
    o = tl.load(wo_ptr + row * stride_s + g).to(tl.float32)
    offs = tl.arange(0, BLOCK)
    p = tl.load(qw_ptr + row * stride_q + g * BLOCK + offs)
    even = ((p & 0xF).to(tl.float32) + o) * s
    odd = ((p >> 4).to(tl.float32) + o) * s
    out = out_ptr + m * stride_o + g * 2 * BLOCK + 2 * offs
    tl.store(out, even.to(tl.bfloat16, fp_downcast_rounding="rtne"))
    tl.store(out + 1, odd.to(tl.bfloat16, fp_downcast_rounding="rtne"))


def repack(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Permute the codes, scales and offsets of the checkpoint to the layout of the kernels."""
    n, half = packed.shape
    k = 2 * half
    if k % GROUP:
        raise ValueError(f"{k} columns are not a multiple of {GROUP}")
    q = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(n, k // 128, 2, CHUNK)
    qw = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).reshape(n, half).contiguous()
    return qw, scale.t().contiguous(), offset.t().contiguous()


def dequantize(packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The weights in bf16 by Meta's formula, from the layout of the checkpoint."""
    n, half = packed.shape
    q = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(n, -1, GROUP)
    w = (q.float() + offset.float()[..., None]) * scale.float()[..., None]
    return w.reshape(n, 2 * half).to(torch.bfloat16)


def tile(m: int, n: int) -> tuple[int, int, int, int]:
    """The rows and columns of a tile, the warps and the stages for m tokens and n outputs."""
    if m <= 32:
        return 16, 64 if n >= 8192 else 32, 4, 3
    if m <= 64:
        return 32, 64, 4, 3
    if m <= 128:
        return 64, 64, 4, 3
    return 128, 64, 4, 3


def gemm_a16(x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    """``x @ W.T`` with bf16 activations."""
    m, k = x.shape
    n = qw.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    bm, bn, warps, stages = tile(m, n)
    kernel: Any = _gemm_a16_kernel
    kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        x, qw, ws, wo, out, m, n, k, x.stride(0), qw.stride(0), ws.stride(0), out.stride(0),
        BM=bm, BN=bn, GROUP_M=8, num_warps=warps, num_stages=stages,
    )
    return out


def act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize each token to int8. Returns the integers, the scales and the sums per 256 columns."""
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty((m,), dtype=torch.float32, device=x.device)
    asum = torch.empty((m, k // GROUP), dtype=torch.int32, device=x.device)
    if m:
        block = 2048
        kernel: Any = _act_quant_kernel
        kernel[(m,)](
            x, q, s, asum, k, x.stride(0), q.stride(0), asum.stride(0),
            BLOCK=block, NUM_G=block // GROUP, num_warps=8,
        )
    return q, s, asum


def gemm_a8(x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    """``x @ W.T`` with activations quantized to int8 per token."""
    m, k = x.shape
    n = qw.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    xq, sa, asum = act_quant(x)
    bm, bn, warps, stages = tile(m, n)
    kernel: Any = _gemm_a8_kernel
    kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        xq, sa, asum, qw, ws, wo, out, m, n, k,
        xq.stride(0), asum.stride(0), qw.stride(0), ws.stride(0), out.stride(0),
        BM=bm, BN=bn, GROUP_M=8, num_warps=warps, num_stages=stages,
    )
    return out


def embedding(ids: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The rows of the tokens in bf16. The table can be in pinned RAM, which the GPU then reads over PCIe."""
    m = ids.shape[0]
    h = 2 * packed.shape[1]
    out = torch.empty((m, h), dtype=torch.bfloat16, device=ids.device)
    if m:
        kernel: Any = _embedding_kernel
        kernel[(m, h // GROUP)](
            ids, packed, scale, offset, out, h, packed.stride(0), scale.stride(0), out.stride(0),
            BLOCK=GROUP // 2, num_warps=4,
        )
    return out
