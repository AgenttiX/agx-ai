# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the mixing projections of the hyper-connections for small batches (decode).

For GPUs without the CuTe DSL kernels (sm_80/sm_86).

With 1-16 tokens, cuBLAS takes 5 launches and ~20 us per mix on the RTX 3090 (the down projection 8192 -> 260 with
split-K, its reduction, the SiLU, the up projection 256 -> 8192 and the gate mix), reading the 8.6 MB of BF16 weights
at ~45 % of the memory bandwidth, 80 mixes per forward. Here two launches, ~15.5 us:

1. ``_down_kernel``: the down projection (and injection) in split-K slices with FP32 partial sums; the last split
   of each column block to finish (an atomic counter per block, which it resets for the next call) adds them up in a
   fixed order (deterministic), rounds them to the weight dtype as F.linear does, and writes SiLU(x / HC) rounded as
   hc_silu does, and the injection logits.
2. ``_up_gate_mix_kernel``: the up projection, the gate rounded as F.linear's output, its sigmoid, and the mean of the
   gated streams (as hc_gate_mix).
"""

import torch
from vllm.triton_utils import tl, triton

MAX_M = 16


@triton.jit
def _down_kernel(
    x_ptr, w_ptr, part_ptr, lr_ptr, inj_ptr, count_ptr, M, stride_x, stride_w,
    N: tl.constexpr, K: tl.constexpr, RANK: tl.constexpr, HC: tl.constexpr, SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, STAGES: tl.constexpr,
):
    K_PER_SPLIT: tl.constexpr = K // SPLIT
    pid_n = tl.program_id(0)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    rmask = rows[:, None] < M
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((16, BLOCK_N), tl.float32)
    for kb in tl.range(0, K_PER_SPLIT // BLOCK_K, num_stages=STAGES):
        k = split * K_PER_SPLIT + kb * BLOCK_K + kk
        w = tl.load(w_ptr + cols[:, None] * stride_w + k[None, :], cols[:, None] < N, other=0.0)
        x = tl.load(x_ptr + rows[:, None] * stride_x + k[None, :], rmask, other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(part_ptr + (split * 16 + rows[:, None]) * N + cols[None, :], acc, rmask & (cols[None, :] < N))
    # The last split of each column block adds up its partials.
    done = tl.atomic_add(count_ptr + pid_n, 1, sem="acq_rel")
    if done == SPLIT - 1:
        cmask = rmask & (cols[None, :] < N)
        s = tl.zeros((16, BLOCK_N), tl.float32)
        for i in tl.static_range(SPLIT):
            s += tl.load(part_ptr + (i * 16 + rows[:, None]) * N + cols[None, :], cmask, other=0.0,
                         cache_modifier=".cg")
        dt = lr_ptr.dtype.element_ty
        s = s.to(dt).to(tl.float32)
        y = s / HC
        y = y * tl.sigmoid(y)
        tl.store(lr_ptr + rows[:, None] * RANK + cols[None, :], y.to(dt), rmask & (cols[None, :] < RANK))
        ic = cols - RANK
        tl.store(inj_ptr + rows[:, None] * HC + ic[None, :], s.to(dt),
                 rmask & (ic[None, :] >= 0) & (ic[None, :] < HC))
        tl.atomic_xchg(count_ptr + pid_n, 0)


@triton.jit
def _up_gate_mix_kernel(
    lr_ptr, wu_ptr, xn_ptr, out_ptr, M, stride_wu, stride_xn,
    RANK: tl.constexpr, HIDDEN: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Four HC streams (checked by the caller).
    HC: tl.constexpr = 4
    pid = tl.program_id(0)
    rows = tl.arange(0, 16)
    rmask = rows[:, None] < M
    dt = wu_ptr.dtype.element_ty
    h = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    a0 = tl.zeros((16, BLOCK_H), tl.float32)
    a1 = tl.zeros((16, BLOCK_H), tl.float32)
    a2 = tl.zeros((16, BLOCK_H), tl.float32)
    a3 = tl.zeros((16, BLOCK_H), tl.float32)
    for kb in tl.static_range(RANK // BLOCK_K):
        kc = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        lr = tl.load(lr_ptr + rows[:, None] * RANK + kc[None, :], rmask, other=0.0)
        w0 = tl.load(wu_ptr + (0 * HIDDEN + h)[:, None] * stride_wu + kc[None, :])
        w1 = tl.load(wu_ptr + (1 * HIDDEN + h)[:, None] * stride_wu + kc[None, :])
        w2 = tl.load(wu_ptr + (2 * HIDDEN + h)[:, None] * stride_wu + kc[None, :])
        w3 = tl.load(wu_ptr + (3 * HIDDEN + h)[:, None] * stride_wu + kc[None, :])
        a0 = tl.dot(lr, tl.trans(w0), a0)
        a1 = tl.dot(lr, tl.trans(w1), a1)
        a2 = tl.dot(lr, tl.trans(w2), a2)
        a3 = tl.dot(lr, tl.trans(w3), a3)
    xo = xn_ptr + rows[:, None] * stride_xn + h[None, :]
    mixed = tl.sigmoid(a0.to(dt).to(tl.float32)) * tl.load(xo, rmask, other=0.0).to(tl.float32)
    mixed += tl.sigmoid(a1.to(dt).to(tl.float32)) * tl.load(xo + HIDDEN, rmask, other=0.0).to(tl.float32)
    mixed += tl.sigmoid(a2.to(dt).to(tl.float32)) * tl.load(xo + 2 * HIDDEN, rmask, other=0.0).to(tl.float32)
    mixed += tl.sigmoid(a3.to(dt).to(tl.float32)) * tl.load(xo + 3 * HIDDEN, rmask, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows[:, None] * HIDDEN + h[None, :], mixed / HC, rmask)


_counters: dict[torch.device, torch.Tensor] = {}


def hc_small_m_init() -> None:
    """Allocate the counters of the current device, outside CUDA graph capture.

    The last program of each column block resets its counter to zero.
    """
    dev = torch.device("cuda", torch.cuda.current_device())
    if dev not in _counters:
        _counters[dev] = torch.zeros(64, dtype=torch.int32, device=dev)


def hc_mix_small_m(
    xn: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, rank: int, hc_count: int,
    split: int = 8, block_n: int = 16, block_k: int = 64, stages: int = 4, num_warps_down: int = 2,
    block_h: int = 32, block_k_up: int = 256, num_warps_up: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The block input and the injection of a mix for up to 16 tokens.

    ``xn`` [M <= 16, HC * H] with ``w_down`` [rank + HC + padding, HC * H] and ``w_up`` [HC * H, rank].
    """
    m, k = xn.shape
    assert hc_count == 4
    assert m <= MAX_M
    assert xn.stride(1) == 1
    n_down = w_down.shape[0]
    assert triton.cdiv(n_down, block_n) <= 64
    hidden = k // hc_count
    dev = xn.device
    count = _counters[dev]
    part = torch.empty((split, 16, n_down), dtype=torch.float32, device=dev)
    lowrank = torch.empty((m, rank), dtype=xn.dtype, device=dev)
    inj = torch.empty((m, hc_count), dtype=xn.dtype, device=dev)
    _down_kernel[(triton.cdiv(n_down, block_n), split)](
        xn, w_down, part, lowrank, inj, count, m, xn.stride(0), w_down.stride(0),
        N=n_down, K=k, RANK=rank, HC=hc_count, SPLIT=split, BLOCK_N=block_n, BLOCK_K=block_k, STAGES=stages,
        num_warps=num_warps_down,
    )
    out = xn.new_empty((m, hidden))
    _up_gate_mix_kernel[(hidden // block_h,)](
        lowrank, w_up, xn, out, m, w_up.stride(0), xn.stride(0),
        RANK=rank, HIDDEN=hidden, BLOCK_H=block_h, BLOCK_K=block_k_up, num_warps=num_warps_up,
    )
    return out, inj
