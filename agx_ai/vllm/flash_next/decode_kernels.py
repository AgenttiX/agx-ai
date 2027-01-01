# ruff: noqa: PLC0415, SLF001  (the image's modules imported at call time; the runtime's own workspace and hooks)
# SPDX-License-Identifier: Apache-2.0
"""agx-ai: fewer launches between the CPU expert requests of a decode step (QWEN38_DECODE_KERNELS, default 1).

Copied by vllm-rtx3090-flash-next/Dockerfile to vllm/models/qwen3_8_flash_next/nvidia/agx_decode_kernels.py. In a
decode step, the RTX 3090 computes each layer's part up to the request of its cold experts to the CPU (~200 us per
layer), and the CPU computes them after it (~500 us), so the GPU's part is on the critical path. Its large kernels
read their weights near the memory bandwidth, but ~25 small launches of 1-3 us each add up. Here, for 1-16 tokens:

- ``project_rows_``: the removal of the refusal direction (abliteration.py, QWEN38_ABLITERATION) in one launch
  instead of four (the dot product, its reduction, the rank-1 update and a copy): x - round(x . r) r, rounded as
  ``addr_`` rounds it.
- ``hc_mix``: the mix of a hyper-connection (hyperconnection.py) in two launches instead of five (the down
  projection with the injection logits and its split-K reduction, the SiLU, the up projection and the gate mix): the
  down projection in split-K slices with FP32 partial sums, which the last slice of each column block adds up in a
  fixed order (an atomic counter that it resets, so that CUDA graphs replay it), rounded to BF16 as the linear layer
  rounds it; then the up projection, the gate rounded as its output, and the gated mean of the 4 streams. Ported from
  ../patches/qwen4_exp/ops/hc_small_m.py.

See vllm-rtx3090-flash-next/README.md (Decode kernels).
"""

from collections.abc import Callable
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("QWEN38_DECODE_KERNELS", "1") != "0"
MAX_M = 16


@triton.jit
def _project_kernel(x_ptr, r_ptr, stride_x, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    dt = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + row * stride_x + offs, mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + offs, mask, other=0.0).to(tl.float32)
    # x @ r returns BF16, then addr_ computes x - d * r in FP32 and rounds it
    d = tl.sum(x * r).to(dt).to(tl.float32)
    tl.store(x_ptr + row * stride_x + offs, (x - d * r).to(dt), mask)


def project_rows_(x: torch.Tensor, r: torch.Tensor) -> bool:
    """In place: x -= (x @ r) r for the rows of a 2-D CUDA tensor with up to MAX_M rows. False if not applicable."""
    if not (ENABLED and x.is_cuda and x.dim() == 2 and x.shape[0] <= MAX_M and x.stride(1) == 1
            and r.is_contiguous() and r.dtype == x.dtype and r.numel() == x.shape[1]):
        return False
    if x.shape[0]:
        _project_kernel[(x.shape[0],)](x, r, x.stride(0), N=x.shape[1],
                                       BLOCK=triton.next_power_of_2(x.shape[1]),  # pyrefly: ignore[bad-argument-type]
                                       num_warps=4)  # pyrefly: ignore[unexpected-keyword]
    return True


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
    # The last split of each column block adds up the partials in a fixed order.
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
    HC: tl.constexpr = 4  # pyrefly: ignore[bad-assignment]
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


SPLIT = 8  # the down projection's split-K slices
MAX_N_DOWN = 1024  # 64 column blocks of 16
_counters: dict[torch.device, torch.Tensor] = {}
_parts: dict[torch.device, torch.Tensor] = {}


def init(device: torch.device) -> None:
    """Allocate the counters and partial sums of a device outside CUDA graph capture.

    The last program of each column block resets its counter to zero.
    """
    if device not in _counters:
        _counters[device] = torch.zeros(MAX_N_DOWN // 16, dtype=torch.int32, device=device)
        _parts[device] = torch.empty(SPLIT * 16 * MAX_N_DOWN, dtype=torch.float32, device=device)


def hc_mix_supported(xn: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, rank: int, hc_count: int) -> bool:
    """Whether ``hc_mix`` computes this mix (1-16 BF16 rows of 4 streams, after ``init``)."""
    k = xn.shape[-1]
    return (ENABLED and xn.is_cuda and xn.dim() == 2 and xn.shape[0] <= MAX_M and xn.stride(1) == 1
            and hc_count == 4 and xn.device in _counters and xn.dtype == torch.bfloat16
            and w_down.dtype == xn.dtype and w_up.dtype == xn.dtype and w_down.is_contiguous()
            and w_up.is_contiguous() and w_down.shape[1] == k and w_up.shape == (k, rank)
            and rank % 64 == 0 and k % (SPLIT * 64) == 0 and (k // hc_count) % 4 == 0
            and w_down.shape[0] <= MAX_N_DOWN and w_down.shape[0] >= rank + hc_count)


def hc_mix(xn: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, rank: int,
           hc_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (block_input, injection logits) of a mix of the normed streams.

    ``xn`` [M <= 16, HC * H], ``w_down`` [rank + HC + padding, HC * H], ``w_up`` [HC * H, rank]; check
    ``hc_mix_supported`` first.
    """
    split, block_n, block_k, stages, warps_down = SPLIT, 16, 64, 4, 2
    block_h, block_k_up, warps_up = 4, 64, 1
    m, k = xn.shape
    n_down = w_down.shape[0]
    hidden = k // hc_count
    dev = xn.device
    part = _parts[dev]
    lowrank = torch.empty((m, rank), dtype=xn.dtype, device=dev)
    inj = torch.empty((m, hc_count), dtype=xn.dtype, device=dev)
    _down_kernel[(triton.cdiv(n_down, block_n), split)](
        xn, w_down, part, lowrank, inj, _counters[dev], m, xn.stride(0), w_down.stride(0),
        N=n_down, K=k, RANK=rank, HC=hc_count, SPLIT=split, BLOCK_N=block_n, BLOCK_K=block_k, STAGES=stages,  # pyrefly: ignore[bad-argument-type]
        num_warps=warps_down,  # pyrefly: ignore[unexpected-keyword]
    )
    out = xn.new_empty((m, hidden))
    _up_gate_mix_kernel[(hidden // block_h,)](
        lowrank, w_up, xn, out, m, w_up.stride(0), xn.stride(0),
        RANK=rank, HIDDEN=hidden, BLOCK_H=block_h, BLOCK_K=block_k_up, num_warps=warps_up,  # pyrefly: ignore[bad-argument-type, unexpected-keyword]
    )
    return out, inj


@triton.jit
def _skinny_dot_1l_kernel(x_ptr, w_ptr, out_ptr, part_ptr, count_ptr, M, N, K, stride_xm, stride_wn, stride_om,
                          K_PER_SPLIT: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                          SPLIT_K: tl.constexpr, STAGES: tl.constexpr):
    # The runtime's _skinny_dot_kernel (triton_skinny.py) for SPLIT_K > 1, with its _reduce_kernel done by the last
    # split of each column block: the same partial sums added in the same order, so the result is bit-identical.
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, 16)
    n_mask = offs_n < N
    m_mask = offs_m < M
    mask = m_mask[:, None] & n_mask[None, :]
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    k_start = pid_k * K_PER_SPLIT
    for k0 in tl.range(0, K_PER_SPLIT, BLOCK_K, num_stages=STAGES):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0, eviction_policy="evict_first")
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(part_ptr + pid_k * (16 * N) + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)
    done = tl.atomic_add(count_ptr + pid_n, 1, sem="acq_rel")
    if done == SPLIT_K - 1:
        s = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        for i in tl.static_range(SPLIT_K):
            s += tl.load(part_ptr + i * (16 * N) + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0,
                         cache_modifier=".cg")
        tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], s.to(out_ptr.dtype.element_ty), mask=mask)
        tl.atomic_xchg(count_ptr + pid_n, 0)


_skinny_counts: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def skinny_mm_1l(x: torch.Tensor, w: torch.Tensor, _orig: Callable) -> torch.Tensor:
    """The runtime's skinny_mm (BF16, M <= 8) in one launch instead of two when it splits K."""
    from vllm.models.qwen3_8_flash_next.nvidia import triton_skinny as ts  # pyrefly: ignore[missing-import]

    m, k = x.shape
    n = w.shape[0]
    bn, bk, split, stages = ts.config_for(n, k)
    if split == 1:
        return _orig(x, w)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    k_per_split = triton.cdiv(triton.cdiv(k, split), bk) * bk
    key = (x.device, split * 16 * n)
    part = ts._workspace.get(key)
    if part is None:
        part = ts._workspace[key] = torch.empty(split * 16 * n, dtype=torch.float32, device=x.device)
    ckey = (x.device, n, k)
    count = _skinny_counts.get(ckey)
    if count is None:
        count = _skinny_counts[ckey] = torch.zeros(triton.cdiv(n, bn), dtype=torch.int32, device=x.device)
    _skinny_dot_1l_kernel[(triton.cdiv(n, bn), split)](
        x, w, out, part, count, m, n, k, x.stride(0), w.stride(0), out.stride(0),
        K_PER_SPLIT=k_per_split, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split, STAGES=stages, num_warps=4)  # pyrefly: ignore[unexpected-keyword]
    return out


@triton.jit
def _topk_softmax_kernel(g_ptr, w_ptr, id_ptr, stride_g, E: tl.constexpr, TOPK: tl.constexpr,
                         RENORM: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    g = tl.load(g_ptr + row * stride_g + offs).to(tl.float32)
    p = tl.exp(g - tl.max(g, 0))
    p = p / tl.sum(p, 0)
    vals = p
    sel = tl.arange(0, 16)
    wsel = tl.zeros((16,), tl.float32)
    isel = tl.zeros((16,), tl.int32)
    for i in tl.static_range(TOPK):
        mx = tl.max(vals, 0)
        idx = tl.min(tl.where(vals == mx, offs, E), 0)  # ties: the lower expert id
        wsel = tl.where(sel == i, mx, wsel)
        isel = tl.where(sel == i, idx, isel)
        vals = tl.where(offs == idx, -1.0, vals)
    if RENORM:
        wsel = wsel / tl.sum(wsel, 0)
    smask = sel < TOPK
    tl.store(w_ptr + row * TOPK + sel, wsel, smask)
    tl.store(id_ptr + row * TOPK + sel, isel, smask)


def topk_softmax(topk_weights: torch.Tensor, topk_indices: torch.Tensor, token_expert_indices: torch.Tensor,
                 gating_output: torch.Tensor, renormalize: bool = False, *, _orig: Callable) -> tuple:
    """Compute the top-k softmax of vLLM's vllm_topk_softmax (fused_topk_router.py) in Triton.

    For 1-16 tokens and a power-of-two number of experts: one program per token instead of vLLM's single-block kernel
    for more than 256 experts. The same experts (ties to the lower id), the weights within ~5e-7.
    """
    m, e = gating_output.shape
    k = topk_weights.shape[1]
    if (m > MAX_M or e & (e - 1) or e > 1024 or k > 16 or gating_output.stride(1) != 1
            or topk_weights.dtype != torch.float32 or topk_indices.dtype != torch.int32
            or not topk_weights.is_contiguous() or not topk_indices.is_contiguous()):
        return _orig(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize)
    from vllm.model_executor.layers.fused_moe.router import fused_topk_router as ftr  # pyrefly: ignore[missing-import]

    if ftr._get_padding_mask(m) is not None:  # pyrefly: ignore[missing-attribute]
        return _orig(topk_weights, topk_indices, token_expert_indices, gating_output, renormalize)
    if m:
        # One warp per token: its reductions need no barriers between warps (3.7 instead of 5.0 us for 512 experts)
        _topk_softmax_kernel[(m,)](gating_output, topk_weights, topk_indices, gating_output.stride(0), E=e, TOPK=k,
                                   RENORM=bool(renormalize), num_warps=1)  # pyrefly: ignore[bad-argument-type, unexpected-keyword]
    return topk_weights, topk_indices


def install() -> None:
    """Replace the runtime's skinny_mm and vLLM's top-k softmax with the versions above (QWEN38_DECODE_KERNELS)."""
    if not ENABLED:
        return
    import functools

    from vllm.model_executor.layers.fused_moe.router import fused_topk_router as ftr  # pyrefly: ignore[missing-import]
    from vllm.models.qwen3_8_flash_next.nvidia import triton_skinny as ts  # pyrefly: ignore[missing-import]

    if not getattr(ts.skinny_mm, "_agx", False):
        f = functools.partial(skinny_mm_1l, _orig=ts.skinny_mm)
        f._agx = True  # pyrefly: ignore[missing-attribute]
        ts.skinny_mm = f
    if not getattr(ftr.vllm_topk_softmax, "_agx", False):
        g = functools.partial(topk_softmax, _orig=ftr.vllm_topk_softmax)
        g._agx = True  # pyrefly: ignore[missing-attribute]
        ftr.vllm_topk_softmax = g
