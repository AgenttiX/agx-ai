# SPDX-License-Identifier: Apache-2.0
# The kernel is FLA's fused_recurrent_gated_delta_rule_fwd_kernel as vendored by vLLM
# (vllm/third_party/flash_linear_attention/ops/fused_recurrent.py; MIT, Copyright (c) 2023-2025, Songlin Yang,
# Yu Zhang), reduced to the case of Mistral 5 Nano's decode steps.
"""The Gated DeltaProduct's recurrence in decode steps (NEMOCHONK_GDP=1).

The fork runs the Householder updates of a decode step (4 tokens x 3 updates) through FLA's generic recurrent kernel:
one warp per 32 rows of a head's state (48 programs for 24 heads of 64 x 128), and the whole state stored after every
update, although the slot of a token is written 3 times in a row (the slot index is repeated over the token's updates).
Here the state is split into rows blocks of 4 (384 programs for the 82 SMs), and the state and the output are computed
and stored only after a token's last update (q is zero in the others, and their outputs are not used). The arithmetic
is the same, in the same order: bit-exact, and 2.1 times as fast (4 tokens: 19.5 instead of 41.3 µs per layer, 32 layers
in a CUDA graph).
"""

import os
from typing import Any

import torch
import triton
import triton.language as tl

#: Rows of a head's state per program (the original: 32)
BV: int = int(os.environ.get("NEMOCHONK_GDP_BV", "4"))
#: Warps per program (the original: 1)
WARPS: int = int(os.environ.get("NEMOCHONK_GDP_WARPS", "1"))


def enabled() -> bool:
    """Whether the decode steps use this kernel (NEMOCHONK_GDP, on by default)."""
    return os.environ.get("NEMOCHONK_GDP", "1") == "1"


@triton.jit
def _kernel(q, k, v, g, beta, o, h, cu_seqlens, indices, accepted, scale, stride_state, stride_indices,
            H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV_: tl.constexpr,
            UPDATES: tl.constexpr, SPEC: tl.constexpr):
    """One sequence's updates for BV_ rows of one head's state.

    q, k: [updates, H, K]; v: [updates, HV, V]; g, beta: [updates, HV]; h: [slots, HV, V, K] FP32 or BF16, updated in
    place; the state is stored after every UPDATES-th update, at that update's slot.
    """
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if T == 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV_ + tl.arange(0, BV_)
    i_t0 = tl.load(accepted + i_n).to(tl.int64) - 1 if SPEC else 0
    slot = tl.load(indices + i_n * stride_indices + i_t0).to(tl.int64)
    if slot <= 0:
        return
    p_state = o_v[:, None] * K + o_k[None, :] + i_hv * V * K
    b_h = tl.load(h + slot * stride_state + p_state).to(tl.float32)
    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_g = g + bos * HV + i_hv
    p_beta = beta + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v
    for i_t in range(T):
        b_k = tl.load(p_k).to(tl.float32)
        b_v = tl.load(p_v).to(tl.float32)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_h *= tl.exp(tl.load(p_g).to(tl.float32))
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= tl.load(p_beta).to(tl.float32)
        b_h += b_v[:, None] * b_k[None, :]
        if i_t % UPDATES == UPDATES - 1:  # pyrefly: ignore[unsupported-operation]
            # A token's last update: the output (q is zero in the others, whose outputs are not used) and the state
            b_q = tl.load(p_q).to(tl.float32)
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
            b_o = tl.sum(b_h * b_q[None, :], 1)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty))
            out = tl.load(indices + i_n * stride_indices + i_t).to(tl.int64)
            if out > 0:
                tl.store(h + out * stride_state + p_state, b_h.to(h.dtype.element_ty))
        p_q += H * K
        p_k += H * K
        p_v += HV * V
        p_g += HV
        p_beta += HV
        p_o += HV * V


_KERNEL: Any = _kernel


def fused_recurrent(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                    initial_state: torch.Tensor, cu_seqlens: torch.Tensor, ssm_state_indices: torch.Tensor,
                    num_accepted_tokens: torch.Tensor | None, updates: int,
                    scale: float | None = None) -> torch.Tensor:
    """As fused_recurrent_gated_delta_rule(..., inplace_final_state=True, use_qk_l2norm_in_kernel=True).

    The updates' slots are repeated `updates` times per token: q, k [1, T, H, K], v [1, T, HV, V], g and beta
    [1, T, HV]. Returns o [1, T, HV, V], only the tokens' last updates written; their states are stored in
    initial_state.
    """
    _, _, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    N = cu_seqlens.numel() - 1
    assert beta.ndim == 3
    assert g.ndim == 3
    assert triton.next_power_of_2(K) == K
    assert V % BV == 0
    o = torch.empty_like(v)
    indices = ssm_state_indices
    _KERNEL[(V // BV, N * HV)](
        q, k, v, g, beta, o, initial_state, cu_seqlens, indices, num_accepted_tokens,
        K ** -0.5 if scale is None else scale, initial_state.stride(0), indices.stride(0),
        H=H, HV=HV, K=K, V=V, BV_=BV, UPDATES=updates, SPEC=num_accepted_tokens is not None,
        num_warps=WARPS, num_stages=3)
    return o
