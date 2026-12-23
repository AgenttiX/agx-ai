# SPDX-License-Identifier: Apache-2.0
# The kernel is FLA's fused_recurrent_gated_delta_rule_fwd_kernel as vendored by vLLM
# (vllm/third_party/flash_linear_attention/ops/fused_recurrent.py; MIT, Copyright (c) 2023-2025, Songlin Yang,
# Yu Zhang), reduced to the case of Mistral 5 Nano's decode steps.
"""The Gated DeltaProduct's recurrence in decode steps (NEMOCHONK_GDP=1).

The fork runs the Householder updates of a decode step (3 tokens x 3 updates) through FLA's generic recurrent kernel,
whose layout needs q, k, v, the decays and the betas expanded to one row per update: 18 small kernels before and after
it, ~32 µs per layer. FLA's kernel also runs one warp per 32 rows of a head's state (48 programs for 24 heads of
64 x 128), and stores the whole state after every update. Here the kernel reads the convolved projections and the
gates' logits where they are, the state is split into blocks of 4 rows (384 programs for the 82 SMs), and the output
and the state are computed and stored once per token. The arithmetic is the same, in the same order: the same outputs
and states (up to 1 ulp of FP32), 6.5 instead of 38.6 µs per layer (3 tokens, 32 layers in a CUDA graph; with an earlier
version that still had the expansion).

Prompt chunks go through FLA's chunked kernels, whose temporaries (the keys, values and gates expanded to one row per
update, their products, the states) made the peak of the VRAM: 1 GiB above that of the rest of a chunk. prefill() runs
them over 4096 tokens at a time (``NEMOCHONK_GDP_PART``; 0: all at once), each part from the state after the last one.
"""

from collections.abc import Callable
from itertools import pairwise
import os
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl

#: Rows of a head's state per program (the original: 32)
BV: int = int(os.environ.get("NEMOCHONK_GDP_BV", "4"))
#: Warps per program (the original: 1)
WARPS: int = int(os.environ.get("NEMOCHONK_GDP_WARPS", "1"))


#: Tokens of a prompt chunk per call of FLA's kernels: a multiple of their chunks of 64 updates, so that a request's
#: chunks are the same as without parts
PART: int = int(os.environ.get("NEMOCHONK_GDP_PART", "4096"))


#: The most tokens of a decode step, whose memory belongs to CUDA graphs
STEP_TOKENS: int = 16


def enabled() -> bool:
    """Whether the decode steps use this kernel (NEMOCHONK_GDP, on by default)."""
    return os.environ.get("NEMOCHONK_GDP", "1") == "1"


@triton.jit
def _gdp_kernel(x, stride_x, decay, stride_decay, beta, stride_beta_t, stride_beta_h, stride_beta_u, a_log, dt_bias,
                  lower_bound, o, stride_o, h, cu_seqlens, indices, accepted, scale, stride_state, stride_indices,
                  H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV_: tl.constexpr,
                  UPDATES: tl.constexpr, SPEC: tl.constexpr):
    """One sequence's tokens for BV_ rows of one head's state, each token UPDATES Householder updates and an output.

    h: [slots, HV, V, K], updated in place: the state after each token is stored in the token's slot.
    x: [tokens, q | k | v] after the convolution, q [H, K], k [H, UPDATES, K], v [HV, UPDATES, V].
    decay [tokens, HV] and beta [tokens, HV, UPDATES]: logits. cu_seqlens, indices [sequences, window] and accepted
    count tokens.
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
    rate = -tl.exp(tl.load(a_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    for i_t in range(T):
        row = x + (bos + i_t) * stride_x
        d = tl.load(decay + (bos + i_t) * stride_decay + i_hv).to(tl.float32) + bias
        # F.softplus: linear above 20
        g = rate * tl.where(d <= 20.0, tl.log(1.0 + tl.exp(d)), d)
        b_h *= tl.exp(tl.maximum(g, lower_bound))  # pyrefly: ignore[unsupported-operation]
        for u in tl.static_range(UPDATES):
            b_k = tl.load(row + H * K + (i_h * UPDATES + u) * K + o_k).to(tl.float32)
            b_v = tl.load(row + H * K * (1 + UPDATES) + (i_hv * UPDATES + u) * V + o_v).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b = tl.load(beta + (bos + i_t) * stride_beta_t + i_hv * stride_beta_h + u * stride_beta_u).to(tl.float32)
            b_v *= 1.0 / (1.0 + tl.exp(-b))
            b_h += b_v[:, None] * b_k[None, :]
        b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(o + (bos + i_t) * stride_o + i_hv * V + o_v, b_o.to(o.dtype.element_ty))
        out = tl.load(indices + i_n * stride_indices + i_t).to(tl.int64)
        if out > 0:
            tl.store(h + out * stride_state + p_state, b_h.to(h.dtype.element_ty))


_KERNEL: Any = _gdp_kernel


def decode(x: torch.Tensor, decay: torch.Tensor, beta: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
           lower_bound: float | None, state: torch.Tensor, indices: torch.Tensor, starts: torch.Tensor,
           accepted: torch.Tensor | None, heads: int, output: torch.Tensor) -> None:
    """The delta rule over the windows of a decode step, in place.

    Args:
        x: ``[tokens, q | k | v]``, the convolved projections
        decay: logits ``[tokens, value heads]``
        beta: logits ``[tokens, value heads, updates]``
        a_log: ``[value heads]``
        dt_bias: ``[value heads]``
        lower_bound: the smallest log decay
        state: ``[slots, value heads, V, K]``, updated
        indices: the states' slots ``[sequences, window]``
        starts: the sequences' first tokens ``[sequences + 1]``
        accepted: the accepted tokens of the previous step ``[sequences]``, or None without speculative decoding
        heads: query and key heads
        output: ``[tokens, value heads, V]``, written
    """
    _, HV, V, K = state.shape
    sequences = starts.numel() - 1
    _KERNEL[(V // BV, sequences * HV)](
        x, x.stride(0), decay, decay.stride(0), beta, *beta.stride(), a_log, dt_bias,
        float("-inf") if lower_bound is None else lower_bound, output, output.stride(0), state, starts, indices,
        accepted, K ** -0.5, state.stride(0), indices.stride(0),
        H=heads, HV=HV, K=K, V=V, BV_=BV, UPDATES=beta.shape[2], SPEC=accepted is not None, num_warps=WARPS,
        num_stages=3)


def release(x: torch.Tensor) -> None:
    """Free the memory of a prompt chunk's tensor that nothing reads any more, although callers still refer to it.

    The kernels launched before may still read it: PyTorch gives the memory only to later work of the same stream.
    """
    if x.shape[0] > STEP_TOKENS:
        x.untyped_storage().resize_(0)


def gated_norm(norm: Any, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """norm(x, gate) of a RMSNormGated module, without the copy of the gate (4 µs per decode step's layer).

    The module's function makes its inputs contiguous first. The gate is a part of the columns of a projection, which
    its kernel can read where it is.
    """
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import _layer_norm_fn_impl  # noqa: PLC0415

    return _layer_norm_fn_impl(x, norm.weight, None, gate, norm.eps, norm.group_size, norm.norm_before_gate, True,
                               norm.activation)


def part_ranges(tokens: int, part: int) -> list[tuple[int, int]]:
    """Ranges of part tokens, the last one up to 1.5 times as long."""
    if part <= 0 or tokens <= part * 3 // 2:
        return [(0, tokens)]
    count = max((tokens - part // 2 + part - 1) // part, 1)
    return [(i * part, tokens if i == count - 1 else (i + 1) * part) for i in range(count)]


class Part(NamedTuple):
    """A range of a prompt chunk's tokens."""

    start: int
    stop: int
    #: The requests with tokens in the range, or None for all of them
    requests: torch.Tensor | None
    #: Their first tokens within the range, and its length
    starts: torch.Tensor


def requests_of(starts: list[int], start: int, stop: int) -> tuple[list[int], list[int]]:
    """The requests with tokens in a range, and where they start in it (and its end).

    FLA's kernels cannot have requests without tokens before others: they count the requests by their first chunks.
    """
    here = [i for i, (a, b) in enumerate(pairwise(starts)) if max(a, start) < min(b, stop)]
    return here, [max(starts[i], start) - start for i in here] + [stop - start]


class Parts:
    """The ranges of a prompt chunk's tokens, and where the requests' tokens start in each. The layers share them."""

    latest: Parts | None = None

    def __init__(self, starts: torch.Tensor, tokens: int) -> None:
        self.starts: torch.Tensor = starts
        self.tokens: int = tokens
        ranges = part_ranges(tokens, PART)
        self.parts: list[Part] = []
        if len(ranges) > 1:
            every = starts.tolist()  # waits for the GPU, once per chunk, as FLA does for its indices
            for a, b in ranges:
                here, first = requests_of(every, a, b)
                self.parts.append(Part(
                    a, b, None if len(here) == len(every) - 1 else torch.tensor(here, device=starts.device),
                    torch.tensor(first, dtype=starts.dtype, device=starts.device)))

    @classmethod
    def of(cls, starts: torch.Tensor, tokens: int) -> Parts:
        """Those of the latest call if it was for the same tensor (FLA caches its indices by the tensor too)."""
        if cls.latest is None or cls.latest.starts is not starts or cls.latest.tokens != tokens:
            cls.latest = cls(starts, tokens)
        return cls.latest


def prefill(run: Callable[..., tuple[torch.Tensor, torch.Tensor]], inputs: tuple[torch.Tensor, ...],
            state: torch.Tensor, starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """run(*inputs, state, starts) of the fork (gated_delta_net_prefill) part by part, or None for short chunks.

    Args:
        run: returns the outputs ``[tokens, value heads, V]`` and the requests' last states in FP32
        inputs: tensors with a row per token
        state: the requests' first states
        starts: the requests' first tokens ``[requests + 1]``
    """
    parts = Parts.of(starts, inputs[0].shape[0]).parts
    if not parts:
        return None
    out = None
    state = state.float()
    for a, b, requests, first in parts:
        rows = (x[a:b] for x in inputs)
        if requests is None:
            y, state = run(*rows, state, first)
        else:
            y, last = run(*rows, state[requests], first)
            state = state.index_copy(0, requests, last)
        if out is None:
            out = y.new_empty((inputs[0].shape[0], *y.shape[1:]))
        out[a:b] = y
    assert out is not None
    return out, state
