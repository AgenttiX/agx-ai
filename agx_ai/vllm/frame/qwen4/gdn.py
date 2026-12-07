"""The prefill of the Gated DeltaNet layers on Arm: a chunked version of vLLM's `chunk_gated_delta_rule_cpu`.

vLLM's C++ kernel (`torch.ops._C.chunk_gated_delta_rule_cpu`) is fast with AMX or AVX-512, but on the Steam Frame's
CPU it took 5.2 s per layer for 1024 tokens (156 of 172 s of a 1024-token prompt of Qwen4-35B-A3B). This is
transformers' `torch_chunk_gated_delta_rule` (chunks of 64 tokens, the work in matrix products), for vLLM's packed
sequences (`cu_seqlens`) and its recurrent states (`initial_state[initial_state_indices]`, updated in place): in C++
(`gdn_prefill` of qwen4_ops.cpp, 108 -> ~35 ms per layer for 1152 tokens) if the ops are built, else in PyTorch.
`patch_cpu_ops()` makes vLLM's CPU Gated DeltaNet use it on Arm.
"""

import torch
from torch.nn import functional
from vllm.platforms import CpuArchEnum, current_platform

from .ops import HAS_OPS

CHUNK = 64


def _l2norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_one(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
               state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One sequence: q, k [H, T, Dk], v [H, T, Dv], g, beta [H, T] (float32), state [H, Dk, Dv].

    Returns the output [H, T, Dv] and the final state.
    """
    n = q.shape[1]
    pad = (CHUNK - n % CHUNK) % CHUNK
    q, k, v = (functional.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (functional.pad(x, (0, pad)) for x in (beta, g))
    h = q.shape[0]
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(h, -1, CHUNK, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(h, -1, CHUNK)
    upper = torch.ones(CHUNK, CHUNK, dtype=torch.bool).triu(1)
    cum = g.cumsum(dim=-1)
    pair = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut, decayed_k_beta, upper=False, unitriangular=True)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    out = torch.empty_like(new_values)
    for i in range(q.shape[1]):
        v_new = new_values[:, i] - k_cumdecay[:, i] @ state
        out[:, i] = q[:, i] @ state + intra[:, i] @ v_new
        state = state * chunk_decay[:, i] + k[:, i].transpose(-1, -2) @ v_new
    return out.reshape(h, -1, out.shape[-1])[:, :n], state


def chunk_gated_delta_rule_torch(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, g: torch.Tensor,
                                 beta: torch.Tensor, initial_state: torch.Tensor, output_final_state: bool,
                                 cu_seqlens: torch.Tensor, head_first: bool, use_qk_l2norm_in_kernel: bool,
                                 initial_state_indices: torch.Tensor,
                                 eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """The equivalent of vLLM's chunk_gated_delta_rule_cpu.

    query, key [1, T, Hk, Dk], value [1, T, Hv, Dv], g, beta [1, T, Hv]; the states
    initial_state[initial_state_indices[i]] [Hv, Dk, Dv] are read and updated in place.
    """
    assert not head_first
    if HAS_OPS and query.dtype == key.dtype == value.dtype == torch.bfloat16:
        slots = initial_state_indices[: cu_seqlens.numel() - 1].long()
        states = initial_state[slots].float()
        out = torch.ops.frame_qwen4.gdn_prefill(query[0], key[0], value[0], g[0].float(), beta[0].float(), cu_seqlens,
                                                states, use_qk_l2norm_in_kernel)
        initial_state[slots] = states.to(initial_state.dtype)
        return out.unsqueeze(0), initial_state
    q, k, v = query[0].float(), key[0].float(), value[0].float()
    if use_qk_l2norm_in_kernel:
        q, k = _l2norm(q, 1e-6), _l2norm(k, 1e-6)
    q = q * q.shape[-1] ** -0.5
    rep = v.shape[1] // q.shape[1]
    if rep > 1:
        q, k = q.repeat_interleave(rep, dim=1), k.repeat_interleave(rep, dim=1)
    gf, bf = g[0].float(), beta[0].float()
    out = torch.empty(v.shape, dtype=value.dtype)
    bounds = cu_seqlens.tolist()
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        slot = int(initial_state_indices[i])
        o, s = _chunk_one(q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1),
                          gf[a:b].transpose(0, 1), bf[a:b].transpose(0, 1), initial_state[slot].float())
        out[a:b] = o.transpose(0, 1).to(out.dtype)
        initial_state[slot] = s.to(initial_state.dtype)
    return out.unsqueeze(0), initial_state


def patch_cpu_ops() -> None:
    """Use chunk_gated_delta_rule_torch for vLLM's CPU Gated DeltaNet on Arm."""
    if current_platform.get_cpu_architecture() == CpuArchEnum.ARM:
        import vllm._cpu_ops as ops  # noqa: PLC0415

        ops.chunk_gated_delta_rule_cpu = chunk_gated_delta_rule_torch
