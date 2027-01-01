"""The prefill of the Gated DeltaNet layers on Arm: a chunked version of vLLM's `chunk_gated_delta_rule_cpu`.

vLLM's C++ kernel (`torch.ops._C.chunk_gated_delta_rule_cpu`) is fast with AMX or AVX-512, but on the Steam Frame's
CPU it took 5.2 s per layer for 1024 tokens (156 of 172 s of a 1024-token prompt of Qwen4-35B-A3B). This is
transformers' `torch_chunk_gated_delta_rule` (chunks of 64 tokens, the work in matrix products), for vLLM's packed
sequences (`cu_seqlens`) and its recurrent states (`initial_state[initial_state_indices]`, updated in place): in C++
(`gdn_prefill` of qwen4_ops.cpp, 108 -> ~16 ms per layer for 1152 tokens, with BF16 products since 2026-12-16)
if the ops are built, else in PyTorch.
`patch_cpu_ops()` makes vLLM's CPU Gated DeltaNet use it on Arm.
"""

import dataclasses
import os
import threading
from typing import Any

import torch
from torch.nn import functional
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention, _encode_layer_name
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.torch_utils import LayerNameType, _resolve_layer_name, direct_register_custom_op

from .ops import HAS_OPS

CHUNK = 64
# Prompt chunks of at least this many tokens through pipelined_forward (0: off). It makes the Gated DeltaNet layers ops
# opaque to torch.compile for all batches (model.py): 8192-token prompts 75.8 -> 79.5 t/s, decoding 191 -> 205 ms per
# token (2026-12-08)
PIPELINE_TOKENS = int(os.environ.get("FRAME_QWEN4_GDN_PIPELINE_TOKENS", "0"))
# The CPU's share of the rows of the last output projection, which nothing else overlaps (frame_vk's CPU share)
LAST_CPU_SHARE = int(os.environ.get("FRAME_VK_CPU_SHARE", "20"))
# The gated RMSNorm after the recurrence inside gdn_prefill, written into vLLM's output buffer (forward_cpu_norm)
FUSE_NORM = os.environ.get("FRAME_QWEN4_GDN_NORM", "1") == "1"


@dataclasses.dataclass
class _NormJob:
    """The norm and the output rows for the gdn_prefill call of the prompt tokens of one layer's batch."""

    z: torch.Tensor  # [n, Hv, D] bf16, a view of the input projection's output
    weight: torch.Tensor  # [D] float32
    eps: float
    sigmoid: bool
    out: torch.Tensor  # [n, Hv, D] bf16, rows of vLLM's core_attn_out
    done: bool = False


_norm_job = threading.local()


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
                                 initial_state_indices: torch.Tensor, eps: float = 1e-6,
                                 checkpoint_offsets: torch.Tensor | None = None,
                                 checkpoint_slots: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The equivalent of vLLM's chunk_gated_delta_rule_cpu.

    query, key [1, T, Hk, Dk], value [1, T, Hv, Dv], g, beta [1, T, Hv]; the states
    initial_state[initial_state_indices[i]] [Hv, Dk, Dv] are read and updated in place. The states inside a chunk that
    vLLM v0.36 can save for its prefix cache (checkpoint_offsets, checkpoint_slots) are not supported: vLLM asks for
    them only if all recurrent layers can save them, and the PLE layer (ple.py) cannot.
    """
    assert not head_first
    if checkpoint_offsets is not None or checkpoint_slots is not None:
        raise NotImplementedError("gdn_prefill cannot save the states inside a prompt chunk")
    if HAS_OPS and query.dtype == key.dtype == value.dtype == torch.bfloat16:
        slots = initial_state_indices[: cu_seqlens.numel() - 1].long()
        states = initial_state[slots].float()
        job: _NormJob | None = getattr(_norm_job, "job", None)
        if job is not None and not job.done and job.out.shape[0] == query.shape[1]:
            # the output normed and in place: vLLM's copy into core_attn_out is then a copy onto the same memory,
            # which PyTorch skips
            torch.ops.frame_qwen4.gdn_prefill_norm(query[0], key[0], value[0], g[0].float(), beta[0].float(),
                                                   cu_seqlens, states, use_qk_l2norm_in_kernel, job.z, job.weight,
                                                   job.eps, job.sigmoid, job.out)
            job.done = True
            initial_state[slots] = states.to(initial_state.dtype)
            return job.out.unsqueeze(0), initial_state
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


_rearrange_mixed_qkv = QwenGatedDeltaNetAttention.rearrange_mixed_qkv


def rearrange_mixed_qkv_views(layer: QwenGatedDeltaNetAttention,
                              mixed_qkv: torch.Tensor | None) -> tuple[Any, Any, Any]:
    """The rearrange_mixed_qkv of vLLM without its copy, for prompts.

    Query, key and value are views of the convolution's output [T, (2 Hk + Hv) D], whose rows gdn_prefill reads in
    place. vLLM concatenates the three into one contiguous buffer, which took ~9 ms per layer of a 2304-token chunk
    (2026-12-15). Up to 8 rows (decoding and verification steps) and other layouts as vLLM does it.
    """
    if mixed_qkv is None or not HAS_OPS or mixed_qkv.shape[0] <= 8 or mixed_qkv.stride(-1) != 1:
        return _rearrange_mixed_qkv(layer, mixed_qkv)
    n = mixed_qkv.shape[0]
    q_dim = k_dim = layer.key_dim // layer.tp_size
    v_dim = layer.value_dim // layer.tp_size
    query, key, value = torch.split(mixed_qkv, [q_dim, k_dim, v_dim], dim=-1)
    return (query.view(1, n, -1, layer.head_k_dim), key.view(1, n, -1, layer.head_k_dim),
            value.view(1, n, -1, layer.head_v_dim))


def gdn_attention_core_norm(mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, z: torch.Tensor,
                            core_attn_out: torch.Tensor, layer_name: LayerNameType) -> None:
    """The cpu_gdn_attention_core of vLLM and the layer's gated RMSNorm: core_attn_out = norm(attention, z).

    The prompt tokens of a batch without draft tokens get the norm inside gdn_prefill (chunk_gated_delta_rule_torch,
    through _NormJob); the other rows (decoding steps, which the whole-layer decoding ops normally take, and batches
    with drafts) get vLLM's RMSNormGated afterwards. core_attn_out need not be zeroed: rows without tokens (padding)
    are set to 0, as norm(0) is.
    """
    from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import cpu_gdn_attention_core  # noqa: PLC0415

    context = get_forward_context()
    layer: Any = context.no_compile_layers[_resolve_layer_name(layer_name)]
    metadata = context.attn_metadata
    meta: Any = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
    if meta is None or meta.num_actual_tokens == 0:
        core_attn_out.zero_()
        return
    lo = hi = 0
    if meta.spec_sequence_masks is None and meta.num_prefills > 0 and core_attn_out.dtype == torch.bfloat16:
        lo, hi = meta.num_decode_tokens, meta.num_decode_tokens + meta.num_prefill_tokens
        _norm_job.job = _NormJob(z[lo:hi], layer.norm.weight.float(), float(layer.norm.eps),
                                 layer.norm.activation == "sigmoid", core_attn_out[lo:hi])
    try:
        cpu_gdn_attention_core(mixed_qkv, b, a, core_attn_out, layer_name)
    finally:
        job: _NormJob | None = getattr(_norm_job, "job", None)
        _norm_job.job = None
    if job is None or not job.done:
        lo = hi = 0
    n = meta.num_actual_tokens
    for r0, r1 in ((0, lo), (hi, n)) if hi else ((0, n),):
        if r1 > r0:
            core_attn_out[r0:r1] = layer.norm(core_attn_out[r0:r1], z[r0:r1])
    core_attn_out[n:] = 0


def _gdn_attention_core_norm_fake(mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, z: torch.Tensor,
                                  core_attn_out: torch.Tensor, layer_name: LayerNameType) -> None:
    return None


_forward_cpu = QwenGatedDeltaNetAttention.forward_cpu


def forward_cpu_norm(self: QwenGatedDeltaNetAttention, hidden_states: torch.Tensor) -> torch.Tensor:
    """The forward_cpu of vLLM with the gated RMSNorm in the attention op (gdn_attention_core_norm).

    The compiled graph ran the norm as its own kernel (two passes over the bf16 output, ~6.5 ms per layer of a
    2304-token chunk) after zeroing the output buffer for the op.
    """
    if self.gqa_interleaved_layout:
        return _forward_cpu(self, hidden_states)
    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)
    qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
    z_size = self.value_dim // self.tp_size
    mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
    z = z.reshape(z.size(0), -1, self.head_v_dim)
    b, a = ba.chunk(2, dim=-1)
    core_attn_out = torch.empty((hidden_states.size(0), self.num_v_heads // self.tp_size, self.head_v_dim),
                                dtype=hidden_states.dtype, device=hidden_states.device)
    torch.ops.vllm.frame_qwen4_gdn_attention_core_norm(mixed_qkv, b, a, z, core_attn_out,
                                                       _encode_layer_name(self.prefix))
    output, _ = self.out_proj(core_attn_out.flatten(-2))
    return output


def patch_cpu_ops() -> None:
    """Use chunk_gated_delta_rule_torch for vLLM's CPU Gated DeltaNet on Arm, with views of q, k and v.

    With the ops, FRAME_QWEN4_GDN_NORM also moves the gated RMSNorm into it (forward_cpu_norm). Call it before the
    layers are built: they bind forward_cpu in __init__.
    """
    if current_platform.get_cpu_architecture() == CpuArchEnum.ARM:
        import vllm._cpu_ops as ops  # noqa: PLC0415

        ops.chunk_gated_delta_rule_cpu = chunk_gated_delta_rule_torch
        QwenGatedDeltaNetAttention.rearrange_mixed_qkv = rearrange_mixed_qkv_views  # pyrefly: ignore[bad-assignment]
        if HAS_OPS and FUSE_NORM:
            direct_register_custom_op(op_name="frame_qwen4_gdn_attention_core_norm", op_func=gdn_attention_core_norm,
                                      mutates_args=["core_attn_out"], fake_impl=_gdn_attention_core_norm_fake)
            QwenGatedDeltaNetAttention.forward_cpu = forward_cpu_norm  # pyrefly: ignore[bad-assignment]


def _gpu_linear(layer: torch.nn.Module, x: torch.Tensor, cpu_share: int) -> int:
    """Queues x times a W4A8 linear layer on the GPU (frame_vk), bf16 out: its ticket, or 0 if the GPU cannot."""
    kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
    w = getattr(layer, getattr(kernel, "w_q_name", ""), None)
    if kernel is None or w is None:
        return 0
    c = kernel.config
    k, n = c.partition_weight_shape
    return int(torch.ops.frame_vk.linear_submit(x.float(), w, c.group_size, k, n, cpu_share, True))


def _halves(meta: Any, n: int, h: int) -> tuple[Any, Any]:
    """The GDNAttentionMetadata of one prompt (no decodes) for its first h tokens and for the other n - h."""
    loc = meta.non_spec_query_start_loc
    first = dataclasses.replace(meta, num_prefill_tokens=h, num_actual_tokens=h,
                                non_spec_query_start_loc=torch.tensor([0, h], dtype=loc.dtype))
    second = dataclasses.replace(meta, num_prefill_tokens=n - h, num_actual_tokens=n - h,
                                 non_spec_query_start_loc=torch.tensor([0, n - h], dtype=loc.dtype),
                                 has_initial_state=torch.ones_like(meta.has_initial_state))
    return first, second


def pipelined_forward(layer: QwenGatedDeltaNetAttention, x: torch.Tensor) -> torch.Tensor | None:
    """A Gated DeltaNet layer for one prompt chunk, its two halves pipelined over the GPU and the CPU.

    The GPU computes the input projection of the second half while the CPU computes the first half's convolution
    and recurrence (gdn_prefill), then the first half's output projection while the CPU computes the second half's.
    The halves split at a multiple of the recurrence's chunks (64 tokens), so the CPU's work is the same as for
    the whole chunk. None if the chunk is not one prompt or the GPU cannot take the projections.
    """
    n = x.shape[0]
    attn_metadata = get_forward_context().attn_metadata
    if (PIPELINE_TOKENS <= 0 or n < PIPELINE_TOKENS or not hasattr(torch.ops.frame_vk, "linear_submit")
            or not isinstance(attn_metadata, dict)):
        return None
    meta: Any = attn_metadata.get(layer.prefix)
    if (meta is None or meta.num_decodes or meta.num_prefills != 1 or meta.spec_sequence_masks is not None
            or meta.has_initial_state is None):
        return None
    h = n // 2 // CHUNK * CHUNK
    ticket_a = _gpu_linear(layer.in_proj_qkvz, x[:h], 0)
    if not ticket_a:
        return None
    ticket_b = _gpu_linear(layer.in_proj_qkvz, x[h:], 0)
    ba, _ = layer.in_proj_ba(x)
    b, a = ba.chunk(2, dim=-1)
    qkv_size = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
    z_size = layer.value_dim // layer.tp_size
    out = torch.empty(n, layer.out_proj.output_size, dtype=x.dtype)
    halves = _halves(meta, n, h)
    tickets = []
    for i, (lo, hi) in enumerate(((0, h), (h, n))):
        mixed_qkvz = torch.ops.frame_vk.linear_result(ticket_a if i == 0 else ticket_b)
        mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
        core = torch.zeros(hi - lo, layer.num_v_heads // layer.tp_size, layer.head_v_dim, dtype=x.dtype)
        attn_metadata[layer.prefix] = halves[i]
        try:
            torch.ops.vllm.cpu_gdn_attention_core(mixed_qkv, b[lo:hi], a[lo:hi], core,
                                                  _encode_layer_name(layer.prefix))
        finally:
            attn_metadata[layer.prefix] = meta
        normed = layer.norm(core, z.reshape(hi - lo, -1, layer.head_v_dim)).flatten(-2)
        tickets.append(_gpu_linear(layer.out_proj, normed, 0 if i == 0 else LAST_CPU_SHARE))
    for (lo, hi), ticket in zip(((0, h), (h, n)), tickets, strict=True):
        out[lo:hi] = torch.ops.frame_vk.linear_result(ticket)
    return out
