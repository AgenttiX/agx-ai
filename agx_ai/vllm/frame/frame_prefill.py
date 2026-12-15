# SPDX-License-Identifier: Apache-2.0
"""Prompt chunks of Gemma 4 pipelined over the CPU and the GPU of the Steam Frame (agx-frame).

See ../../../vllm-frame/README.md. With VLLM_FRAME_VK=1, the int4 GEMMs of a prompt chunk and the attention of its
layers without a sliding window run on the GPU (vllm-frame/vulkan_gemm), and everything else on the CPU: the norms,
activations, RoPE, the KV cache writes and the sliding-window attention. Each depends on the GEMM before it, so in
vLLM's compiled forward pass the GPU waits while the CPU works and the other way round.

Here the chunk is split into two halves that go through the KV-owning layers (the self-decoder of the fast prefill)
as two coroutines: each yields when it has submitted work to the GPU (torch.ops.frame_vk.linear_submit and
attention_submit), and the scheduler resumes the other one meanwhile. The GPU computes one half while the CPU
prepares the other, and the GPU's queue holds the next job when it finishes the current one. The first half is always
one step ahead, so its keys and values of a layer are in the KV cache before the second half attends to them.

vllm-cpu.patch calls run() from Gemma4Model.fast_prefill_forward for chunks of one request with at least
FRAME_VK_PIPELINE_TOKENS tokens (default 256; 0 turns it off). The Dockerfile installs this module as
vllm/model_executor/models/frame_prefill.py. It runs in eager mode, outside torch.compile.
"""

from collections.abc import Callable, Generator
import dataclasses
import functools
import os
import time
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from vllm.forward_context import get_forward_context  # pyrefly: ignore[missing-import]

from vllm import _cpu_ops as ops  # pyrefly: ignore[missing-import]
from vllm import envs  # pyrefly: ignore[missing-import]

MIN_TOKENS: int = int(os.environ.get("FRAME_VK_PIPELINE_TOKENS", "256"))
# FRAME_VK_PIPELINE_STATS=1: log the time of each chunk and how much of it the CPU waited for the GPU.
STATS: bool = os.environ.get("FRAME_VK_PIPELINE_STATS", "0") == "1"
_waited = [0.0]
# Percentage of the rows of each GEMM that the CPU computes when it collects the result (see frame_vk.cpp,
# linear_submit), instead of waiting for the GPU.
CPU_SHARE: int = int(os.environ.get("FRAME_VK_PIPELINE_CPU_SHARE", "0"))
# Percentage of the query tokens of the GPU's attention (the layers without a sliding window) that vLLM's CPU kernel
# computes while the GPU computes the rest: at long contexts the GPU is the bottleneck and the CPU idles. 15 since
# the faster shaders of 2026-12-10 (40k tokens: 419 t/s, 401-408 with the earlier 25, 409 with 0; vllm-frame/README.md).
ATTN_CPU_SHARE: int = int(os.environ.get("FRAME_VK_PIPELINE_ATTN_CPU_SHARE", "15"))

# What a coroutine yields: a ticket of frame_vk's GPU work, how to take its result, and CPU work (or None) to do
# before waiting for it: when the scheduler collects it, after it has resumed the other half, whose next GPU job is
# then queued too.
Pending = tuple[str, int, Callable[[], None] | None]
Step = Generator[Pending, Any, Any]


def _kv_sharing(meta: Any) -> bool:
    """Whether meta is the metadata of the KV-sharing layers (the cross-decoder), which this does not run."""
    return hasattr(meta, "logits_indices_padded") or not hasattr(meta, "scheduler_metadata")


def enabled(num_tokens: int) -> bool:
    """Whether to pipeline a chunk of num_tokens tokens (one request, frame_vk loaded)."""
    if MIN_TOKENS <= 0 or num_tokens < MIN_TOKENS or not hasattr(torch.ops.frame_vk, "linear_submit"):
        return False
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict) or not attn_metadata:
        return False
    metas: dict[str, Any] = attn_metadata
    for meta in metas.values():
        if _kv_sharing(meta):
            continue
        # One request, causal (not the bidirectional attention of an image)
        if meta.query_start_loc.numel() != 2 or meta.causal is not True or meta.dynamic_causal is not None:
            return False
    return True


def _linear(layer: torch.nn.Module, x: torch.Tensor, dtype: torch.dtype) -> Step:
    """Multiply float32 rows by a W4A8 linear layer, to dtype (bf16): on the GPU (yielding meanwhile) if it can.

    The GPU writes bf16, rounded as vLLM's kernel output is converted: half the memory of float32 (2026-12-03).
    """
    kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
    w = getattr(layer, getattr(kernel, "w_q_name", ""), None)
    if kernel is None or w is None:
        out = layer(x.to(next(layer.parameters()).dtype))
        return (out[0] if isinstance(out, tuple) else out).to(dtype)
    c = kernel.config
    k, n = c.partition_weight_shape
    ticket = torch.ops.frame_vk.linear_submit(x, w, c.group_size, k, n, CPU_SHARE, dtype == torch.bfloat16)
    if ticket:
        # The GPU's copy of x is quantized; this frame's reference would keep it while the GPU works.
        del x
        return (yield ("linear", ticket, None))
    return torch.ops.frame_vk.linear(x, w, c.group_size, k, n).to(dtype)


# The CPU's work between the GEMMs, compiled like vLLM's forward pass: each stage takes the bf16 output of a GEMM
# (as vLLM's kernel returns it) and returns the next GEMM's float32 input, so that Inductor fuses the conversions, norms
# and activations (eager PyTorch took 2.2 instead of 1.3 s per chunk of 1024 tokens).
def _rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm as vLLM's rms_norm (vllm/ir/ops/layernorm.py)."""
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        x = x.to(w.dtype) * w
    return x.to(dtype)


def _stage_in(hidden: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return _rms(hidden, w, eps).float()


def _stage_qkv(qkv: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, eps: float, nq: int, nkv: int, d: int,
               dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = qkv.to(dtype).split([nq * d, nkv * d, nkv * d], dim=-1)
    q = _rms(q.unflatten(-1, (nq, d)), wq, eps).flatten(-2, -1)
    k = _rms(k.unflatten(-1, (nkv, d)), wk, eps).flatten(-2, -1)
    v = _rms(v.unflatten(-1, (nkv, d)), None, eps).flatten(-2, -1)
    return q, k, v


def _stage_post_attn(o: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor, w_pre: torch.Tensor,
                     eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = _rms(o.to(residual.dtype), w_post, eps) + residual
    return hidden, _rms(hidden, w_pre, eps).float()


def _stage_act(gate_up: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    x = gate_up.to(dtype)
    d = x.shape[-1] // 2
    return (torch.nn.functional.gelu(x[..., :d], approximate="tanh") * x[..., d:]).float()


def _stage_post_mlp(down: torch.Tensor, residual: torch.Tensor, w: torch.Tensor, eps: float
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = _rms(down.to(residual.dtype), w, eps) + residual
    return hidden, hidden.float()


def _stage_ple(gate: torch.Tensor, per_layer_input: torch.Tensor) -> torch.Tensor:
    g = gate.to(per_layer_input.dtype)
    return (torch.nn.functional.gelu(g, approximate="tanh") * per_layer_input).float()


def _stage_post_ple(contribution: torch.Tensor, hidden: torch.Tensor, w: torch.Tensor, eps: float,
                    scalar: torch.Tensor) -> torch.Tensor:
    return (hidden + _rms(contribution.to(hidden.dtype), w, eps)) * scalar


def _compile(fn: Any) -> Any:
    return torch.compile(fn, dynamic=True) if os.environ.get("FRAME_VK_PIPELINE_EAGER", "0") != "1" else fn


_stage_in = _compile(_stage_in)
_stage_qkv = _compile(_stage_qkv)
_stage_post_attn = _compile(_stage_post_attn)
_stage_act = _compile(_stage_act)
_stage_post_mlp = _compile(_stage_post_mlp)
_stage_ple = _compile(_stage_ple)
_stage_post_ple = _compile(_stage_post_ple)


@dataclasses.dataclass(frozen=True, slots=True)
class _Half:
    """The tokens start:end of the chunk, and the attention metadata of each layer for them."""

    start: int
    end: int
    metadata: dict[str, Any]
    # The metadata of the last tokens of the half (the CPU's share of the attention), per id of its metadata
    tail: dict[int, Any] = dataclasses.field(default_factory=dict)


def _half_metadata(full: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """The CPU attention metadata of the tokens start:end of a single-request chunk, per layer."""
    out: dict[str, Any] = {}
    cache: dict[int, Any] = {}
    for name, meta in full.items():
        if id(meta) in cache:
            out[name] = cache[id(meta)]
            continue
        if _kv_sharing(meta):
            continue
        n = end - start
        seq_len = int(meta.seq_lens[0]) - (meta.num_actual_tokens - end)
        query_start_loc = torch.tensor([0, n], dtype=torch.int32)
        seq_lens = torch.tensor([seq_len], dtype=torch.int32)
        half = dataclasses.replace(
            meta,
            num_actual_tokens=n,
            max_query_len=n,
            query_start_loc=query_start_loc,
            max_seq_len=seq_len,
            seq_lens=seq_lens,
            slot_mapping=meta.slot_mapping[start:end],
            scheduler_metadata=None,
        )
        cache[id(meta)] = half
        out[name] = half
    return out


def warmup(decoder: torch.nn.Module, num_tokens: int) -> None:
    """Compile the stages for the shapes of the decoder's layers, in vLLM's warm-up (a dummy run of num_tokens)."""
    if MIN_TOKENS <= 0 or num_tokens < MIN_TOKENS:
        return
    n = num_tokens // 2
    with torch.inference_mode():
        for layer in decoder.decoder_layers:
            attn = layer.self_attn
            eps = layer.input_layernorm.variance_epsilon
            hidden = torch.zeros(n, layer.hidden_size, dtype=layer.input_layernorm.weight.dtype)
            dtype = hidden.dtype
            _stage_in(hidden, layer.input_layernorm.weight, eps)
            qkv = torch.zeros(n, attn.q_size + 2 * attn.kv_size, dtype=dtype)
            _stage_qkv(qkv, attn.q_norm.weight, attn.k_norm.weight, eps, attn.num_heads, attn.num_kv_heads,
                       attn.head_dim, dtype)
            o = torch.zeros(n, layer.hidden_size, dtype=dtype)
            _stage_post_attn(o, hidden, layer.post_attention_layernorm.weight, layer.pre_feedforward_layernorm.weight,
                             eps)
            _stage_act(torch.zeros(n, 2 * layer.mlp.down_proj.input_size, dtype=dtype), dtype)
            _stage_post_mlp(o, hidden, layer.post_feedforward_layernorm.weight, eps)
            if layer.per_layer_input_gate is not None:
                # a layer's slice of the per-layer inputs of all layers, as in _self_decoder
                d = layer.hidden_size_per_layer_input
                per_layer = torch.zeros(n, len(decoder.decoder_layers) + 1, d, dtype=dtype)[:, 0, :]
                _stage_ple(torch.zeros(n, d, dtype=dtype), per_layer)
                _stage_post_ple(o, hidden, layer.post_per_layer_input_norm.weight, eps, layer.layer_scalar)


def _tail_metadata(half: _Half, meta: Any, n_tail: int) -> Any:
    """The CPU attention metadata of the last n_tail tokens of the half (whose metadata is meta)."""
    tail = half.tail.get(id(meta))
    if tail is None or tail.num_actual_tokens != n_tail:
        tail = dataclasses.replace(
            meta,
            num_actual_tokens=n_tail,
            max_query_len=n_tail,
            query_start_loc=torch.tensor([0, n_tail], dtype=torch.int32),
            scheduler_metadata=None,
        )
        half.tail[id(meta)] = tail
    return tail


def _cpu_attention(layer: Any, q: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
                   output: torch.Tensor, meta: Any) -> None:
    """Compute the attention of the queries q (the last tokens of meta's sequence) with vLLM's CPU kernel."""
    impl = layer.impl
    if meta.scheduler_metadata is None:
        meta.scheduler_metadata = ops.cpu_attn_get_scheduler_metadata(
            num_reqs=1,
            num_heads=impl.num_heads,
            num_kv_heads=impl.num_kv_heads,
            head_dim=impl.head_size,
            seq_lens=meta.seq_lens,
            dtype=q.dtype,
            query_start_loc=meta.query_start_loc,
            causal=True,
            sliding_window_size=impl.sliding_window,
            isa=layer.isa,
            enable_kv_split=envs.VLLM_CPU_ATTN_SPLIT_KV,
            kv_cache_dtype=impl.kv_cache_dtype,
        )
    ops.cpu_attention_with_kv_cache(
        query=q,
        key_cache=key_cache,
        value_cache=value_cache,
        output=output,
        query_start_loc=meta.query_start_loc,
        seq_lens=meta.seq_lens,
        scale=impl.scale,
        causal=True,
        alibi_slopes=None,
        sliding_window=impl.sliding_window,
        block_table=meta.block_table,
        softcap=impl.logits_soft_cap,
        scheduler_metadata=meta.scheduler_metadata,
        s_aux=None,
        k_scale=layer._k_scale_float,  # noqa: SLF001
        v_scale=layer._v_scale_float,  # noqa: SLF001
        kv_cache_dtype=impl.kv_cache_dtype,
    )


def _attention(attn_mod: torch.nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, half: _Half) -> Step:
    """The attention of a half: its keys and values into the KV cache, then the GPU (no sliding window) or the CPU.

    With ATTN_CPU_SHARE, the CPU computes the last tokens of the GPU's attention while the GPU computes the others.
    """
    layer = attn_mod.attn
    impl = layer.impl
    forward_context = get_forward_context()
    meta = half.metadata[layer.layer_name]
    slot_mapping = forward_context.slot_mapping[layer.layer_name][half.start:half.end]
    n = q.shape[0]
    q = q.view(n, impl.num_heads, impl.head_size)
    k = k.view(n, impl.num_kv_heads, impl.head_size)
    v = v.view(n, impl.num_kv_heads, impl.head_size)
    kv_cache = layer.kv_cache
    impl.do_kv_cache_update(layer, k, v, kv_cache, slot_mapping)
    output = torch.empty(n, impl.num_heads, impl.head_size, dtype=q.dtype)
    num_blocks, num_kv_heads, block_size, _ = kv_cache.size()
    key_cache, value_cache = kv_cache.view(num_blocks, num_kv_heads, block_size * 2, -1).chunk(2, dim=2)
    ticket, n_cpu = 0, 0
    if impl.sliding_window == -1 and impl.kv_cache_dtype == "int8_per_token_head":
        n_cpu = n * ATTN_CPU_SHARE // 100 // 16 * 16
        query_start_loc, seq_lens = meta.query_start_loc, meta.seq_lens
        if n_cpu:
            query_start_loc = torch.tensor([0, n - n_cpu], dtype=torch.int32)
            seq_lens = seq_lens - n_cpu
        ticket = torch.ops.frame_vk.attention_submit(
            q[:n - n_cpu], key_cache, value_cache, output[:n - n_cpu], query_start_loc, seq_lens, meta.block_table,
            impl.scale, impl.sliding_window, impl.logits_soft_cap or 0.0,
        )
    if ticket:
        cpu_work = None
        if n_cpu:
            cpu_work = functools.partial(_cpu_attention, layer, q[n - n_cpu:], key_cache, value_cache,
                                         output[n - n_cpu:], _tail_metadata(half, meta, n_cpu))
        yield ("wait", ticket, cpu_work)
    else:
        _cpu_attention(layer, q, key_cache, value_cache, output, meta)
    return output.view(n, -1)


def _layer(layer: torch.nn.Module, positions: torch.Tensor, hidden: torch.Tensor, per_layer_input: torch.Tensor | None,
           half: _Half) -> Step:
    """Gemma4DecoderLayer.forward of a KV-owning layer without MoE, as a coroutine."""
    attn = layer.self_attn
    eps = layer.input_layernorm.variance_epsilon
    dtype = hidden.dtype
    # The intermediate tensors are passed on as temporaries or deleted, so that this frame does not keep them while it
    # waits for the GPU (the two halves' gate_up projections alone are 2 x 21 MB).
    qkv = yield from _linear(attn.qkv_proj, _stage_in(hidden, layer.input_layernorm.weight, eps), dtype)
    q, k, v = _stage_qkv(qkv, attn.q_norm.weight, attn.k_norm.weight, eps, attn.num_heads, attn.num_kv_heads,
                         attn.head_dim, dtype)
    del qkv
    q, k = attn.rotary_emb(positions, q, k)
    out = yield from _attention(attn, q, k, v, half)
    del q, k, v
    o = yield from _linear(attn.o_proj, out.float(), dtype)
    del out
    hidden, x = _stage_post_attn(o, hidden, layer.post_attention_layernorm.weight,
                                 layer.pre_feedforward_layernorm.weight, eps)
    del o
    gate_up = [(yield from _linear(layer.mlp.gate_up_proj, x, dtype))]
    del x
    down = yield from _linear(layer.mlp.down_proj, _stage_act(gate_up.pop(), dtype), dtype)
    hidden, x = _stage_post_mlp(down, hidden, layer.post_feedforward_layernorm.weight, eps)
    del down
    if per_layer_input is not None and layer.per_layer_input_gate is not None:
        gate = [(yield from _linear(layer.per_layer_input_gate, x, dtype))]
        del x
        contribution = yield from _linear(layer.per_layer_projection, _stage_ple(gate.pop(), per_layer_input), dtype)
        return _stage_post_ple(contribution, hidden, layer.post_per_layer_input_norm.weight, eps, layer.layer_scalar)
    return hidden * layer.layer_scalar


def _self_decoder(decoder: torch.nn.Module, input_ids: torch.Tensor | None, positions: torch.Tensor,
                  inputs_embeds: torch.Tensor | None, per_layer_inputs: torch.Tensor | None, half: _Half) -> Step:
    """Gemma4SelfDecoderLayers.forward for the tokens of half, as a coroutine."""
    s = slice(half.start, half.end)
    if inputs_embeds is not None:
        hidden = inputs_embeds[s]
        per_layer = decoder.project_per_layer_inputs(
            hidden, per_layer_inputs[s] if per_layer_inputs is not None else None
        )
    else:
        assert input_ids is not None
        hidden = decoder.embed_input_ids(input_ids[s])
        per_layer = decoder.project_per_layer_inputs(hidden, decoder.get_per_layer_inputs(input_ids[s]))
    # An inference tensor, like the outputs of the stages and of warmup()'s inputs: torch.compile guards on it
    hidden = hidden.clone()
    for idx, layer in enumerate(decoder.decoder_layers):
        layer_idx = idx + decoder.layer_idx_start
        layer_input = per_layer[:, layer_idx, :] if per_layer is not None else None
        hidden = yield from _layer(layer, positions[s], hidden, layer_input, half)
    return hidden, per_layer


def _collect(pending: Pending) -> Any:
    kind, ticket, cpu_work = pending
    if cpu_work is not None:
        cpu_work()
    if STATS:
        t = time.perf_counter()
        try:
            return _collect_now(kind, ticket)
        finally:
            _waited[0] += time.perf_counter() - t
    return _collect_now(kind, ticket)


def _collect_now(kind: str, ticket: int) -> Any:
    if kind == "linear":
        return torch.ops.frame_vk.linear_result(ticket)
    torch.ops.frame_vk.wait(ticket)
    return None


_calls = [0]


def run(decoder: torch.nn.Module, input_ids: torch.Tensor | None, positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None, per_layer_inputs: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The self-decoder's (hidden_states, per_layer_inputs) for a prompt chunk, with its two halves pipelined."""
    _calls[0] += 1
    if os.environ.get("FRAME_VK_PIPELINE_PROFILE") == "1" and _calls[0] == 2:
        with torch.profiler.profile() as prof:
            out = _run(decoder, input_ids, positions, inputs_embeds, per_layer_inputs)
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30), flush=True)
        return out
    return _run(decoder, input_ids, positions, inputs_embeds, per_layer_inputs)


def _run(decoder: torch.nn.Module, input_ids: torch.Tensor | None, positions: torch.Tensor,
         inputs_embeds: torch.Tensor | None, per_layer_inputs: torch.Tensor | None
         ) -> tuple[torch.Tensor, torch.Tensor | None]:
    t_start = time.perf_counter()
    _waited[0] = 0.0
    n = positions.shape[0]
    mid = max(128, n // 2 // 128 * 128)
    full: Any = get_forward_context().attn_metadata
    halves = [_Half(0, mid, _half_metadata(full, 0, mid)), _Half(mid, n, _half_metadata(full, mid, n))]
    coroutines = [_self_decoder(decoder, input_ids, positions, inputs_embeds, per_layer_inputs, h) for h in halves]
    results: list[Any] = [None, None]
    pending: list[Pending | None] = [None, None]
    try:
        # The first half's first GEMM, then the second's; then each resumes when its own GPU work is done.
        for i, co in enumerate(coroutines):
            try:
                pending[i] = next(co)
            except StopIteration as e:
                results[i] = e.value
        while any(p is not None for p in pending):
            for i, co in enumerate(coroutines):
                p = pending[i]
                if p is None:
                    continue
                pending[i] = None
                try:
                    pending[i] = co.send(_collect(p))
                except StopIteration as e:
                    results[i] = e.value
    finally:
        for p in pending:
            if p is not None:
                _collect(p)
    hidden = torch.cat([results[0][0], results[1][0]])
    per_layer = None if results[0][1] is None else torch.cat([results[0][1], results[1][1]])
    if STATS:
        print(f"frame_prefill: {n} tokens in {time.perf_counter() - t_start:.3f} s, waiting for the GPU "
              f"{_waited[0]:.3f} s, Vulkan work memory at most "
              f"{torch.ops.frame_vk.peak_scratch_bytes() / 2**20:.0f} MiB", flush=True)
    return hidden, per_layer
