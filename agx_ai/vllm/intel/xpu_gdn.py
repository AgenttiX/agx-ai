# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLW0603  (module state: log once)
"""agx-ai: the Gated DeltaNet layers of Qwen3.5/3.6 for Intel GPUs without XMX (gdn.cl), called by vLLM's XPU path.

On GPUs without XMX/DPAS (e.g. Meteor Lake's Xe-LPG), FLA's chunked prefill is built from Triton's tl.dot, which
compiles to slow FMA loops there, and the SYCL GDN op of vllm-xpu-kernels is not built for them. gdn.cl runs the
recurrence token by token in FP32 registers, for prefill and decoding alike, with the L2 norms of q and k and the
gating fused, and the SSM state read from and written to vLLM's state cache in place. The causal conv1d stays
vLLM's Triton kernel in prefill; in decoding, gdn.cl fuses its update (VLLM_XPU_OCL_GDN_FUSE_CONV=1, the
default). Enabled with VLLM_XPU_OCL_GDN=1 (the default on XPU in this image); unsupported cases (speculative
decoding, other head sizes or dtypes) fall back to the Triton path of QwenGatedDeltaNetAttention._forward_core().
"""

import logging
import os
from typing import Any

import torch
from vllm.logger import init_logger

from . import ocl

logger: logging.Logger = init_logger(__name__)
_logged = False
ENABLED = os.environ.get("VLLM_XPU_OCL_GDN", "1") == "1"
SG = 8  # lanes per subgroup in gdn.cl (one value column each)
# Work-group size in lanes (any multiple of SG; the kernel shares nothing within a work-group).
WG = int(os.environ.get("VLLM_XPU_OCL_GDN_WG", "64"))
# Fuse the conv1d update into gdn.cl when decoding: saves a kernel per layer and step (each kernel costs ~40 us of
# GPU time on the Meteor Lake iGPU even without work, with the batched command lists of this image).
FUSE_CONV = os.environ.get("VLLM_XPU_OCL_GDN_FUSE_CONV", "1") == "1"
HEAD = 128


def supported(mixed_qkv: torch.Tensor, ssm_state: torch.Tensor, head_k_dim: int, head_v_dim: int,
              spec: bool) -> bool:
    """Whether gdn.cl supports this layer and batch."""
    ok = (ENABLED and not spec and mixed_qkv.device.type == "xpu" and mixed_qkv.dtype == torch.float16
          and head_k_dim == HEAD and head_v_dim == HEAD and ssm_state.dtype in (torch.float16, torch.float32)
          and ssm_state.shape[-2:] == (HEAD, HEAD) and ssm_state[0].is_contiguous())
    global _logged
    if not _logged:
        _logged = True
        logger.info("Gated DeltaNet: %s", "OpenCL C (gdn.cl)" if ok else
                    f"Triton (gdn.cl unsupported: spec {spec}, {mixed_qkv.dtype}, heads {head_k_dim} {head_v_dim}, "
                    f"state {ssm_state.dtype} {tuple(ssm_state.shape)} {ssm_state.stride()})")
    return ok


def _opts(state: torch.Tensor, wgc: int = 0) -> str:
    return ("-cl-intel-256-GRF-per-thread" + (" -DSTATE_F32" if state.dtype == torch.float32 else "")
            + (f" -DCONV -DWGC={wgc}" if wgc else ""))


def conv_fusable(layer: Any, conv_state: torch.Tensor, num_k_heads: int, num_v_heads: int) -> bool:
    """Whether gdn.cl can fuse the conv1d update of this layer (decoding)."""
    w = layer.conv1d.weight
    return (FUSE_CONV and layer.activation in ("silu", "swish") and w.dtype == torch.float16 and w.shape[-1] == 4
            and w.is_contiguous() and conv_state.dtype == torch.float16 and num_v_heads % num_k_heads == 0
            and num_v_heads // num_k_heads * HEAD <= 512
            and (layer.conv1d.bias is None or layer.conv1d.bias.dtype == torch.float16))


def recurrence(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor,
               out: torch.Tensor, state: torch.Tensor, cu_seqlens: torch.Tensor, state_idx: torch.Tensor,
               has_init: torch.Tensor | None, num_k_heads: int, scale: float, num_seqs: int,
               conv: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None = None) -> None:
    """The gated delta rule over the varlen batch: out [T, HV, V] and the state lines of the sequences in place.

    x: [T, 2 H K + HV V] fp16 (the conv1d output), a, b: [T, HV] fp16, A_log, dt_bias: [HV] fp32,
    state: [lines, HV, V, K] (strided lines: vLLM keeps the conv state in the same blocks), cu_seqlens: [num_seqs + 1]
    int32, state_idx: [num_seqs] int32, has_init: [num_seqs] bool or None (all sequences continue their state).
    """
    hv = a.shape[1]
    assert x.stride(1) == 1, x.stride()
    assert a.stride(1) == 1, a.stride()
    assert b.stride(1) == 1, b.stride()
    assert out.is_contiguous()
    assert cu_seqlens.dtype == torch.int32, cu_seqlens.dtype
    assert state_idx.dtype == torch.int32, state_idx.dtype
    if num_seqs == 0:
        return
    args = [x, x.stride(0), a, a.stride(0), b, b.stride(0), A_log, dt_bias, out, state, state.stride(0), cu_seqlens,
            state_idx, state_idx.stride(0), has_init, num_k_heads, hv, float(scale)]
    wg = WG
    if conv is not None:
        w, bias, cs = conv
        wg = hv // num_k_heads * HEAD  # a work-group per key head
        args += [w, bias, cs, *cs.stride()]
    ocl.launch(ocl.kernel("gdn.cl", "gdn_rec", _opts(state, wg if conv is not None else 0)),
               [hv * HEAD, num_seqs], [wg, 1], args)


def _params(layer: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """A_log and dt_bias of the layer as contiguous fp32 (cached on the layer)."""
    p = getattr(layer, "agx_gdn_params", None)
    if p is None:
        p = (layer.A_log.detach().float().contiguous(), layer.dt_bias.detach().float().contiguous())
        layer.agx_gdn_params = p
    return p


def forward_core(layer: Any, mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor, core_attn_out: torch.Tensor,
                 attn_metadata: Any, conv_state: torch.Tensor, ssm_state: torch.Tensor,
                 causal_conv1d_fn: Any, causal_conv1d_update: Any) -> None:
    """QwenGatedDeltaNetAttention._forward_core() without speculative decoding: conv1d (Triton) and gdn.cl."""
    md = attn_metadata
    n_tok = md.num_actual_tokens
    mixed_qkv = mixed_qkv[:n_tok]
    a = a[:n_tok]
    b = b[:n_tok]
    conv_w = layer.conv1d.weight.view(layer.conv1d.weight.size(0), layer.conv1d.weight.size(2))
    idx = md.non_spec_state_indices_tensor
    num_seqs = md.num_prefills + md.num_decodes
    if md.num_prefills > 0:
        x = causal_conv1d_fn(mixed_qkv.transpose(0, 1), conv_w, layer.conv1d.bias, activation=layer.activation,
                             conv_states=conv_state, has_initial_state=md.has_initial_state, cache_indices=idx,
                             query_start_loc=md.non_spec_query_start_loc, metadata=md).transpose(0, 1)
        has_init = md.has_initial_state
        conv = None
    else:
        hk = layer.num_k_heads // layer.tp_size
        if md.num_decode_tokens == md.num_decodes and conv_fusable(layer, conv_state, hk, a.shape[1]):
            x, conv = mixed_qkv, (conv_w, layer.conv1d.bias, conv_state)
        else:
            x = causal_conv1d_update(mixed_qkv, conv_state, conv_w, layer.conv1d.bias, layer.activation,
                                     conv_state_indices=idx[:n_tok], validate_data=False)
            conv = None
        has_init = None
    A_log, dt_bias = _params(layer)
    cu = md.non_spec_query_start_loc
    if cu.dtype != torch.int32:
        cu = cu.to(torch.int32)
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    recurrence(x, a, b, A_log, dt_bias, core_attn_out[:n_tok], ssm_state, cu, idx, has_init,
               layer.num_k_heads // layer.tp_size, layer.head_k_dim**-0.5, num_seqs, conv)
