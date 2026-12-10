# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai patch: the Gated DeltaNet prefill as a recurrence on CUDA cores (gdn_rec.cu next to this file).

For GPUs without tensor cores, e.g. Pascal: FLA's chunked algorithm is built from Triton's tl.dot, which compiles to
slow FMA loops there (the MX150 ran the 30 Gated DeltaNet layers of Qwen3.6-35B-A3B at ~100-200 tokens/s, and
autotuning them took ~12 min on the first start). Opt-in with VLLM_GDN_RECURRENT_PREFILL=1; the FLA/Triton backend of
ChunkGatedDeltaRule (model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py) calls it for the cases it supports
(fp16, head sizes 128, varlen batch, q and k already normalized) and falls back to FLA otherwise. Compiled on first
use with torch's JIT extension loader (cached in TORCH_EXTENSIONS_DIR).

It also emits vLLM's internal prefill checkpoints (the state after a given number of tokens of each sequence), which
FlashInfer's GDN prefill does on Hopper and newer GPUs: with prefix caching (mamba_cache_mode 'align'), the scheduler
otherwise ends a prefill chunk at the last block boundary before the end of the prompt, which costs a chunk more for
about half of all prompt lengths (CHECKPOINTS; ../../../vllm/v0.34.patch, qwen_gdn_linear_attn.py).
"""

import logging
import os
from pathlib import Path
import threading

import torch
from vllm.logger import init_logger

logger: logging.Logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_GDN_RECURRENT_PREFILL", "0") == "1"
# Value columns of the state per thread block (16 or 32)
VB = int(os.environ.get("VLLM_GDN_RECURRENT_PREFILL_VB", "32"))
# The internal prefill checkpoints (see above); 0 for the split prefill of vLLM.
CHECKPOINTS = ENABLED and os.environ.get("VLLM_GDN_RECURRENT_PREFILL_CHECKPOINTS", "1") == "1"

_ext = None
_logged = False
_lock = threading.Lock()


def _load():
    """The compiled kernel (compiled on the first call)."""
    global _ext
    with _lock:
        if _ext is None:
            from torch.utils.cpp_extension import load

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
            logger.info("Compiling the recurrent Gated DeltaNet prefill kernel for sm_%s (cached in "
                        "TORCH_EXTENSIONS_DIR)", arch)
            _ext = load(
                name=f"agx_gdn_rec_sm{arch}",
                sources=[str(Path(__file__).resolve().parent / "gdn_rec.cu")],
                extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            )
    return _ext


def supported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, initial_state: torch.Tensor | None,
              cu_seqlens: torch.Tensor | None, use_qk_l2norm_in_kernel: bool) -> bool:
    """Whether the kernel supports these arguments of chunk_gated_delta_rule()."""
    return (
        ENABLED
        and not use_qk_l2norm_in_kernel
        and cu_seqlens is not None
        and initial_state is not None
        and q.dim() == 4 and q.shape[0] == 1
        and q.dtype == k.dtype == v.dtype == torch.float16
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
        and v.shape[2] % q.shape[2] == 0
    )


def chunk_gated_delta_rule(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                           initial_state: torch.Tensor, cu_seqlens: torch.Tensor, scale: float | None = None,
                           core_attn_out: torch.Tensor | None = None, checkpoint_offsets: torch.Tensor | None = None,
                           state_checkpoints: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(o [1, T, HV, V], final states [N, HV, V, K] fp32) like FLA's chunk_gated_delta_rule.

    With checkpoint_offsets (int32 [N], 0 for none), the state after that many tokens of each sequence also goes into
    state_checkpoints ([>= N, HV, V, K] fp32).
    """
    global _logged
    if not _logged:
        logger.info("Using the recurrent Gated DeltaNet prefill kernel (gdn_rec)")
        _logged = True
    q3, k3, v3 = q[0], k[0], v[0]
    if q3.stride(-1) != 1 or q3.stride(-2) != q3.shape[-1]:
        q3 = q3.contiguous()
    if k3.stride(-1) != 1 or k3.stride(-2) != k3.shape[-1]:
        k3 = k3.contiguous()
    if v3.stride(-1) != 1 or v3.stride(-2) != v3.shape[-1]:
        v3 = v3.contiguous()
    T, HV, V = v3.shape
    # The output straight into core_attn_out (the rows of the prefill tokens) where it has the layout of o
    if (core_attn_out is not None and core_attn_out.is_contiguous() and core_attn_out.dtype == v.dtype
            and core_attn_out.numel() == T * HV * V):
        o, in_place = core_attn_out.view(1, T, HV, V), True
    else:
        o, in_place = torch.empty((1, T, HV, V), dtype=v.dtype, device=v.device), False
    h0 = initial_state.float().contiguous()
    ht = torch.empty_like(h0)
    if checkpoint_offsets is not None:
        assert state_checkpoints is not None
        assert state_checkpoints.dtype == torch.float32
        checkpoint_offsets = checkpoint_offsets.to(torch.int32).contiguous()
    _load().gdn_rec(q3, k3, v3, g.reshape(T, HV).float().contiguous(), beta.reshape(T, HV).float().contiguous(), h0,
                    ht, o, cu_seqlens.to(torch.int32), float(scale if scale is not None else q.shape[-1] ** -0.5),
                    VB, checkpoint_offsets, state_checkpoints if checkpoint_offsets is not None else None)
    if core_attn_out is not None and not in_place:
        core_attn_out.reshape(-1)[: o.numel()].copy_(o.reshape(-1))
    return o, ht
