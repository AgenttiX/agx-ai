# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai patch: paged attention over the int8 per-token-head KV cache on CUDA cores (attn_i8.cu next to this file).

For NVIDIA GPUs whose tensor cores are missing or slow, e.g. the T550 (TU117, sm_75): Triton's tl.dot compiles to
mma.sync, which runs there at ~0.4 TFLOPS, while this kernel uses dp4a for Q K^T and FP32 or FP16 FMAs for P V.
Opt-in with VLLM_CUDA_CORE_ATTN=1; unified_attention() of the Triton backend calls it for the cases it supports (int8
per-token-head KV cache, FP16 queries, head size 256 or 512, causal attention with an optional sliding window, no
softcap, sinks, ALiBi or multimodal prefix) and falls back to the Triton kernel otherwise. Compiled on first use with
torch's JIT extension loader (cached in TORCH_EXTENSIONS_DIR).
"""

import logging
import os
from pathlib import Path
import threading

import torch
from vllm.logger import init_logger

logger: logging.Logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_CUDA_CORE_ATTN", "0") == "1"
# Key segments per query tile for decoding (few query tokens), combined by a second kernel: a single sequence then
# still fills the GPU. Fixed, so that the launch is the same for every step of a CUDA graph.
DECODE_SEGMENTS = int(os.environ.get("VLLM_CUDA_CORE_ATTN_SEGMENTS", "16"))
DECODE_MAX_QUERY_LEN = 8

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
            logger.info("Compiling the CUDA-core attention kernel for sm_%s (cached in TORCH_EXTENSIONS_DIR)", arch)
            _ext = load(
                name=f"agx_attn_i8_sm{arch}",
                sources=[str(Path(__file__).resolve().parent / "attn_i8.cu")],
                extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            )
    return _ext


def supported(q: torch.Tensor, k: torch.Tensor, head_size: int, int8_per_token_head: bool, causal: bool,
              window_size: tuple[int, int] | None, softcap: float, **unsupported: object) -> bool:
    """Whether the kernel supports these arguments of unified_attention() (any unsupported feature set: no)."""
    if not (ENABLED and int8_per_token_head and causal is True and not softcap):
        return False
    if any(v is not None and v is not False for v in unsupported.values()):
        return False
    if q.dtype != torch.float16 or head_size not in (256, 512):
        return False
    if window_size is not None and window_size[1] not in (0, -1):
        return False
    groups = q.shape[1] // k.shape[2]
    return (32 if head_size == 512 else 64) % groups == 0


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, cu_seqlens_q: torch.Tensor,
              max_seqlen_q: int, seqused_k: torch.Tensor, block_table: torch.Tensor, softmax_scale: float,
              window_size: tuple[int, int] | None, k_scale_cache: torch.Tensor | None,
              v_scale_cache: torch.Tensor | None) -> None:
    """The attention of the queries q over the paged int8 KV cache into out."""
    global _logged
    if not _logged:
        logger.info("Using the CUDA-core attention kernel (attn_i8)")
        _logged = True
    window_left = window_size[0] if window_size is not None else -1
    nseg = DECODE_SEGMENTS if max_seqlen_q <= DECODE_MAX_QUERY_LEN else 1
    _load().attn_i8(q, k, v, k_scale_cache, v_scale_cache, out, cu_seqlens_q, seqused_k, block_table,
                    float(softmax_scale), int(window_left), int(nseg), int(max_seqlen_q))
