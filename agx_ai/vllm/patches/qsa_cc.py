# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai patch: the sparse QSA attention of Qwen4Exp and its indexer's scores on CUDA cores for prefill (qsa_cc.cu).

On GPUs without tensor cores (Pascal), vLLM's Triton kernel runs its tl.dot as FMA loops: ~90 GFLOPS on the MX150,
0.38 s per QSA layer for a 1024-token prefill chunk of Qwen4-35B-A3B. Used by qsa_sparse_paged_attention()
(models/qwen4_exp/nvidia/ops/qsa.py) below sm_70 for an FP8 KV cache (raw bytes), head size 256 and 8 query heads
per KV head, from 16 query rows (decode keeps the Triton kernel and its split-K). VLLM_QSA_CUDA_CORE=0 turns it off.
The indexer's prefill scores likewise (index_logits(), from qsa_select_paged_prefill() in
models/qwen4_exp/nvidia/ops/qsa_indexer.py): Triton's kernel takes 8-row tiles on Pascal, which read every compressed
key again for every 8 rows (from RAM with kv_cache_host). VLLM_QSA_INDEX_CUDA_CORE=0 turns that off.
Compiled on first use with torch's JIT extension loader (cached in TORCH_EXTENSIONS_DIR).
"""

import logging
import os
from pathlib import Path
import threading

import torch
from vllm.logger import init_logger

logger: logging.Logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_QSA_CUDA_CORE", "1") == "1"
INDEX_ENABLED = os.environ.get("VLLM_QSA_INDEX_CUDA_CORE", "1") == "1"
MIN_ROWS = 16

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
            logger.info("Compiling the CUDA-core QSA attention kernel for sm_%s (cached in TORCH_EXTENSIONS_DIR)", arch)
            _ext = load(
                name=f"agx_qsa_cc_sm{arch}",
                sources=[str(Path(__file__).resolve().parent / "qsa_cc.cu")],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            )
    return _ext


def supported(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Whether the kernel takes these arguments of qsa_sparse_paged_attention()."""
    return (
        ENABLED
        and q.shape[0] >= MIN_ROWS
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] < 7
        and q.dtype == torch.float16
        and k_cache.dtype == torch.uint8
        and q.shape[2] == 256
        and k_cache.shape[3] == 256
        and q.shape[1] == 8 * k_cache.shape[2]
        and not torch.cuda.is_current_stream_capturing()
    )


def attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    stage: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Write sigmoid(gate) * attention to out, like the single-split path of the Triton kernel.

    stage: (staged_k, staged_v, stage_map), GPU copies of some pages and, per request and logical page, the copy's
    index or -1 to read the page from the cache (agx_stage_host_kv in models/qwen4_exp/nvidia/ops/qsa.py).
    """
    global _logged
    if not _logged:
        logger.info("Using the CUDA-core QSA attention kernel for prefill (qsa_cc)")
        _logged = True
    staged_k, staged_v, stage_map = stage if stage is not None else (None, None, None)
    _load().qsa_cc(
        q, k_cache, v_cache, indices, block_table, token_to_req, gate, out, softmax_scale * 1.4426950408889634,
        output_scale, staged_k, staged_v, stage_map,
    )


def index_supported(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Whether index_logits() takes these arguments of qsa_select_paged_prefill(): FP16, 4 heads x 128, below sm_70."""
    return (
        INDEX_ENABLED
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] < 7
        and q.dtype == torch.float16
        and k_cache.dtype == torch.float16
        and q.dim() == 3
        and q.shape[1:] == (4, 128)
        and k_cache.dim() == 4
        and k_cache.shape[2:] == (1, 128)
        and q.stride(2) == 1
        and q.stride(0) % 8 == 0
        and q.stride(1) % 8 == 0
        and not torch.cuda.is_current_stream_capturing()
    )


def stage_index_keys(k_cache: torch.Tensor, page_table: torch.Tensor, pages: int) -> torch.Tensor:
    """The compressed keys of the first `pages` logical pages of each request, contiguous on the GPU: [R, cols, 128]."""
    idx = page_table[:, :pages].clamp(0, k_cache.shape[0] - 1).long()
    return k_cache[idx].reshape(page_table.shape[0], pages * k_cache.shape[1], k_cache.shape[3])


def index_logits(
    q: torch.Tensor,
    keys: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    query_offset: int,
    num_rows: int,
    max_query_len: int,
) -> None:
    """The indexer's prefill scores, as _qsa_mqa_paged_prefill_kernel.

    logits[r - query_offset, c] = sum_h relu(q[r, h] . keys[request, c]) for c < visible_blocks[r] (other columns are
    not written).
    """
    global _logged_index
    if not _logged_index:
        logger.info("Using the CUDA-core QSA indexer kernel for prefill (qsa_idx_logits)")
        _logged_index = True
    _load().qsa_idx_logits(
        q, keys, query_start_loc.int().contiguous(), visible_blocks, logits, query_offset, num_rows, max_query_len
    )


_logged_index = False
