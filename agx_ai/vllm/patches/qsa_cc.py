# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai patch: the sparse QSA attention of Qwen4Exp and its indexer's scores on CUDA cores for prefill (qsa_cc.cu).

On GPUs without tensor cores (Pascal), vLLM's Triton kernel runs its tl.dot as FMA loops: ~90 GFLOPS on the MX150,
0.38 s per QSA layer for a 1024-token prefill chunk of Qwen4-35B-A3B. Likewise on the Turing GPUs without tensor
cores (TU116/TU117, e.g. the T550): 410 instead of 64 ms per layer for a 2176-token chunk over 2048 selected keys.
Used by qsa_sparse_paged_attention() (models/qwen4_exp/nvidia/ops/qsa.py) below sm_70 and on those Turing GPUs (by
name, _NO_TENSOR_CORES) for an FP8 KV cache (raw bytes), head size 256 and 8 query heads per KV head.
Fewer than 16 query rows (decode) split their keys over several warps (VLLM_QSA_CC_SPLITS; 2026-12-22): one row on the
T550 in 0.044 instead of Triton's 0.167 ms per layer. With FP8 only on sm_70+ (Pascal keeps Triton's kernel and its
split-K, as it was not measured there). VLLM_QSA_CUDA_CORE=0 turns it off, =2 forces it on any GPU.
On sm_70+, its products in FP16 with half2 FMAs and 4 of the 8 query heads per warp (VLLM_QSA_CC_VARIANT, default 3
there and 0 below; see qsa_cc.cu): 55 instead of 62 ms per layer on the T550.
The indexer's prefill scores likewise (index_logits(), from qsa_select_paged_prefill() in
models/qwen4_exp/nvidia/ops/qsa_indexer.py): Triton's kernel takes 8-row tiles on Pascal, which read every compressed
key again for every 8 rows (from RAM with kv_cache_host). VLLM_QSA_INDEX_CUDA_CORE=0 turns that off. It also reads
FP8 keys (indexer_kv_dtype "fp8", written as E4M3 bytes by qsa_indexer.py below sm_89; 2026-12-21).
An NVFP4 KV cache (Qwen4's QAT format, kv-cache-dtype nvfp4; 2026-12-20): store_nvfp4() writes it and attention()
reads it, at any number of rows and in CUDA graphs (vLLM's Triton kernel reads it only on sm_89+ through FlashInfer).
Compiled on first use with torch's JIT extension loader (cached in TORCH_EXTENSIONS_DIR).
"""

from functools import cache
import logging
import os
from pathlib import Path
import re
import threading

import torch
from vllm.logger import init_logger

logger: logging.Logger = init_logger(__name__)

_MODE = os.environ.get("VLLM_QSA_CUDA_CORE", "1")
ENABLED = _MODE in ("1", "2")
# Turing GPUs without tensor cores (TU116, TU117): GeForce GTX 16x0, MX450/MX550, and the T400-T1200 workstation GPUs.
_NO_TENSOR_CORES = re.compile(r"GTX 16\d0|MX[45]50|\bT(400|500|550|600|1000|1200)\b")
INDEX_ENABLED = os.environ.get("VLLM_QSA_INDEX_CUDA_CORE", "1") == "1"
MIN_ROWS = 16
# The kernel's variant (qsa_cc.cu): bit 0 half2 products, bit 1 four heads per warp, bit 2 prefetch; -1: the default.
_VARIANT = int(os.environ.get("VLLM_QSA_CC_VARIANT", "-1"))
# Fewer than MIN_ROWS rows (decode): the warps per row and head group that share its keys (1-32; 0: by the rows).
_SPLITS = int(os.environ.get("VLLM_QSA_CC_SPLITS", "0"))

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


@cache
def cuda_cores_only(index: int) -> bool:
    """Whether the GPU has no tensor cores for Triton's tl.dot: below sm_70, or a Turing GPU of _NO_TENSOR_CORES."""
    major, minor = torch.cuda.get_device_capability(index)
    if major < 7 or _MODE == "2":
        return True
    return (major, minor) == (7, 5) and _NO_TENSOR_CORES.search(torch.cuda.get_device_name(index)) is not None


def _device_index(t: torch.Tensor) -> int:
    return t.device.index if t.device.index is not None else torch.cuda.current_device()


NVFP4_ROW = 256 // 2 + 256 // 16  # bytes per head and token of an NVFP4 K or V row (head size 256)


def supported_nvfp4(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Whether attention() takes an NVFP4 cache: any number of rows, also in CUDA graphs (no other kernel reads it)."""
    return (
        q.is_cuda
        and cuda_cores_only(_device_index(q))
        and q.dtype == torch.float16
        and k_cache.dtype == torch.uint8
        and q.shape[2] == 256
        and k_cache.shape[3] == NVFP4_ROW
        and q.shape[1] == 8 * k_cache.shape[2]
    )


def store_nvfp4(x: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor) -> None:
    """Write K or V rows x [rows, heads, 256] fp16 to an NVFP4 cache [blocks, page, heads, 144] at slots (< 0: skip)."""
    _load().qsa_store_nvfp4(x, slots, cache)


def supported(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Whether the kernel takes these arguments of qsa_sparse_paged_attention()."""
    if k_cache.dim() == 4 and k_cache.shape[3] == NVFP4_ROW:
        return supported_nvfp4(q, k_cache)
    if not ENABLED or not q.is_cuda:
        return False
    if q.shape[0] < MIN_ROWS:
        # Decode: with split keys, also in CUDA graphs.
        if torch.cuda.get_device_capability(q.device)[0] < 7:
            return False
    elif torch.cuda.is_current_stream_capturing():
        return False
    return (
        cuda_cores_only(_device_index(q))
        and q.dtype == torch.float16
        and k_cache.dtype == torch.uint8
        and q.shape[2] == 256
        and k_cache.shape[3] == 256
        and q.shape[1] == 8 * k_cache.shape[2]
    )


def _variant(q: torch.Tensor) -> int:
    if _VARIANT >= 0:
        return _VARIANT
    return 3 if torch.cuda.get_device_capability(q.device)[0] >= 7 else 0


def _splits(rows: int) -> int:
    """The splits of the keys: for a few rows, one warp per head group would leave most of the GPU idle."""
    if rows >= MIN_ROWS:
        return 1
    if _SPLITS > 0:
        return _SPLITS
    return {1: 32, 2: 16}.get(rows, 8)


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
    positions: torch.Tensor | None = None,
    compress_ratio: int = 0,
) -> None:
    """Write sigmoid(gate) * attention to out, like the single-split path of the Triton kernel.

    stage: (staged_k, staged_v, stage_map), GPU copies of some pages and, per request and logical page, the copy's
    index or -1 to read the page from the cache (agx_stage_host_kv in models/qwen4_exp/nvidia/ops/qsa.py).
    indices: with positions (the rows' query positions), the selected blocks of compress_ratio tokens (vLLM v0.36.0),
    whose tokens and those of the query's own incomplete block are attended; without, the packed tokens of v0.35.0.
    """
    global _logged
    if not _logged:
        logger.info("Using the CUDA-core QSA attention kernel (qsa_cc)")
        _logged = True
    staged_k, staged_v, stage_map = stage if stage is not None else (None, None, None)
    _load().qsa_cc(
        q, k_cache, v_cache, indices, block_table, token_to_req, gate, out, softmax_scale * 1.4426950408889634,
        output_scale, staged_k, staged_v, stage_map, _variant(q), _splits(q.shape[0]), positions, compress_ratio,
    )


def index_supported(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Whether index_logits() takes these arguments of qsa_select_paged_prefill().

    FP16 queries, FP16 or FP8 (E4M3) keys, 4 heads x 128, below sm_70.
    """
    return (
        INDEX_ENABLED
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] < 7
        and q.dtype == torch.float16
        and k_cache.dtype in (torch.float16, torch.float8_e4m3fn, torch.uint8)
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
    """The compressed keys of the first `pages` logical pages of each request, contiguous on the GPU: [R, cols, 128].

    FP8 keys as their bytes.
    """
    if k_cache.dtype == torch.float8_e4m3fn:
        k_cache = k_cache.view(torch.uint8)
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
