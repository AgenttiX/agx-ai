# SPDX-License-Identifier: Apache-2.0
"""agx-ai: Qwen4's QSA sparse paged attention on Intel GPUs without XMX (qsa.cl).

vLLM's Triton kernels (models/qwen4_exp/{amd,xpu}/ops/qsa.py) run their tl.dot as slow loops on Meteor Lake's iGPU: 64 s
of a 78 s prefill step of 2048 tokens of Qwen4-35B-A3B. Qwen4ExpQSAImpl.attend of the XPU implementation calls
sparse_paged_attention() (vllm-intel-qwen4.patch), which runs qsa.cl for at least MIN_ROWS query rows and returns False
otherwise (the Triton kernel then runs). index_scores() computes the scores of the QSA indexer (qsa_index.cl).
"""

import os

import torch

from . import ocl

ENABLED = os.environ.get("VLLM_XPU_OCL_QSA", "1") == "1"
MIN_ROWS = int(os.environ.get("VLLM_XPU_OCL_QSA_MIN_ROWS", "1"))
# Subgroups of 16 per work-group: keys per tile = 16 * NSG.
NSG = int(os.environ.get("VLLM_XPU_OCL_QSA_NSG", "8"))
# Build options: 256 registers per thread (2048 rows: 77 instead of 89 ms per layer with 8 subgroups; 4 subgroups: 101,
# 16: 125 ms).
BUILD_OPTIONS: str = os.environ.get("VLLM_XPU_OCL_QSA_OPTIONS", "-cl-intel-256-GRF-per-thread")


# The conversion of FP8 keys: "half" (bit operations to half2; 2048 rows: 86-94 ms per layer) or "lut" (a table in
# local memory: 97-101 ms; BF16: 82 ms). Decoding: 1.27-1.35 ms either way, BF16 1.37 ms.
FP8_KEYS: str = os.environ.get("VLLM_XPU_OCL_QSA_FP8_KEYS", "half")
# The cache dtypes: BF16, or FP8 e4m3 bytes (kv-cache-dtype fp8 with unit scales).
_FP8 = (torch.float8_e4m3fn, torch.uint8)


def supported(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, indices: torch.Tensor) -> bool:
    """Whether sparse_paged_attention() can run these shapes (q [rows, heads, HD], caches [blocks, page, kv, HD])."""
    if not (ENABLED and q.device.type == "xpu" and q.dim() == 3 and k_cache.dim() == 4):
        return False
    hd = q.shape[2]
    # Elements per 16-byte load of K.
    per_load = 16 if k_cache.dtype in _FP8 else 8
    return (
        q.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, *_FP8)
        and q.shape[0] >= MIN_ROWS
        and q.shape[1] % k_cache.shape[2] == 0
        and k_cache.shape[3] == hd
        and hd % (NSG * 16) == 0
        and q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
        and k_cache.stride(2) % per_load == 0
        and k_cache.stride(1) % per_load == 0
        and k_cache.stride(0) % per_load == 0
        and k_cache.data_ptr() % 16 == 0
        and indices.dtype == torch.int32
        and indices.stride(1) == 1
    )


def sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    positions: torch.Tensor | None = None,
    compress_ratio: int = 0,
    output_gate: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> bool:
    """Write the attention of q over its selected K/V rows to out, as vLLM's qsa_sparse_paged_attention().

    :param q: the queries [rows, heads, HD] (BF16)
    :param k_cache: the keys [blocks, page size, KV heads, HD] (a strided view of the paged cache; BF16, or FP8
        e4m3 with unit scales)
    :param v_cache: the values, like k_cache
    :param indices: the selected logical token positions of each row [rows, top-k] (int32, -1: none), or with
        positions, the IDs of its selected compressed blocks [rows, block top-k] (valid ones first)
    :param block_table: the pages of each request [requests, pages] (int32)
    :param token_to_req: the request of each row [rows] (int32)
    :param out: the output [rows, heads, HD] (BF16)
    :param positions: each row's position [rows] (int64); it attends the tokens of its selected blocks and of the open
        one
    :param compress_ratio: the tokens per compressed block (with positions)
    :param output_gate: the logits of the gate, whose sigmoid multiplies the output [rows, heads * HD] (BF16; with
        positions)
    :param k_scale: the scale of FP8 keys (None: 1)
    :param v_scale: the scale of FP8 values (None: 1)
    :return: whether it ran (False: unsupported, nothing written)
    """
    if not supported(q, k_cache, v_cache, indices) or k_scale not in (None, 1.0) or v_scale not in (None, 1.0):
        return False
    rows, heads, hd = q.shape
    kv_heads = k_cache.shape[2]
    group = heads // kv_heads
    fp8 = (" -DFP8_HALF" if FP8_KEYS == "half" else " -DFP8") if k_cache.dtype in _FP8 else ""
    blocks: list[torch.Tensor | int] = []
    if positions is not None:
        if output_gate is None or compress_ratio <= 0:
            raise ValueError("QSA block IDs need the compression ratio and the output gate")
        if positions.dtype != torch.int64 or positions.stride(0) != 1 or output_gate.dtype != torch.bfloat16:
            return False
        gate = output_gate.view(rows, heads, hd)
        blocks = [positions, gate, gate.stride(0), gate.stride(1), compress_ratio]
    options = f"-DNSG={NSG} -DG={group} -DHD={hd}{fp8}{' -DBLOCKS' if blocks else ''} {BUILD_OPTIONS}".strip()
    k_id = ocl.kernel("qsa.cl", "qsa_sparse", options)
    local = NSG * 16
    ocl.launch(
        k_id,
        [rows * local, kv_heads],
        [local, 1],
        [q, k_cache, v_cache, indices, block_table, token_to_req, out,
         q.stride(0), q.stride(1),
         k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
         v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
         indices.stride(0), block_table.stride(0),
         out.stride(0), out.stride(1),
         indices.shape[1], k_cache.shape[1], block_table.shape[1], k_cache.shape[0], block_table.shape[0],
         hd**-0.5 * 1.4426950408889634, *blocks],
    )
    return True


# Query rows per work-group of qsa_index.cl: up to 4 rows (decoding), and for prompts.
INDEX_ROWS = int(os.environ.get("VLLM_XPU_OCL_QSA_INDEX_ROWS", "8"))


def index_scores(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    query_len: int,
    query_start_loc: torch.Tensor | None = None,
    query_offset: int = 0,
) -> bool:
    """Write the QSA indexer's scores of the visible compressed keys to logits (qsa_index.cl).

    :param q: the queries of all rows [rows, heads, HD] (BF16)
    :param k_cache: the compressed keys [blocks, page size, 1, HD] (BF16)
    :param page_table: the pages of each request [requests, pages] (int32)
    :param visible_blocks: the number of keys that each row can select [rows] (int32)
    :param logits: the scores [scored rows, columns] (float32); the columns that a row cannot select are not written
    :param query_len: the rows of each request, or with query_start_loc, the most rows of a request
    :param query_start_loc: the first row of each request and the end [requests + 1] (int32)
    :param query_offset: the first of the scored rows
    :return: whether it ran (False: unsupported, nothing written)
    """
    hd = q.shape[2]
    rows, width = logits.shape
    if not (
        ENABLED and q.device.type == "xpu" and q.dtype == k_cache.dtype == torch.bfloat16 and hd % 8 == 0
        and q.stride(2) == k_cache.stride(3) == 1 and k_cache.stride(0) % 8 == k_cache.stride(1) % 8 == 0
        and k_cache.data_ptr() % 16 == 0 and page_table.dtype == visible_blocks.dtype == torch.int32
        and page_table.stride(1) == 1 and visible_blocks.stride(0) == 1
        and (query_start_loc is None or (query_start_loc.dtype == torch.int32 and query_start_loc.stride(0) == 1))
    ):
        return False
    tile = INDEX_ROWS if rows > 4 else rows
    options = f"-DNSG={NSG} -DR={tile} -DH={q.shape[1]} -DHD={hd} {BUILD_OPTIONS}".strip()
    local = NSG * 16
    ocl.launch(
        ocl.kernel("qsa_index.cl", "qsa_scores", options),
        [-(-width // local) * local, -(-min(rows, query_len) // tile), page_table.shape[0]],
        [local, 1, 1],
        [q, k_cache, page_table, query_start_loc, visible_blocks, logits,
         q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), page_table.stride(0), logits.stride(0),
         rows, query_offset, query_len, k_cache.shape[1], page_table.shape[1], width],
    )
    return True
