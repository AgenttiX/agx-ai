# SPDX-License-Identifier: Apache-2.0
"""agx-ai: Qwen4's QSA sparse paged attention on Intel GPUs without XMX (qsa.cl).

vLLM's Triton kernels (models/qwen4_exp/{amd,xpu}/ops/qsa.py) run their tl.dot as slow loops on Meteor Lake's iGPU: 64 s
of a 78 s prefill step of 2048 tokens of Qwen4-35B-A3B. Qwen4ExpQSAImpl.attend of the XPU implementation calls
sparse_paged_attention() (vllm-intel-qwen4.patch), which runs qsa.cl for at least MIN_ROWS query rows and returns False
otherwise (the Triton kernel then runs). index_scores() computes the scores of the QSA indexer (qsa_index.cl).
The cache is BF16, FP8 e4m3 or NVFP4 (kv-cache-dtype nvfp4); store_nvfp4() writes an NVFP4 one (qsa_ops.cl).
"""

import os

import torch

from . import ocl

ENABLED = os.environ.get("VLLM_XPU_OCL_QSA", "1") == "1"
MIN_ROWS = int(os.environ.get("VLLM_XPU_OCL_QSA_MIN_ROWS", "1"))
# A work-group: PARTS parts (SP in qsa.cl) of NSG subgroups of 16, which share the selected tokens of a query row
# (keys per tile: 16 * NSG). ms per layer of Qwen4-35B-A3B with an NVFP4 cache, 4 x 8 against one part of 8
# subgroups before it: 1 row 0.32 / 1.18, 3 rows 0.30 / 0.97, 32 rows 1.9 / 2.9, 2304 rows 84.5 / 105.7. Other splits
# were slower: 4 x 4 0.42 (3 rows) and 85.9, 8 x 4 0.35 and 106.3, 8 x 2 0.56 and 112.9. At most 512 lanes with 256
# registers per thread, and local memory below 32 KiB, so that two work-groups fit on an Xe core.
NSG = int(os.environ.get("VLLM_XPU_OCL_QSA_NSG", "4"))
PARTS = int(os.environ.get("VLLM_XPU_OCL_QSA_PARTS", "8"))
# Build options: 256 registers per thread (with 128: 1 row 0.71 instead of 0.27 ms per layer, 3 rows 1.00 instead of
# 0.28, 2048 rows 266 instead of 69).
BUILD_OPTIONS: str = os.environ.get("VLLM_XPU_OCL_QSA_OPTIONS", "-cl-intel-256-GRF-per-thread")


# The conversion of FP8 keys: "half" (bit operations to half2; 2048 rows: 86-94 ms per layer) or "lut" (a table in
# local memory: 97-101 ms; BF16: 82 ms). Decoding: 1.27-1.35 ms either way, BF16 1.37 ms.
FP8_KEYS: str = os.environ.get("VLLM_XPU_OCL_QSA_FP8_KEYS", "half")
# The cache dtypes: BF16, or FP8 e4m3 bytes (kv-cache-dtype fp8 with unit scales).
_FP8 = (torch.float8_e4m3fn, torch.uint8)


def nvfp4_row_bytes(hd: int) -> int:
    """The bytes per row of an NVFP4 cache (kv-cache-dtype nvfp4): packed E2M1 data, then an E4M3 scale per 16."""
    return hd // 2 + hd // 16


def is_nvfp4(k_cache: torch.Tensor, hd: int) -> bool:
    """Whether the cache holds NVFP4 rows (uint8 like an FP8 one, told apart by the row length)."""
    return k_cache.dtype == torch.uint8 and k_cache.shape[-1] == nvfp4_row_bytes(hd) != hd


def supported(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, indices: torch.Tensor) -> bool:
    """Whether sparse_paged_attention() can run these shapes (q [rows, heads, HD], caches [blocks, page, kv, HD]).

    An NVFP4 cache has rows of nvfp4_row_bytes(HD) bytes and needs 2, 4, 8 or 16 V dimensions per lane (HD / NSG / 16).
    """
    if not (ENABLED and q.device.type == "xpu" and q.dim() == 3 and k_cache.dim() == 4):
        return False
    hd = q.shape[2]
    nvfp4 = is_nvfp4(k_cache, hd)
    dpl = hd // (NSG * 16)
    return (
        q.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, *_FP8)
        and q.shape[0] >= MIN_ROWS
        and q.shape[1] % k_cache.shape[2] == 0
        and v_cache.shape[3] == k_cache.shape[3] == (nvfp4_row_bytes(hd) if nvfp4 else hd)
        and hd % (NSG * 16) == 0
        and (not nvfp4 or (dpl % 2 == 0 and 16 % dpl == 0))
        and q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
        # 16-byte loads of K
        and k_cache.stride(2) * k_cache.element_size() % 16 == 0
        and k_cache.stride(1) * k_cache.element_size() % 16 == 0
        and k_cache.stride(0) * k_cache.element_size() % 16 == 0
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
    :param k_cache: the keys [blocks, page size, KV heads, HD] (a strided view of the paged cache; BF16, FP8 e4m3
        with unit scales, or NVFP4 rows of nvfp4_row_bytes(HD) uint8)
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
    :param k_scale: the scale of FP8 keys (None: 1; NVFP4 rows carry their own scales)
    :param v_scale: the scale of FP8 values (None: 1)
    :return: whether it ran (False: unsupported, nothing written)
    """
    if not supported(q, k_cache, v_cache, indices) or k_scale not in (None, 1.0) or v_scale not in (None, 1.0):
        return False
    rows, heads, hd = q.shape
    kv_heads = k_cache.shape[2]
    group = heads // kv_heads
    if is_nvfp4(k_cache, hd):
        fp8 = " -DNVFP4"
    else:
        fp8 = (" -DFP8_HALF" if FP8_KEYS == "half" else " -DFP8") if k_cache.dtype in _FP8 else ""
    blocks: list[torch.Tensor | int] = []
    if positions is not None:
        if output_gate is None or compress_ratio <= 0:
            raise ValueError("QSA block IDs need the compression ratio and the output gate")
        if positions.dtype != torch.int64 or positions.stride(0) != 1 or output_gate.dtype != torch.bfloat16:
            return False
        gate = output_gate.view(rows, heads, hd)
        blocks = [positions, gate, gate.stride(0), gate.stride(1), compress_ratio]
    parts = PARTS if hd <= PARTS * NSG * 16 else 1
    options = f"-DNSG={NSG} -DSP={parts} -DG={group} -DHD={hd}{fp8}{' -DBLOCKS' if blocks else ''} {BUILD_OPTIONS}"
    options = options.strip()
    k_id = ocl.kernel("qsa.cl", "qsa_sparse", options)
    local = parts * NSG * 16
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
INDEX_NSG = int(os.environ.get("VLLM_XPU_OCL_QSA_INDEX_NSG", "8"))  # subgroups of 16 per work-group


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
    options = f"-DNSG={INDEX_NSG} -DR={tile} -DH={q.shape[1]} -DHD={hd} {BUILD_OPTIONS}".strip()
    local = INDEX_NSG * 16
    ocl.launch(
        ocl.kernel("qsa_index.cl", "qsa_scores", options),
        [-(-width // local) * local, -(-min(rows, query_len) // tile), page_table.shape[0]],
        [local, 1, 1],
        [q, k_cache, page_table, query_start_loc, visible_blocks, logits,
         q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), page_table.stride(0), logits.stride(0),
         rows, query_offset, query_len, k_cache.shape[1], page_table.shape[1], width],
    )
    return True


# The NVFP4 cache store in OpenCL C (qsa_ops.cl) instead of upstream's two Triton launches per layer.
STORE_NVFP4 = os.environ.get("VLLM_XPU_OCL_QSA_STORE", "1") == "1"


def store_nvfp4(
    key_cache: torch.Tensor, value_cache: torch.Tensor, slot_mapping: torch.Tensor, key: torch.Tensor,
    value: torch.Tensor,
) -> bool:
    """Write key and value to their NVFP4 caches as upstream's qsa_store_nvfp4_cache() of each, bit-identically.

    key and value: [rows, KV heads, HD] (BF16); the caches: [blocks, page size, KV heads, row bytes]; slot_mapping:
    the slot of each row (int64, < 0: skipped).

    :return: whether it ran (False: unsupported, nothing written)
    """
    hd = key.shape[-1]
    if not (
        ENABLED and STORE_NVFP4 and key.device.type == "xpu" and key.dim() == value.dim() == 3
        and key_cache.dim() == 4 and is_nvfp4(key_cache, hd) and value_cache.shape == key_cache.shape
        and value_cache.stride() == key_cache.stride() and key_cache.stride(3) == 1
        and key.dtype == value.dtype == torch.bfloat16 and key.shape == value.shape and hd % 128 == 0 and hd <= 1024
        and key.shape[1] == key_cache.shape[2] and key.stride(2) == value.stride(2) == 1
        and slot_mapping.dtype == torch.int64 and slot_mapping.dim() == 1 and slot_mapping.stride(0) == 1
        and slot_mapping.shape[0] <= key.shape[0]
        and all(x.data_ptr() % 8 == 0 and x.stride(0) % 8 == x.stride(1) % 8 == x.stride(2) % 8 == 0
                for x in (key_cache, value_cache))
    ):
        return False
    rows = slot_mapping.shape[0]
    if rows:
        ocl.launch(
            ocl.kernel("qsa_ops.cl", "qsa_store_nvfp4", f"-DNVFP4_HD={hd}"),
            [rows * (hd // 8), key.shape[1], 2],
            [hd // 8, 1, 1],
            [key_cache, value_cache, key_cache.stride(0), key_cache.stride(1), key_cache.stride(2), slot_mapping, key,
             value, key.stride(0), key.stride(1), value.stride(0), value.stride(1), rows, key_cache.shape[0],
             key_cache.shape[1]],
        )
    return True
