# SPDX-License-Identifier: Apache-2.0
"""agx-ai: Qwen4's QSA sparse paged attention on Intel GPUs without XMX (qsa.cl).

vLLM's Triton kernel (models/qwen4_exp/amd/ops/qsa.py) ran its tl.dot as slow loops on Meteor Lake's iGPU: 64 s of a
78 s prefill step of 2048 tokens of Qwen4-35B-A3B. Qwen4ExpQSAImpl.forward calls sparse_paged_attention() on XPU
(vllm-intel-qwen4.patch), which runs qsa.cl for at least MIN_ROWS query rows and returns False otherwise (the Triton
kernel then runs, as in decoding, where its split-K keeps more of the GPU busy).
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


def supported(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, indices: torch.Tensor) -> bool:
    """Whether sparse_paged_attention() can run these shapes (q [rows, heads, HD], caches [blocks, page, kv, HD])."""
    if not (ENABLED and q.device.type == "xpu" and q.dim() == 3 and k_cache.dim() == 4):
        return False
    hd = q.shape[2]
    return (
        q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
        and q.shape[0] >= MIN_ROWS
        and q.shape[1] % k_cache.shape[2] == 0
        and k_cache.shape[3] == hd
        and hd % (NSG * 16) == 0
        and q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
        and k_cache.stride(2) % 8 == 0
        and k_cache.stride(1) % 8 == 0
        and k_cache.stride(0) % 8 == 0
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
) -> bool:
    """Write the attention of q over its selected K/V rows to out, as vLLM's qsa_sparse_paged_attention().

    :param q: the queries [rows, heads, HD] (BF16)
    :param k_cache: the keys [blocks, page size, KV heads, HD] (a strided view of the paged cache)
    :param v_cache: the values, like k_cache
    :param indices: the selected logical token positions of each row [rows, top-k] (int32, -1: none)
    :param block_table: the pages of each request [requests, pages] (int32)
    :param token_to_req: the request of each row [rows] (int32)
    :param out: the output [rows, heads, HD] (BF16)
    :return: whether it ran (False: unsupported, nothing written)
    """
    if not supported(q, k_cache, v_cache, indices):
        return False
    rows, heads, hd = q.shape
    kv_heads = k_cache.shape[2]
    group = heads // kv_heads
    options = f"-DNSG={NSG} -DG={group} -DHD={hd} {BUILD_OPTIONS}".strip()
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
         hd**-0.5 * 1.4426950408889634],
    )
    return True
