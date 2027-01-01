# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the MoE routing of a decode step in one launch (sm_80/sm_86, Marlin experts).

For 1-16 tokens, vLLM's routing takes five kernels and ~19 us per layer on the RTX 3090, all on the critical path
of the MoE (the shared expert runs beside it): the router GEMM 2048 -> 256 (split-K and its reduction), the softmax
and top-k, and moe_align_block_size's two kernels for Marlin's blocks. ``moe_route`` does it in one launch: the
router GEMV in split-K slices with FP32 partials; the last program to finish (an atomic counter, reset for the next
call) adds them up in a fixed order, rounds the logits to the router's output dtype if asked, and computes the
softmax, the top-k (ties to the lower expert index), the renormalized weights, and the sorted token ids, block
experts and padded count of moe_align_block_size (block size ``BS``), on rows of a power of two >= M only.
"""

import torch
from vllm.triton_utils import tl, triton

MAX_M = 16


@triton.jit
def _moe_route_kernel(
    x_ptr, w_ptr, part_ptr, count_ptr, offs_ptr, topk_w_ptr, topk_ids_ptr, sorted_ptr, expert_ids_ptr, ntpp_ptr,
    M, stride_x, n_sorted, n_blocks,
    E: tl.constexpr, K: tl.constexpr, TOPK: tl.constexpr, SPLIT: tl.constexpr, BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr, BS: tl.constexpr, RENORM: tl.constexpr, ROUND_LOGITS: tl.constexpr,
    MAX_SORTED: tl.constexpr, MP: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
):
    K_PER_SPLIT: tl.constexpr = K // SPLIT
    pid_e = tl.program_id(0)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)
    rmask = rows[:, None] < M
    cols = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((16, BLOCK_E), tl.float32)
    for kb in tl.range(0, K_PER_SPLIT // BLOCK_K, num_stages=2):
        k = split * K_PER_SPLIT + kb * BLOCK_K + kk
        w = tl.load(w_ptr + cols[:, None] * K + k[None, :])
        x = tl.load(x_ptr + rows[:, None] * stride_x + k[None, :], rmask, other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(part_ptr + (split * 16 + rows[:, None]) * E + cols[None, :], acc, rmask)
    total = tl.num_programs(0) * tl.num_programs(1)
    done = tl.atomic_add(count_ptr, 1, sem="acq_rel")
    if done == total - 1:
        # The tail on MP (a power of two >= M) rows only.
        r = tl.arange(0, MP)
        tmask = r[:, None] < M
        e = tl.arange(0, E)
        logits = tl.zeros((MP, E), tl.float32)
        for i in tl.static_range(SPLIT):
            logits += tl.load(part_ptr + (i * 16 + r[:, None]) * E + e[None, :], tmask, other=0.0,
                              cache_modifier=".cg")
        if ROUND_LOGITS:
            # As the router's GEMM with an output in the weight dtype.
            logits = logits.to(w_ptr.dtype.element_ty).to(tl.float32)
        mx = tl.max(logits, axis=1)
        p = tl.exp(logits - mx[:, None])
        p = p / tl.sum(p, axis=1)[:, None]
        kc = tl.arange(0, TOPK)
        tw = tl.zeros((MP, TOPK), tl.float32)
        tid = tl.zeros((MP, TOPK), tl.int32)
        for j in tl.static_range(TOPK):
            best = tl.max(p, axis=1)
            # The lowest expert index among equal probabilities.
            idx = tl.min(tl.where(p == best[:, None], e[None, :], E), axis=1)
            tw = tl.where(kc[None, :] == j, best[:, None], tw)
            tid = tl.where(kc[None, :] == j, idx[:, None], tid)
            p = tl.where(e[None, :] == idx[:, None], -1.0, p)
        if RENORM:
            tw = tw / tl.sum(tw, axis=1)[:, None]
        tl.store(topk_w_ptr + r[:, None] * TOPK + kc[None, :], tw, tmask)
        tl.store(topk_ids_ptr + r[:, None] * TOPK + kc[None, :], tid, tmask)
        # moe_align_block_size: the routes (token * TOPK + k) sorted by expert, each expert's segment padded to a
        # multiple of BS with the sentinel M * TOPK; the expert of each block (-1 after the last); the padded total.
        P: tl.constexpr = MP * TOPK
        numel = M * TOPK
        pi = tl.arange(0, P)
        pe = tl.reshape(tl.where(tmask, tid, E), (P,))
        valid = pi < numel
        cnt = tl.sum((pe[:, None] == e[None, :]).to(tl.int32), axis=0)
        padded = (cnt + BS - 1) // BS * BS
        offs = tl.cumsum(padded, axis=0) - padded
        tl.store(offs_ptr + e, offs)
        s = tl.arange(0, MAX_SORTED)
        tl.store(sorted_ptr + s, tl.zeros((MAX_SORTED,), tl.int32) + numel, s < n_sorted)
        b = tl.arange(0, MAX_BLOCKS)
        tl.store(expert_ids_ptr + b, tl.zeros((MAX_BLOCKS,), tl.int32) - 1, b < n_blocks)
        tl.store(ntpp_ptr, tl.sum(padded, axis=0))
        tl.debug_barrier()
        rank = tl.sum(((pe[None, :] == pe[:, None]) & (pi[None, :] < pi[:, None])).to(tl.int32), axis=1)
        pos = tl.load(offs_ptr + pe, valid, other=0) + rank
        tl.store(sorted_ptr + pos, pi, valid)
        tl.store(expert_ids_ptr + pos // BS, pe, valid)
        tl.atomic_xchg(count_ptr, 0)


_scratch: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def moe_route_init(num_experts: int) -> None:
    """Allocates the counter and the expert offsets of the current device outside CUDA graph capture."""
    dev = torch.device("cuda", torch.cuda.current_device())
    if dev not in _scratch or _scratch[dev][1].numel() < num_experts:
        _scratch[dev] = (torch.zeros(1, dtype=torch.int32, device=dev),
                         torch.zeros(num_experts, dtype=torch.int32, device=dev))


def moe_route(
    x: torch.Tensor, gate_weight: torch.Tensor, top_k: int, renormalize: bool, block_size: int,
    round_logits: bool = False, split: int = 8, block_e: int = 32, block_k: int = 256, num_warps: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The routing of up to 16 tokens.

    ``x`` [M <= 16, K], ``gate_weight`` [E, K]: the router's weight; ``round_logits``: the router logits rounded to the
    weight dtype (a router GEMM with that output dtype), else FP32.

    :return: topk_weights, topk_ids, sorted_token_ids, expert_ids and num_tokens_post_padded
    """
    m, k = x.shape
    e = gate_weight.shape[0]
    assert m <= MAX_M
    assert x.stride(1) == 1
    assert gate_weight.is_contiguous()
    count, offs = _scratch[x.device]
    numel = m * top_k
    max_sorted = min(numel * block_size, numel + e * (block_size - 1))
    max_blocks = triton.cdiv(max_sorted, block_size)
    part = torch.empty((split, 16, e), dtype=torch.float32, device=x.device)
    topk_w = torch.empty((m, top_k), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, top_k), dtype=torch.int32, device=x.device)
    sorted_ids = torch.empty((max_sorted,), dtype=torch.int32, device=x.device)
    expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=x.device)
    ntpp = torch.empty((1,), dtype=torch.int32, device=x.device)
    _moe_route_kernel[(e // block_e, split)](
        x, gate_weight, part, count, offs, topk_w, topk_ids, sorted_ids, expert_ids, ntpp, m, x.stride(0),
        max_sorted, max_blocks,
        MP=triton.next_power_of_2(m), E=e, K=k, TOPK=top_k, SPLIT=split, BLOCK_E=block_e, BLOCK_K=block_k,
        BS=block_size, RENORM=renormalize, ROUND_LOGITS=round_logits,
        MAX_SORTED=triton.next_power_of_2(max_sorted), MAX_BLOCKS=triton.next_power_of_2(max_blocks),
        num_warps=num_warps,
    )
    return topk_w, topk_ids, sorted_ids, expert_ids, ntpp
