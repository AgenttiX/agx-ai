# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the top-k of the QSA indexer's prefill logits in about two reads.

vLLM's persistent_topk reads each fp32 row about four times (~200 GB/s of the
RTX 3090's ~900). Here:

1. `_hist_kernel`: a histogram of the top 12 bits of each row's order-preserving
   keys (several programs per row, global atomics).
2. `_collect_kernel`: from the histogram, the bin `b` of the k-th largest key;
   writes the indices of the keys in higher bins (all selected) and copies the
   keys of bin `b` with their indices to a candidate buffer (if they fit).
3. `_final_kernel`: per row, the exact threshold among the candidates (a binary
   search over the remaining bits) and the rest of the selection; ties at the
   threshold are taken in any order. If bin `b` had more than CAP keys (e.g.
   many equal logits), the row is selected by a slower exact path over the row.

The selected set equals that of an exact top-k up to the order of equal keys;
the indices are not sorted (neither are persistent_topk's). Rows with at most
k visible columns get 0..visible-1 and -1 after them.
"""

import torch
from vllm.triton_utils import tl, triton

_SHIFT = 20  # the histogram of the top 32 - _SHIFT bits of the keys
_BINS = 1 << (32 - _SHIFT)
_CAP = 4096  # candidates per row
_BLOCK = 4096  # the histogram pass's block
_COLLECT_BLOCK = 1024
_PROGRAMS_PER_SM = 8


@triton.jit
def _keys(x):
    # Order-preserving uint32 of fp32 (negative values flipped, positive ones
    # with the sign bit set); -0.0 and 0.0 differ, which only orders the ties.
    bits = x.to(tl.uint32, bitcast=True)
    neg = (bits >> 31) != 0
    return tl.where(neg, ~bits, bits | 0x80000000)


@triton.jit
def _hist_kernel(
    logits_ptr, stride_row, ends_ptr, hist_ptr, K: tl.constexpr,
    SEG: tl.constexpr, BLOCK: tl.constexpr, BINS: tl.constexpr, SHIFT: tl.constexpr,
):
    row = tl.program_id(0)
    end = tl.load(ends_ptr + row)
    if end <= K:
        return
    start = tl.program_id(1) * SEG
    if start >= end:
        return
    stop = tl.minimum(start + SEG, end)
    acc = tl.zeros((BINS,), dtype=tl.int32)
    offs = tl.arange(0, BLOCK)
    base = logits_ptr + row.to(tl.int64) * stride_row
    for c in range(start, stop, BLOCK):
        cols = c + offs
        m = cols < stop
        x = tl.load(base + cols, mask=m, other=0.0, eviction_policy="evict_last")
        acc += tl.histogram((_keys(x) >> SHIFT).to(tl.int32), BINS, mask=m)
    tl.atomic_add(hist_ptr + row * BINS + tl.arange(0, BINS), acc, sem="relaxed")


@triton.jit
def _threshold_bin(hist_ptr, row, K: tl.constexpr, BINS: tl.constexpr):
    # The bin b holding the k-th largest key, and the keys above it.
    bins = tl.arange(0, BINS)
    h = tl.load(hist_ptr + row * BINS + bins)
    # Keys in bins >= i, for each i.
    at_or_above = tl.sum(h, axis=0) - tl.cumsum(h, axis=0) + h
    b = tl.max(tl.where(at_or_above >= K, bins, -1), axis=0)
    hb = tl.sum(tl.where(bins == b, h, 0), axis=0)
    above = tl.sum(tl.where(bins == b, at_or_above, 0), axis=0) - hb
    return b, hb, above


@triton.jit
def _collect_kernel(
    logits_ptr, stride_row, ends_ptr, hist_ptr, counts_ptr, out_ptr,
    cand_key_ptr, cand_idx_ptr, K: tl.constexpr, SEG: tl.constexpr,
    BLOCK: tl.constexpr, BINS: tl.constexpr, CAP: tl.constexpr, SHIFT: tl.constexpr,
):
    row = tl.program_id(0)
    end = tl.load(ends_ptr + row)
    seg = tl.program_id(1)
    if end <= K:
        if seg == 0:
            ks = tl.arange(0, K)
            tl.store(out_ptr + row * K + ks, tl.where(ks < end, ks, -1))
        return
    start = seg * SEG
    if start >= end:
        return
    stop = tl.minimum(start + SEG, end)
    b, hb, _ = _threshold_bin(hist_ptr, row, K, BINS)
    keep_cands = hb <= CAP
    offs = tl.arange(0, BLOCK)
    base = logits_ptr + row.to(tl.int64) * stride_row
    for c in range(start, stop, BLOCK):
        cols = c + offs
        m = cols < stop
        x = tl.load(base + cols, mask=m, other=0.0, eviction_policy="evict_first")
        k = _keys(x)
        kb = (k >> SHIFT).to(tl.int32)
        # Few keys per block qualify: one atomic per selected key, and none in
        # most blocks.
        if tl.max(tl.where(m, kb, -1), axis=0) >= b:
            hi = m & (kb > b)
            pos = tl.atomic_add(counts_ptr + row * 2 + offs * 0, 1, mask=hi, sem="relaxed")
            tl.store(out_ptr + row * K + pos, cols, mask=hi)
            if keep_cands:
                eq = m & (kb == b)
                pos = tl.atomic_add(counts_ptr + row * 2 + 1 + offs * 0, 1, mask=eq, sem="relaxed")
                tl.store(cand_key_ptr + row * CAP + pos, k, mask=eq)
                tl.store(cand_idx_ptr + row * CAP + pos, cols, mask=eq)


@triton.jit
def _final_kernel(
    logits_ptr, stride_row, ends_ptr, hist_ptr, out_ptr, cand_key_ptr,
    cand_idx_ptr, K: tl.constexpr, BLOCK: tl.constexpr, BINS: tl.constexpr,
    CAP: tl.constexpr, SHIFT: tl.constexpr,
):
    row = tl.program_id(0)
    end = tl.load(ends_ptr + row)
    if end <= K:
        return
    b, hb, above = _threshold_bin(hist_ptr, row, K, BINS)
    need = K - above
    out_row = out_ptr + row * K + above
    if hb <= CAP:
        offs = tl.arange(0, CAP)
        m = offs < hb
        k = tl.load(cand_key_ptr + row * CAP + offs, mask=m, other=0)
        idx = tl.load(cand_idx_ptr + row * CAP + offs, mask=m, other=0)
        # The largest t with at least `need` candidates >= t (all share bin b).
        t = b.to(tl.uint32) << SHIFT
        for i in tl.static_range(SHIFT):
            trial = t | (1 << (SHIFT - 1 - i))
            cnt = tl.sum((m & (k >= trial)).to(tl.int32), axis=0)
            t = tl.where(cnt >= need, trial, t)
        gt = m & (k > t)
        rank = tl.cumsum(gt.to(tl.int32), axis=0) - 1
        n_gt = tl.sum(gt.to(tl.int32), axis=0)
        tl.store(out_row + rank, idx, mask=gt)
        eq = m & (k == t)
        rank = tl.cumsum(eq.to(tl.int32), axis=0) - 1
        tl.store(out_row + n_gt + rank, idx, mask=eq & (rank < need - n_gt))
    else:
        # Too many keys in bin b: refine over the row (the bits down to 8, then
        # the last 8), then collect. Rare: many (nearly) equal logits.
        base = logits_ptr + row.to(tl.int64) * stride_row
        offs = tl.arange(0, BLOCK)
        BINS2: tl.constexpr = 1 << (SHIFT - 8)
        h2 = tl.zeros((BINS2,), dtype=tl.int32)
        for c in range(0, end, BLOCK):
            cols = c + offs
            m = cols < end
            k = _keys(tl.load(base + cols, mask=m, other=0.0))
            sel = m & ((k >> SHIFT).to(tl.int32) == b)
            h2 += tl.histogram(((k >> 8) & (BINS2 - 1)).to(tl.int32), BINS2, mask=sel)
        bins = tl.arange(0, BINS2)
        at_or_above = tl.sum(h2, axis=0) - tl.cumsum(h2, axis=0) + h2
        b2 = tl.max(tl.where(at_or_above >= need, bins, -1), axis=0)
        above2 = tl.sum(tl.where(bins == b2, at_or_above - h2, 0), axis=0)
        need2 = need - above2
        prefix = (b.to(tl.uint32) << (SHIFT - 8)) | b2.to(tl.uint32)
        h3 = tl.zeros((256,), dtype=tl.int32)
        for c in range(0, end, BLOCK):
            cols = c + offs
            m = cols < end
            k = _keys(tl.load(base + cols, mask=m, other=0.0))
            sel = m & ((k >> 8) == prefix)
            h3 += tl.histogram((k & 0xFF).to(tl.int32), 256, mask=sel)
        bins3 = tl.arange(0, 256)
        at_or_above3 = tl.sum(h3, axis=0) - tl.cumsum(h3, axis=0) + h3
        b3 = tl.max(tl.where(at_or_above3 >= need2, bins3, -1), axis=0)
        t = (prefix << 8) | b3.to(tl.uint32)
        n_gt = need * 0  # keys of bin b above t written so far
        n_eq = need * 0
        n_gt_total = need - need2 + tl.sum(tl.where(bins3 > b3, h3, 0), axis=0)
        for c in range(0, end, BLOCK):
            cols = c + offs
            m = cols < end
            k = _keys(tl.load(base + cols, mask=m, other=0.0))
            gt = m & ((k >> SHIFT).to(tl.int32) == b) & (k > t)
            rank = tl.cumsum(gt.to(tl.int32), axis=0) - 1
            tl.store(out_row + n_gt + rank, cols, mask=gt)
            n_gt += tl.sum(gt.to(tl.int32), axis=0)
            eq = m & (k == t)
            rank = tl.cumsum(eq.to(tl.int32), axis=0) - 1 + n_eq
            tl.store(out_row + n_gt_total + rank, cols, mask=eq & (rank < need - n_gt_total))
            n_eq += tl.sum(eq.to(tl.int32), axis=0)


def qsa_prefill_topk(logits: torch.Tensor, ends: torch.Tensor, out: torch.Tensor, k: int) -> None:
    """Indices of the k largest of logits[r, :ends[r]] into out[r] (int32)."""
    rows, width = logits.shape
    assert logits.dtype == torch.float32
    assert logits.stride(1) == 1
    assert out.shape == (rows, k)
    assert out.dtype == torch.int32
    assert out.is_contiguous()
    assert k <= _CAP
    assert k & (k - 1) == 0
    if rows == 0:
        return
    # Per row: the histogram, 2 counters, CAP candidate keys and CAP indices.
    ws = torch.empty(rows * (_BINS + 2 + 2 * _CAP), dtype=torch.int32, device=logits.device)
    hist = ws[: rows * _BINS]
    counts = ws[rows * _BINS : rows * (_BINS + 2)]
    cand_key = ws[rows * (_BINS + 2) : rows * (_BINS + 2 + _CAP)]
    cand_idx = ws[rows * (_BINS + 2 + _CAP) :]
    ws[: rows * (_BINS + 2)].zero_()
    sms = torch.cuda.get_device_properties(logits.device).multi_processor_count
    segs = max(1, min(triton.cdiv(width, _BLOCK), triton.cdiv(_PROGRAMS_PER_SM * sms, rows)))
    seg = triton.cdiv(triton.cdiv(width, segs), _BLOCK) * _BLOCK
    segs = triton.cdiv(width, seg)
    ends = ends.to(torch.int32)
    _hist_kernel[(rows, segs)](
        logits, logits.stride(0), ends, hist, K=k, SEG=seg, BLOCK=_BLOCK, BINS=_BINS, SHIFT=_SHIFT, num_warps=8,
    )
    _collect_kernel[(rows, segs)](
        logits, logits.stride(0), ends, hist, counts, out, cand_key, cand_idx, K=k, SEG=seg, BLOCK=_COLLECT_BLOCK,
        BINS=_BINS, CAP=_CAP, SHIFT=_SHIFT, num_warps=8,
    )
    _final_kernel[(rows,)](
        logits, logits.stride(0), ends, hist, out, cand_key, cand_idx, K=k, BLOCK=_BLOCK, BINS=_BINS, CAP=_CAP,
        SHIFT=_SHIFT, num_warps=8,
    )
