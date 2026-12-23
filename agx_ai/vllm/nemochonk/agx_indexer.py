"""The sparse-attention indexer of Mistral 5 Nano for GPUs without FP8 (Ampere).

Each layer with attention selects the 2048 most relevant earlier tokens for each token ("DSA"). The score of a position:

    sum_h weight[h] * relu(q[h] . k[position])        over 4 heads of 128 values

The fork computes it with DeepGEMM's FP8 kernels (Hopper, Blackwell). Here the cache has the same layout, with int8
values instead of FP8 ones (``agx_ampere.py``): pages of 64 tokens, ``[64 x 128 int8 | 64 FP32 scales]``. Decode steps
are scored by a kernel that reads the pages in place, prompt chunks by a Triton kernel that reads them in place too
(``NEMOCHONK_FUSED_INDEXER=1``, the default; with 0, BF16 matrix products over a copy of the keys), which also scores
the decode steps on the tensor cores, and the exact top-k of both is selected by the kernels of
``experts/indexer.cu``: that of the few rows of a decode step in one launch instead of 12, and the LayerNorm of q's
input by a kernel with a program per token instead of PyTorch's (``NEMOCHONK_STEP_KERNELS=1``, the default), as each
small kernel costs a few µs.

With tensor parallelism, q, the weights and the keys are the same on all GPUs (the indexer is not split), so each GPU
selects the positions of every n-th token of a prompt chunk, and an all-gather joins them.
"""

import ctypes
import os
from typing import Any

import torch
import triton
import triton.language as tl
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.forward_context import get_forward_context
from vllm.models.mistral.mistral_large5.nvidia.agx_ampere import (  # pyrefly: ignore[missing-import]
    check,
    library,
    pointer,
    stream,
)

PAGE: int = 64
DIM: int = 128
#: The most scores of a prompt chunk at once (FP32): 256 MiB, 64 tokens at 1M positions
MAX_SCORES: int = 64 * 1024 * 1024
#: The prompt chunks' scores by the fused kernel (NEMOCHONK_FUSED_INDEXER=1), else by matrix products over a key copy
FUSED: bool = os.environ.get("NEMOCHONK_FUSED_INDEXER", "1") == "1"
#: Tokens x pages of a program of the fused kernel: with 4 warps the fastest on the RTX A4000 at 4k-80k positions, where
#: it does not compute the tiles' maxima; with them (100k-1M positions), one page was
BLOCK_M: int = 32
BLOCK_PAGES: int = 2
#: Positions per tile (PER_THREAD in indexer.cu) whose largest score the fused kernel writes too, so that the top-k
#: skips the tiles without selected positions; from TILE_WIDTH positions on (GATHER_WIDTH), unless NEMOCHONK_TILES=0
TILE: int = 16
TILE_WIDTH: int = 131072
TILES: bool = os.environ.get("NEMOCHONK_TILES", "1") == "1"
#: The kernels for the small operations of decode steps (NEMOCHONK_STEP_KERNELS=0: PyTorch's LayerNorm, the top-k of the
#: prompt chunks), up to STEP_TOKENS tokens (STEP_ROWS in indexer.cu)
STEP_KERNELS: bool = os.environ.get("NEMOCHONK_STEP_KERNELS", "1") == "1"
STEP_TOKENS: int = 16


@triton.jit
def _score_kernel(q_ptr, w_ptr, cache_ptr, page_stride, pages_ptr, lens_ptr, out_ptr, out_stride, max_ptr, width,
                  n_q, HEADS: tl.constexpr, BM: tl.constexpr, PAGES: tl.constexpr, EXACT: tl.constexpr,
                  TILE: tl.constexpr):
    """out[i, p] = sum_h w[i, h] * relu(q[i, h] . k[p]) for the positions p < width of the pages.

    EXACT=False (prompt chunks): the keys are rounded to BF16 (int8 value x BF16 scale) and each head's dot product to
    BF16, as in the matrix products of the unfused path. EXACT=True (decode steps): the int8 values (exact in BF16) are
    multiplied with q in FP32, and the scale applied after, as in the CUDA kernel of indexer.cu. The sums are in FP32.
    Programs past the last query's length store nothing (the top-k reads only the first lens[i] scores of row i).
    TILE > 0: the largest of the first lens[i] scores in each tile of TILE positions too, in max_ptr.
    """
    BN: tl.constexpr = PAGES * 64
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    in_rows = rows < n_q
    start = tl.program_id(1) * BN
    lens = tl.load(lens_ptr + rows, mask=in_rows, other=0)
    if start >= tl.max(lens):
        return
    cols = tl.arange(0, BN)
    in_cols = start + cols < width
    d = tl.arange(0, 128)
    page = tl.load(pages_ptr + start // 64 + cols // 64, mask=in_cols, other=0).to(tl.int64)
    base = cache_ptr + page * page_stride  # a page: [64 x 128 int8 | 64 FP32 scales]
    k = tl.load(base[:, None] + ((cols % 64) * 128)[:, None] + d[None, :]).to(tl.int8, bitcast=True)
    scale = tl.load((base + 64 * 128).to(tl.pointer_type(tl.float32)) + cols % 64)
    if EXACT:
        kb = k.to(tl.bfloat16)
    else:
        kb = (k.to(tl.float32) * scale.to(tl.bfloat16).to(tl.float32)[:, None]).to(tl.bfloat16)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(HEADS):
        qh = tl.load(q_ptr + rows[:, None] * (HEADS * 128) + h * 128 + d[None, :], mask=in_rows[:, None], other=0.0)
        if EXACT:
            s = tl.dot(qh, tl.trans(kb)) * scale[None, :]
        else:
            s = tl.dot(qh, tl.trans(kb)).to(tl.bfloat16).to(tl.float32)
        acc += tl.maximum(s, 0.0) * tl.load(w_ptr + rows * HEADS + h, mask=in_rows, other=0.0)[:, None]
    tl.store(out_ptr + rows[:, None].to(tl.int64) * out_stride + start + cols[None, :], acc,
             mask=in_rows[:, None] & in_cols[None, :])
    if TILE > 0:
        seen = tl.where(start + cols[None, :] < lens[:, None], acc, float("-inf"))
        tiles = tl.arange(0, BN // TILE)
        tl.store(max_ptr + rows[:, None].to(tl.int64) * (out_stride // TILE) + start // TILE + tiles[None, :],
                 tl.max(tl.reshape(seen, (BM, BN // TILE, TILE)), axis=2), mask=in_rows[:, None])


@triton.jit
def _score_step_kernel(q_ptr, w_ptr, w_stride, w_scale, cache_ptr, page_stride, pages_ptr, pages_stride, lens_ptr,
                       out_ptr, out_stride, programs, n_q, HEADS: tl.constexpr, BM: tl.constexpr):
    """The scores of _score_kernel with EXACT=True for a decode step, each program over every programs-th page.

    The grid of a captured decode step covers the whole context. With one program per page, those past the length only
    exit, but starting 16422 programs took ~20 µs; here a short context takes as long as its own pages need.

    Each request has n_q rows of its own, and the pages in the table's row of its first token. The weights are
    multiplied by w_scale in FP32.
    """
    first = tl.program_id(1) * n_q
    pages_ptr += first * pages_stride
    rows = first + tl.arange(0, BM)
    in_rows = rows < first + n_q
    used = tl.cdiv(tl.max(tl.load(lens_ptr + rows, mask=in_rows, other=0)), 64)
    cols = tl.arange(0, 64)
    d = tl.arange(0, 128)
    for p in tl.range(tl.program_id(0), used, programs):
        base = cache_ptr + tl.load(pages_ptr + p).to(tl.int64) * page_stride
        kb = tl.load(base + cols[:, None] * 128 + d[None, :]).to(tl.int8, bitcast=True).to(tl.bfloat16)
        scale = tl.load((base + 64 * 128).to(tl.pointer_type(tl.float32)) + cols)
        acc = tl.zeros((BM, 64), dtype=tl.float32)
        for h in tl.static_range(HEADS):
            qh = tl.load(q_ptr + rows[:, None] * (HEADS * 128) + h * 128 + d[None, :], mask=in_rows[:, None], other=0.0)
            s = tl.dot(qh, tl.trans(kb)) * scale[None, :]
            w = tl.load(w_ptr + rows * w_stride + h, mask=in_rows, other=0.0).to(tl.float32) * w_scale
            acc += tl.maximum(s, 0.0) * w[:, None]
        tl.store(out_ptr + rows[:, None].to(tl.int64) * out_stride + p * 64 + cols[None, :], acc, mask=in_rows[:, None])


@triton.jit
def _layer_norm_kernel(x_ptr, stride_x, w_ptr, b_ptr, out_ptr, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    """F.layer_norm in FP32 of one row per program, rounded to out's type at the end."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.where(mask, x - tl.sum(x, axis=0) / N, 0.0)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * N + cols, (x * scale * w + b).to(out_ptr.dtype.element_ty), mask=mask)


_NORM: Any = _layer_norm_kernel
_SCORE: Any = _score_kernel  # launched with a grid (untyped)
_SCORE_STEP: Any = _score_step_kernel
#: The most programs of a decode step's scores (the RTX 3090 has 82 SMs)
PROGRAMS: int = int(os.environ.get("NEMOCHONK_SCORE_PROGRAMS", "656"))
#: Whether the server runs one request at a time (max-num-seqs 1, set by the patched model): all tokens of a decode step
#: then share their pages.
ONE_REQUEST: bool = False


def tokens_per_request(tokens: int, requests: int, uniform: bool, one_request: bool) -> int:
    """How many tokens of a decode step in a row share their pages.

    The indexer's decode metadata of a speculative step has one entry per token, each with a copy of its request's
    pages. If the requests have different numbers of tokens (only outside CUDA graphs), each token is scored by itself.
    """
    if one_request:
        return tokens
    return tokens // requests if uniform and requests > 0 and tokens % requests == 0 else 1


def layer_norm(norm: Any, x: torch.Tensor) -> torch.Tensor:
    """norm(x) of a LayerNorm module: in decode steps by a kernel of its own instead of PyTorch's."""
    if (not STEP_KERNELS or x.dim() != 2 or x.shape[0] > STEP_TOKENS or x.stride(1) != 1 or norm.weight is None
            or norm.bias is None or norm.weight.dtype != x.dtype):
        return norm(x)
    n = x.shape[1]
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    _NORM[(x.shape[0],)](x, x.stride(0), norm.weight, norm.bias, out, float(norm.eps), N=n,
                         BLOCK=triton.next_power_of_2(n), num_warps=8)
    return out


def step_scores(q: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor, pages: torch.Tensor, lens: torch.Tensor,
                out: torch.Tensor, shared: int | None = None, scale: float = 1.0) -> None:
    """The scores ``out [tokens, width]`` of a decode step, exactly as nemo_score's.

    Args:
        q: ``[tokens, heads, 128]``
        weights: ``[tokens, heads]`` (BF16 or FP32)
        cache: the indexer's key cache ``[pages, ...]``
        pages: int32 ``[tokens, pages]``, or ``[pages]`` if all tokens share them
        lens: int32 ``[tokens]``, the positions that each token sees
        out: FP32 ``[tokens, width]``
        shared: the tokens in a row that share their pages (those of a request, default all). The pages are read once
            for them.
        scale: a factor of the weights
    """
    n, heads, _ = q.shape
    shared = shared or n
    programs = min(PROGRAMS, triton.cdiv(out.shape[1], PAGE))
    _SCORE_STEP[(programs, n // shared)](
        q, weights, weights.stride(0), scale, cache, cache.stride(0) * cache.element_size(), pages,
        pages.stride(0) if pages.dim() == 2 else 0, lens, out, out.stride(0), programs, shared, HEADS=heads, BM=16,
        num_warps=4)


def fused_scores(q: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor, pages: torch.Tensor, lens: torch.Tensor,
                 out: torch.Tensor, exact: bool = False, maxima: torch.Tensor | None = None) -> None:
    """The scores ``out [queries, width]`` of q ``[queries, heads, 128]`` over the positions of the pages (int32).

    maxima: FP32 ``[queries, width / TILE]`` for the largest score of each tile that the query sees, or None.
    """
    n, heads, _ = q.shape
    width = out.shape[1]
    block = BLOCK_M if n > 16 else 16  # decode steps: the 16 rows of tl.dot's smallest tile
    pages_each = BLOCK_PAGES if maxima is None else 1
    grid = (triton.cdiv(n, block), triton.cdiv(width, pages_each * PAGE))
    _SCORE[grid](q, weights, cache, cache.stride(0) * cache.element_size(), pages, lens, out, out.stride(0),
                 out if maxima is None else maxima, width, n, HEADS=heads, BM=block, PAGES=pages_each, EXACT=exact,
                 TILE=0 if maxima is None else TILE, num_warps=4, num_stages=2)


def keys(cache: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """The BF16 keys ``[tokens, 128]`` of some pages of the cache ``[pages, 64, 132]``."""
    raw = cache.view(torch.uint8).reshape(cache.shape[0], PAGE * (DIM + 4))[pages.long()]
    values = raw[:, :PAGE * DIM].contiguous().view(torch.int8).view(-1, DIM)
    scales = raw[:, PAGE * DIM:].contiguous().view(torch.float32).view(-1, 1)
    # In BF16 (int8 values are exact in it): 0.5 GiB for 1M tokens instead of 1.5 with an FP32 copy on the way
    return values.to(torch.bfloat16) * scales.to(torch.bfloat16)


#: The state of the top-k of decode steps by device (nemo_step_topk)
_STEP_STATE: dict[torch.device, torch.Tensor] = {}


def step_topk(scores: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> None:
    """topk() for the rows of a decode step in one launch: 15 instead of 45 µs for 3 rows of 4k-100k positions."""
    state = _STEP_STATE.get(scores.device)
    capturing = torch.cuda.is_current_stream_capturing()
    if not STEP_KERNELS or scores.shape[0] > STEP_TOKENS or (state is None and capturing):
        topk(scores, lens, out)
        return
    lib = library()
    if state is None:  # not in the memory of a CUDA graph
        lib.nemo_step_topk_bytes.restype = ctypes.c_size_t
        state = torch.zeros(lib.nemo_step_topk_bytes(), dtype=torch.uint8, device=scores.device)
        _STEP_STATE[scores.device] = state
    check(lib.nemo_step_topk(pointer(scores), *scores.shape, pointer(lens), out.shape[1], pointer(out),
                             ctypes.c_size_t(out.stride(0)), pointer(state), stream()))


def topk(scores: torch.Tensor, lens: torch.Tensor, out: torch.Tensor, maxima: torch.Tensor | None = None) -> None:
    """The positions of the largest of the first lens scores of each row, in order, and -1 after the last one.

    maxima: those of fused_scores(), which make it faster with many positions.
    """
    lib = library()
    rows, width = scores.shape
    work = torch.empty(lib.nemo_topk_bytes(rows, width), dtype=torch.uint8, device=scores.device)
    check(lib.nemo_topk(pointer(scores), rows, width, None if maxima is None else pointer(maxima), pointer(lens),
                        out.shape[1], pointer(out),
                        ctypes.c_size_t(out.stride(0)), pointer(work), stream()))


def score_chunk(q: torch.Tensor, weights: torch.Tensor, k: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> None:
    """Select the positions of a request's tokens in a prompt chunk.

    Args:
        q: ``[queries, heads, 128]``
        weights: ``[queries, heads]``
        k: ``[positions, 128]``
        lens: int32 ``[queries]``, the positions that each query sees (those from 0)
        out: int32 ``[queries, top-k]``
    """
    positions = k.shape[0]
    rows = max(1, MAX_SCORES // positions)
    kt = k.T
    for start in range(0, q.shape[0], rows):
        part = slice(start, start + rows)
        scores = torch.zeros((q[part].shape[0], positions), dtype=torch.float32, device=q.device)
        if positions > out.shape[1]:  # else all positions are selected
            for h in range(q.shape[1]):
                scores.addcmul_(torch.relu_(q[part, h] @ kt).float(), weights[part, h].float().unsqueeze(1))
        topk(scores, lens[part], out[part])


def select_chunk(q: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor, pages: torch.Tensor, positions: int,
                 lens: torch.Tensor, out: torch.Tensor) -> None:
    """Select the positions of a request's tokens in a prompt chunk with the fused kernel.

    Args:
        q: ``[queries, heads, 128]``
        weights: ``[queries, heads]`` (FP32)
        cache: the indexer's key cache ``[pages, ...]``
        pages: int32, the request's pages
        positions: the request's positions in the pages (the last query sees all of them)
        lens: int32 ``[queries]``, the positions that each query sees (those from 0)
        out: int32 ``[queries, top-k]``
    """
    lens = lens.contiguous()
    if positions <= out.shape[1]:  # all positions are selected
        topk(torch.empty((q.shape[0], 1), dtype=torch.float32, device=q.device), lens, out)
        return
    q, weights, pages = q.contiguous(), weights.contiguous(), pages.int().contiguous()
    width = pages.shape[0] * PAGE
    rows = max(1, MAX_SCORES // width)
    scores = torch.empty((min(rows, q.shape[0]), width), dtype=torch.float32, device=q.device)
    maxima = torch.empty((scores.shape[0], width // TILE), dtype=torch.float32, device=q.device) \
        if TILES and width >= TILE_WIDTH else None
    for start in range(0, q.shape[0], rows):
        part = slice(start, start + rows)
        block = scores[:q[part].shape[0]]
        fused_scores(q[part], weights[part], cache, pages, lens[part], block, maxima=maxima)
        topk(block, lens[part], out[part], maxima)


def split_chunk(select: Any, q: torch.Tensor, weights: torch.Tensor, lens: torch.Tensor, out: torch.Tensor) -> None:
    """select(q, weights, lens, out) for every n-th token on each of the n GPUs, joined with an all-gather."""
    ranks = get_tensor_model_parallel_world_size()
    if ranks == 1 or q.shape[0] < ranks:
        select(q, weights, lens, out)
        return
    rank = get_tensor_model_parallel_rank()
    rows = (q.shape[0] + ranks - 1) // ranks
    mine = torch.full((rows, out.shape[1]), -1, dtype=out.dtype, device=out.device)
    count = len(range(rank, q.shape[0], ranks))
    select(q[rank::ranks], weights[rank::ranks], lens[rank::ranks], mine[:count])
    joined = tensor_model_parallel_all_gather(mine, dim=0)
    for r in range(ranks):
        out[r::ranks] = joined[r * rows:r * rows + len(range(r, q.shape[0], ranks))]


def step(q: torch.Tensor, weights: torch.Tensor, scale: float, cache: torch.Tensor, meta: Any,
         out: torch.Tensor) -> None:
    """Select the positions of the tokens of a decode step (in CUDA graphs). The weights are multiplied by scale."""
    decode = meta.decode
    pages = decode.block_table
    requests = 1 if ONE_REQUEST else decode.decode_lens.shape[0]
    n = q.shape[0] // requests
    if n * requests != q.shape[0]:
        raise NotImplementedError("Decode steps with different numbers of tokens per request")
    lens = decode.seq_lens.reshape(-1)
    if lens.shape[0] != q.shape[0]:
        lens = lens.reshape(requests, -1).expand(requests, n)
    lens = lens.contiguous().view(-1)
    width = pages.shape[1] * PAGE
    scores = torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device)
    if FUSED and q.shape[0] <= 16 and (ONE_REQUEST or pages.shape[0] == q.shape[0]):
        # The pages of each request are read once for its tokens, on the tensor cores
        step_scores(q, weights, cache, pages, lens, scores,
                    tokens_per_request(q.shape[0], meta.num_decodes, decode.decode_is_uniform, ONE_REQUEST), scale)
        step_topk(scores, lens, out)
        return
    weights = weights.float() * scale
    check(library().nemo_score(
        pointer(q), pointer(weights), pointer(cache), ctypes.c_size_t(cache.stride(0) * cache.element_size()),
        pointer(pages), ctypes.c_size_t(pages.stride(0)), pointer(lens), requests, n, pointer(scores), width, stream()))
    topk(scores, lens, out)


def indexer(q: torch.Tensor, weights: torch.Tensor, scale: float, cache: torch.Tensor, prefix: str,
            out: torch.Tensor) -> None:
    """Fill the rows of the top-k buffer for the tokens of this step. The weights are multiplied by scale."""
    metadata: Any = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):  # a dummy run
        out[:q.shape[0]] = -1
        return
    meta: Any = metadata[prefix]
    q = q.contiguous()
    if meta.prefill is not None or meta.decode is None or meta.num_decode_tokens != q.shape[0]:
        out[:q.shape[0]] = -1  # else step() writes all rows
    if meta.prefill is not None:
        scaled = weights.float() * scale
        for chunk in meta.prefill.chunks:
            rows = slice(chunk.token_start, chunk.token_end)
            # Requests are scored one by one. A request's tokens are those whose context starts where its own does (the
            # metadata's token_to_seq is the request of each context position, not of each of these tokens).
            ends = (chunk.cu_seqlen_ke - chunk.cu_seqlen_ks).int()
            total = chunk.cu_seq_lens.tolist()
            for r in range(chunk.num_reqs):
                mine = (chunk.cu_seqlen_ks == total[r]).nonzero().flatten()
                if not len(mine):
                    continue
                pages = (total[r + 1] - total[r] + PAGE - 1) // PAGE
                picked = torch.full((len(mine), out.shape[1]), -1, dtype=torch.int32, device=q.device)
                table = chunk.block_table[r, :pages]
                if FUSED:
                    positions = total[r + 1] - total[r]

                    def select(qs: torch.Tensor, ws: torch.Tensor, ls: torch.Tensor, o: torch.Tensor,
                               table: torch.Tensor = table, positions: int = positions) -> None:
                        select_chunk(qs, ws, cache, table, positions, ls, o)

                    split_chunk(select, q[rows][mine], scaled[rows][mine], ends[mine], picked)
                else:
                    score_chunk(q[rows][mine], scaled[rows][mine], keys(cache, table), ends[mine], picked)
                out[rows.start + mine] = picked
    if meta.num_decodes > 0 and meta.decode is not None:
        n = meta.num_decode_tokens
        step(q[:n], weights[:n], scale, cache, meta, out[:n])
