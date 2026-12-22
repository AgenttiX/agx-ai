"""The dense layers of Mistral 5 Nano with int8 weights (NEMOCHONK_INT8=1): half the reads of decode, half the VRAM.

The fork serves every linear layer outside the routed experts in BF16 on Ampere (its MXFP8 kernels need Hopper). Their
weights (~6 GiB with the lm_head) are read in every decode step. Here they are converted after loading to int8 with one
FP32 scale per output row and 128 inputs (int8 -> BF16 is exact, the products are summed in FP32), and computed by one
Triton kernel in decode steps (16-row tiles, narrow blocks of outputs, the inputs split for small weights), and with a
BF16 copy of the weight in a workspace and cuBLAS in prompt chunks. The layers that were trained without FP8 weights
stay in BF16: the router, the latent projections of the routed experts and the indexer's small projection, which use
the same kernel in decode steps, and the Gated DeltaProduct's convolution, decay and beta (gdp_decode_prep.py).
NEMOCHONK_INT8_LATENT=1 converts the latent projections too, which lie on the critical path between the MoE blocks
(../../../vllm-rtx-a4000-mistral5/changelog.md, "The GPU's work in decode steps"). NEMOCHONK_FUSE=1 computes the router
and the latent down-projection, which read the same input, in one launch.
"""

from collections.abc import Callable
import os
from typing import Any, NamedTuple

import torch
from torch import nn
import triton
import triton.language as tl

GROUP: int = 128
#: The smallest weight (elements) that is converted
MIN_ELEMENTS: int = 1 << 22


def enabled() -> bool:
    """Whether the dense layers are converted (NEMOCHONK_INT8, on by default)."""
    return os.environ.get("NEMOCHONK_INT8", "1") == "1"


@triton.jit
def _split_kernel(x_ptr, w_ptr, s_ptr, out_ptr, part_ptr, done_ptr, M, stride_xm, N: tl.constexpr, K: tl.constexpr,
                  SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                  INT8: tl.constexpr, STAGES: tl.constexpr):
    """The product x @ w.T for up to BLOCK_M rows; w ``[N, K]`` in BF16, or in int8 with a scale per row and 128 inputs.

    Each block of outputs is computed by SPLITS programs, one per part of the inputs, so that a small weight is read by
    enough programs. They store FP32 partial sums, and the last one to finish (done_ptr counts them, and it resets the
    count, so that CUDA graphs can replay the kernel) adds them up, in their order.
    """
    pid = tl.program_id(0)
    block, split = pid // SPLITS, pid % SPLITS
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = block * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    PART: tl.constexpr = K // SPLITS
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(split * PART, (split + 1) * PART, BLOCK_K, num_stages=STAGES):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + offs_n[:, None].to(tl.int64) * K + offs_k[None, :], mask=n_mask[:, None], other=0)
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        y = tl.dot(x, tl.trans(w.to(tl.bfloat16)))
        if INT8:
            y *= tl.load(s_ptr + offs_n * (K // 128) + k0 // 128, mask=n_mask, other=0.0)[None, :]
        acc += y
    mask = m_mask[:, None] & n_mask[None, :]
    if SPLITS > 1:
        parts = part_ptr + block * SPLITS * (BLOCK_M * BLOCK_N) + offs_m[:, None] * BLOCK_N \
            + tl.arange(0, BLOCK_N)[None, :]
        tl.store(parts + split * (BLOCK_M * BLOCK_N), acc, mask=mask)
        tl.debug_barrier()
        if tl.atomic_add(done_ptr + block, 1, sem="acq_rel") != SPLITS - 1:
            return
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for i in tl.static_range(SPLITS):
            acc += tl.load(parts + i * (BLOCK_M * BLOCK_N), mask=mask, other=0.0, cache_modifier=".cg")
        tl.store(done_ptr + block, 0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, out_ptr, N, K, stride_sn, BLOCK_N: tl.constexpr, GROUP_K: tl.constexpr):
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.program_id(1) * GROUP_K + tl.arange(0, GROUP_K)
    mask = offs_n[:, None] < N
    w = tl.load(w_ptr + offs_n[:, None].to(tl.int64) * K + offs_k[None, :], mask=mask, other=0).to(tl.float32)
    scale = tl.load(s_ptr + offs_n.to(tl.int64) * stride_sn + tl.program_id(1), mask=offs_n < N, other=0.0)
    tl.store(out_ptr + offs_n[:, None].to(tl.int64) * K + offs_k[None, :], (w * scale[:, None]).to(tl.bfloat16),
             mask=mask)


@triton.jit
def _part(x_ptr, w_ptr, s_ptr, out_ptr, part_ptr, done_ptr, pid, M, stride_xm, N: tl.constexpr, K: tl.constexpr,
          SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, INT8: tl.constexpr,
          STAGES: tl.constexpr):
    """One program of _split_kernel (program pid), for _dual_kernel."""
    block, split = pid // SPLITS, pid % SPLITS
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = block * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    PART: tl.constexpr = K // SPLITS
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(split * PART, (split + 1) * PART, BLOCK_K, num_stages=STAGES):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + offs_n[:, None].to(tl.int64) * K + offs_k[None, :], mask=n_mask[:, None], other=0)
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        y = tl.dot(x, tl.trans(w.to(tl.bfloat16)))
        if INT8:
            y *= tl.load(s_ptr + offs_n * (K // 128) + k0 // 128, mask=n_mask, other=0.0)[None, :]
        acc += y
    mask = m_mask[:, None] & n_mask[None, :]
    if SPLITS > 1:
        parts = part_ptr + block * SPLITS * (BLOCK_M * BLOCK_N) + offs_m[:, None] * BLOCK_N \
            + tl.arange(0, BLOCK_N)[None, :]
        tl.store(parts + split * (BLOCK_M * BLOCK_N), acc, mask=mask)
        tl.debug_barrier()
        if tl.atomic_add(done_ptr + block, 1, sem="acq_rel") == SPLITS - 1:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for i in tl.static_range(SPLITS):
                acc += tl.load(parts + i * (BLOCK_M * BLOCK_N), mask=mask, other=0.0, cache_modifier=".cg")
            tl.store(done_ptr + block, 0)
            tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dual_kernel(x_ptr, wa_ptr, sa_ptr, outa_ptr, parta_ptr, wb_ptr, sb_ptr, outb_ptr, partb_ptr, done_ptr, M,
                 stride_xm, K: tl.constexpr, BLOCK_M: tl.constexpr, NA: tl.constexpr, SPLITS_A: tl.constexpr,
                 BLOCK_NA: tl.constexpr, BLOCK_KA: tl.constexpr, INT8_A: tl.constexpr, STAGES_A: tl.constexpr,
                 NB: tl.constexpr, SPLITS_B: tl.constexpr, BLOCK_NB: tl.constexpr, BLOCK_KB: tl.constexpr,
                 INT8_B: tl.constexpr, STAGES_B: tl.constexpr):
    """Two products of the same x in one launch (the router and the latent down-projection).

    The first programs compute x @ wa.T, the others x @ wb.T, each as _split_kernel with the same tiles, so that the
    results are the same sum by sum (other tiles were 1.3 us faster, with sums in another order).
    """
    pid = tl.program_id(0)
    BLOCKS_A: tl.constexpr = (NA + BLOCK_NA - 1) // BLOCK_NA
    if pid < BLOCKS_A * SPLITS_A:
        _part(x_ptr, wa_ptr, sa_ptr, outa_ptr, parta_ptr, done_ptr, pid, M, stride_xm, NA, K, SPLITS_A, BLOCK_M,
              BLOCK_NA, BLOCK_KA, INT8_A, STAGES_A)
    else:
        _part(x_ptr, wb_ptr, sb_ptr, outb_ptr, partb_ptr, done_ptr + BLOCKS_A, pid - BLOCKS_A * SPLITS_A, M,
              stride_xm, NB, K, SPLITS_B, BLOCK_M, BLOCK_NB, BLOCK_KB, INT8_B, STAGES_B)


# The kernels, typed for launching with constexpr and launch options (Triton's stubs do not take them)
_SPLIT: Any = _split_kernel
_DUAL: Any = _dual_kernel
_DEQUANT: Any = _dequant_kernel


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """int8 ``[N, K]`` and FP32 scales ``[N, K / 128]`` of a weight (K a multiple of 128)."""
    n, k = weight.shape
    groups = weight.float().view(n, k // GROUP, GROUP)
    scale = groups.abs().amax(dim=-1).clamp_min(1e-12) / 127.0
    q = torch.round(groups / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(n, k)
    return q, scale.contiguous()


#: The BF16 copy of a weight for prompt chunks (reused by all layers)
_WORKSPACE: dict[torch.device, torch.Tensor] = {}


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The BF16 weight, in a workspace that the next call overwrites."""
    n, k = q.shape
    work = _WORKSPACE.get(q.device)
    if work is None or work.numel() < n * k:
        work = _WORKSPACE[q.device] = torch.empty(n * k, dtype=torch.bfloat16, device=q.device)
    out = work[:n * k].view(n, k)
    _DEQUANT[(triton.cdiv(n, 32), k // GROUP)](q, scale, out, n, k, scale.stride(0), BLOCK_N=32, GROUP_K=GROUP,
                                                num_warps=4)
    return out


class Tiles(NamedTuple):
    """The tiles of _split_kernel."""

    splits: int
    block_n: int
    block_k: int
    warps: int
    stages: int


def tiles(n: int, k: int, int8: bool) -> Tiles:
    """The fastest tiles for 3 rows from sweeps on the RTX 3090 with 40 distinct weights (README.md).

    Large weights are read by enough programs without splits.
    """
    if not int8:
        out = Tiles(1, 16, 64, 2, 4) if n > 1024 else Tiles(6, 16, 64, 2, 4) if n <= 512 else Tiles(4, 16, 128, 2, 2)
    elif n <= 1024:
        out = Tiles(6, 32, 64, 4, 4)
    elif n <= 4096:
        out = Tiles(4 if k > 3072 else 3, 32, 128, 4, 2)
    else:
        out = Tiles(1, 64 if 8192 <= n < 65536 else 32, 128, 4, 5)
    part = k // out.splits
    if k % out.splits or part % out.block_k:
        return out._replace(splits=1)
    return out


#: Counters of the finished splits per block of outputs, zero between the launches (made by convert(), as they must not
#: be in a CUDA graph's memory pool). Kernels that can run at the same time on other streams (the prediction of the next
#: block's experts, agx_offload.py) need their own: they would add to the counts of the other kernel's blocks.
_DONE: dict[torch.device, torch.Tensor] = {}
_SIDE_DONE: dict[torch.device, torch.Tensor] = {}
_HOT_DONE: dict[torch.device, torch.Tensor] = {}


def small_linear(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor | None = None,
                 out_dtype: torch.dtype | None = None, counters: dict[torch.device, torch.Tensor] = _DONE
                 ) -> torch.Tensor:
    """``x @ w.T`` for up to 16 rows of BF16 x ``[M, K]``, w in BF16 or in int8 with its scales (contiguous).

    counters: _DONE, or on a stream next to the model's those of its own.
    """
    if x.stride(-1) != 1:
        x = x.contiguous()
    m, k = x.shape
    n = w.shape[0]
    tile = tiles(n, k, scale is not None)
    blocks = triton.cdiv(n, tile.block_n)
    done = counters[x.device]
    out = torch.empty((m, n), dtype=out_dtype or x.dtype, device=x.device)
    parts = out if tile.splits == 1 else torch.empty(blocks * tile.splits * 16 * tile.block_n, dtype=torch.float32,
                                                     device=x.device)
    assert tile.splits == 1 or blocks <= done.numel()
    _SPLIT[(blocks * tile.splits,)](
        x, w, w if scale is None else scale, out, parts, done, m, x.stride(0), N=n, K=k, SPLITS=tile.splits, BLOCK_M=16,
        BLOCK_N=tile.block_n, BLOCK_K=tile.block_k, INT8=scale is not None, STAGES=tile.stages, num_warps=tile.warps)
    return out


def linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """``x @ dequantized(q).T`` for BF16 x ``[..., K]``: the int8 kernel up to 16 rows, cuBLAS on a BF16 copy above."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    n = q.shape[0]
    if x2.shape[0] > 16:
        return torch.mm(x2, dequantize(q, scale).t(), out_dtype=out_dtype or x.dtype).view(*shape[:-1], n)
    return small_linear(x2, q, scale, out_dtype).view(*shape[:-1], n)


class Int8Method:
    """A stand-in for a layer's UnquantizedLinearMethod with its weight in int8."""

    def __init__(self, original: Any) -> None:
        self.original: Any = original

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """The layer's output."""
        out = linear(x, layer.agx_q, layer.agx_scale)
        return out + bias if bias is not None else out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


def reduce_in_parts(layer: Any) -> None:
    """Let a converted RowParallelLinear send its output to the other GPU in parts while it computes (agx_push.py).

    For prompt chunks between two GPUs with NEMOCHONK_PUSH=1; everything else takes the layer's own forward.
    """
    from vllm.models.mistral.mistral_large5.nvidia import agx_push  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    forward: Callable[[torch.Tensor], Any] = layer.forward

    def pipelined(x: torch.Tensor) -> Any:
        push = agx_push.INSTALLED
        if (push is None or not layer.reduce_results or not layer.input_is_parallel or layer.bias is not None
                or not isinstance(x, torch.Tensor) or x.dim() != 2 or x.shape[0] <= 16):
            return forward(x)
        shape = (x.shape[0], layer.agx_q.shape[0])
        if not push.takes_parts(shape, x.dtype):
            return forward(x)
        rows_first = x if x.stride(-1) == 1 else x.contiguous()
        w = dequantize(layer.agx_q, layer.agx_scale).t()
        out = push.reduce_parts(lambda rows, part: torch.mm(rows_first[rows], w, out=part), shape, x)
        return (out, None) if layer.return_bias else out

    layer.forward = pipelined


class SmallMethod:
    """A stand-in for a small layer's UnquantizedLinearMethod: its BF16 weight with the split kernel up to 16 rows."""

    def __init__(self, original: Any) -> None:
        self.original: Any = original

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """The layer's output."""
        if x.dim() != 2 or x.shape[0] > 16 or x.dtype != torch.bfloat16 or bias is not None:
            return self.original.apply(layer, x, bias)
        return small_linear(x, layer.weight)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


#: Small layers in BF16, as in the training (the others were trained with FP8 weights)
SMALL: tuple[str, ...] = ("routed_expert_down_proj", "routed_expert_up_proj", "wk_weights_proj")
#: Layers below MIN_ELEMENTS that are converted too: the indexer's wq_b, and the Gated DeltaProduct's o_proj (3072 x 768
#: with TP 2: 8.9 instead of 20.9 us in cuBLAS, 30 times per decode step; NEMOCHONK_INT8_OPROJ=0: BF16)
SMALL_INT8: tuple[str, ...] = ("wq_b",)
#: The latent projections of the routed experts in int8 too (NEMOCHONK_INT8_LATENT=1), between the MoE blocks
LATENT: tuple[str, ...] = ("routed_expert_down_proj", "routed_expert_up_proj")


def small_int8() -> tuple[str, ...]:
    """The layers below MIN_ELEMENTS that are converted, by the environment variables."""
    out = SMALL_INT8
    if os.environ.get("NEMOCHONK_INT8_OPROJ", "1") == "1":
        out += ("o_proj",)
    if os.environ.get("NEMOCHONK_INT8_LATENT", "0") == "1":
        out += LATENT
    return out


def route(gate: nn.Module, x: torch.Tensor, side: bool = False) -> torch.Tensor:
    """The FP32 logits of the router (a GateLinear, see convert()); side: on another stream (small_linear()).

    The fork multiplies in FP32. The checkpoint's weights are BF16, as is x, so the products with the BF16 weights are
    the same: the logits differ only by the order of the FP32 sum.
    """
    w = getattr(gate, "agx_w", None)
    if w is None or x.dtype != torch.bfloat16:
        return gate(x)[0]
    if x.shape[0] > 16:
        return torch.mm(x, w.t(), out_dtype=torch.float32)
    return small_linear(x, w, out_dtype=torch.float32, counters=_SIDE_DONE if side else _DONE)


def fused() -> bool:
    """Whether the router and the latent down-projection share a launch (NEMOCHONK_FUSE=1, off by default)."""
    return os.environ.get("NEMOCHONK_FUSE", "0") == "1"


def _weight(layer: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """A small layer's weight for the split kernel: int8 with its scales (Int8Method), or BF16 (SmallMethod)."""
    method = getattr(layer, "quant_method", None)
    if isinstance(method, Int8Method):
        return layer.agx_q, layer.agx_scale
    weight = getattr(layer, "weight", None)
    if isinstance(method, SmallMethod) and weight is not None and getattr(layer, "bias", None) is None:
        return weight, None
    return None


def hot_linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """layer(x) of a small layer in a decode step, on the hot experts' stream (agx_offload.py), or None."""
    weight = _weight(layer)
    if weight is None or x.dim() != 2 or x.shape[0] > 16 or x.dtype != torch.bfloat16:
        return None
    return small_linear(x, *weight, counters=_HOT_DONE)


def route_down(gate: nn.Module, down: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The router's FP32 logits and the latent down-projection of the same x in one launch, or None.

    For decode steps; None where the fused kernel does not apply. The same results as route() and the layer, sum by sum.
    """
    w = getattr(gate, "agx_w", None)
    down_weight = _weight(down)
    if (not fused() or w is None or down_weight is None or x.dim() != 2 or x.shape[0] > 16
            or x.dtype != torch.bfloat16):
        return None
    if x.stride(-1) != 1:
        x = x.contiguous()
    m, k = x.shape
    wb, sb = down_weight
    na, nb = w.shape[0], wb.shape[0]
    ta, tb = tiles(na, k, False), tiles(nb, k, sb is not None)
    blocks_a, blocks_b = triton.cdiv(na, ta.block_n), triton.cdiv(nb, tb.block_n)
    done = _DONE[x.device]
    assert blocks_a + blocks_b <= done.numel()
    logits = torch.empty((m, na), dtype=torch.float32, device=x.device)
    routed = torch.empty((m, nb), dtype=x.dtype, device=x.device)
    part_a = logits if ta.splits == 1 else torch.empty(blocks_a * ta.splits * 16 * ta.block_n, dtype=torch.float32,
                                                       device=x.device)
    part_b = routed if tb.splits == 1 else torch.empty(blocks_b * tb.splits * 16 * tb.block_n, dtype=torch.float32,
                                                       device=x.device)
    _DUAL[(blocks_a * ta.splits + blocks_b * tb.splits,)](
        x, w, w, logits, part_a, wb, wb if sb is None else sb, routed, part_b, done, m, x.stride(0), K=k, BLOCK_M=16,
        NA=na, SPLITS_A=ta.splits, BLOCK_NA=ta.block_n, BLOCK_KA=ta.block_k, INT8_A=False, STAGES_A=ta.stages,
        NB=nb, SPLITS_B=tb.splits, BLOCK_NB=tb.block_n, BLOCK_KB=tb.block_k, INT8_B=sb is not None,
        STAGES_B=tb.stages, num_warps=max(ta.warps, tb.warps))
    return logits, routed


def convert(model: nn.Module) -> tuple[int, int]:
    """Convert the large BF16 linear layers of a model (once). Returns the layers and the bytes saved."""
    from vllm.model_executor.layers.linear import (  # noqa: PLC0415
        LinearBase,
        RowParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead  # noqa: PLC0415

    layers, saved = 0, 0
    converted = small_int8()
    device = next(model.parameters()).device
    if device not in _DONE:
        _DONE[device] = torch.zeros(4096, dtype=torch.int32, device=device)
        _SIDE_DONE[device] = torch.zeros(4096, dtype=torch.int32, device=device)
        _HOT_DONE[device] = torch.zeros(4096, dtype=torch.int32, device=device)
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if not isinstance(module, LinearBase | ParallelLMHead) or not isinstance(method, UnquantizedLinearMethod):
            continue
        weight = getattr(module, "weight", None)
        leaf = name.split(".")[-1]
        if leaf == "gate" and weight is not None and weight.dtype == torch.float32:
            half = weight.data.to(torch.bfloat16).contiguous()
            if torch.equal(half.float(), weight.data):  # as in the checkpoint: FP32 only for the fork's FP32 products
                module.register_buffer("agx_w", half, persistent=False)
                saved += weight.numel() * 2
                weight.data = torch.empty((0, weight.shape[1]), dtype=torch.float32, device=weight.device)
            continue
        if (leaf in SMALL and leaf not in converted and weight is not None and weight.dtype == torch.bfloat16
                and weight.is_contiguous()):
            small: Any = module
            small.quant_method = SmallMethod(method)
            continue
        if (weight is None or weight.dtype != torch.bfloat16 or weight.dim() != 2 or weight.shape[1] % GROUP
                or (weight.numel() < MIN_ELEMENTS and leaf not in converted) or leaf == "gate" or "conv1d" in name):
            continue
        q, scale = quantize(weight.data)
        module.register_buffer("agx_q", q, persistent=False)
        module.register_buffer("agx_scale", scale, persistent=False)
        saved += weight.numel() * 2 - q.numel() - scale.numel() * 4
        # The BF16 weight is released; its parameter stays as an empty placeholder for code that reads its dtype.
        weight.data = torch.empty((0, weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
        layer: Any = module
        layer.quant_method = Int8Method(method)
        if type(layer).forward is RowParallelLinear.forward:
            reduce_in_parts(layer)
        layers += 1
    torch.cuda.empty_cache()
    return layers, saved
