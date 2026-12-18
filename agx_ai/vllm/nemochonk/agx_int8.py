"""The dense layers of Mistral 5 Nano with int8 weights (NEMOCHONK_INT8=1): half the reads of decode, half the VRAM.

The fork serves every linear layer outside the routed experts in BF16 on Ampere (its MXFP8 kernels need Hopper). Their
weights (~6 GiB with the lm_head) are read in every decode step. Here they are converted after loading to int8 with one
FP32 scale per output row and 128 inputs (int8 -> BF16 is exact, the products are summed in FP32), and computed by one
Triton kernel: 16-row tiles and narrow column blocks for decode steps (enough programs without split-K), larger tiles
for prompt chunks a BF16 copy of the weight in a workspace and cuBLAS. The router (FP32), the Gated DeltaProduct's
convolution, decay/beta and output projections and other small layers stay as they are.
"""

import os
from typing import Any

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
def _w8_kernel(x_ptr, w_ptr, s_ptr, out_ptr, M, N, K, K_SPLIT, stride_xm, stride_wn, stride_sn, stride_om, stride_os,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_K: tl.constexpr,
               STAGES: tl.constexpr):
    """out[split] = x[:, split's K] @ w[:, split's K].T (one split: the output itself)."""
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_start = pid_s * K_SPLIT
    for k0 in tl.range(k_start, tl.minimum(k_start + K_SPLIT, K), BLOCK_K, num_stages=STAGES):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        w = tl.load(w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.bfloat16)
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0)
        scale = tl.load(s_ptr + offs_n.to(tl.int64) * stride_sn + k0 // GROUP_K, mask=n_mask, other=0.0)
        acc += tl.dot(x, tl.trans(w)) * scale[None, :]
    tl.store(out_ptr + pid_s * stride_os + offs_m[:, None] * stride_om + offs_n[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, out_ptr, N, K, stride_sn, BLOCK_N: tl.constexpr, GROUP_K: tl.constexpr):
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.program_id(1) * GROUP_K + tl.arange(0, GROUP_K)
    mask = offs_n[:, None] < N
    w = tl.load(w_ptr + offs_n[:, None].to(tl.int64) * K + offs_k[None, :], mask=mask, other=0).to(tl.float32)
    scale = tl.load(s_ptr + offs_n.to(tl.int64) * stride_sn + tl.program_id(1), mask=offs_n < N, other=0.0)
    tl.store(out_ptr + offs_n[:, None].to(tl.int64) * K + offs_k[None, :], (w * scale[:, None]).to(tl.bfloat16),
             mask=mask)


# The kernels, typed for launching with constexpr and launch options (Triton's stubs do not take them)
_W8: Any = _w8_kernel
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


def linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """``x @ dequantized(q).T`` for BF16 x ``[..., K]``: the int8 kernel up to 16 rows, cuBLAS on a BF16 copy above."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n = q.shape[0]
    dtype = out_dtype or x.dtype
    if m > 16:
        return torch.mm(x2, dequantize(q, scale).t(), out_dtype=dtype).view(*shape[:-1], n)
    # Tiles from a sweep on the RTX 3090 with 40 distinct weights (README.md); split-K was never faster.
    block_n = 64 if 16384 <= n < 65536 else 32
    out = torch.empty((m, n), dtype=dtype, device=x.device)
    _W8[(triton.cdiv(n, block_n), 1)](x2, q, scale, out, m, n, k, k, x2.stride(0), q.stride(0), scale.stride(0),
                                      n, 0, BLOCK_M=16, BLOCK_N=block_n, BLOCK_K=GROUP, GROUP_K=GROUP, STAGES=5,
                                      num_warps=4)
    return out.view(*shape[:-1], n)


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


def convert(model: nn.Module) -> tuple[int, int]:
    """Convert the large BF16 linear layers of a model (once). Returns the layers and the bytes saved."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod  # noqa: PLC0415
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead  # noqa: PLC0415

    layers, saved = 0, 0
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if not isinstance(module, LinearBase | ParallelLMHead) or not isinstance(method, UnquantizedLinearMethod):
            continue
        weight = getattr(module, "weight", None)
        if (weight is None or weight.dtype != torch.bfloat16 or weight.dim() != 2 or weight.numel() < MIN_ELEMENTS
                or weight.shape[1] % GROUP or "gate" in name.split(".")[-1] or "conv1d" in name
                # Small layers (e.g. the Gated DeltaProduct's output projection, 3072 x 1536) are faster in BF16
                or (weight.shape[0] <= 3072 and weight.shape[1] <= 1536)):
            continue
        q, scale = quantize(weight.data)
        module.register_buffer("agx_q", q, persistent=False)
        module.register_buffer("agx_scale", scale, persistent=False)
        saved += weight.numel() * 2 - q.numel() - scale.numel() * 4
        # The BF16 weight is released; its parameter stays as an empty placeholder for code that reads its dtype.
        weight.data = torch.empty((0, weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
        layer: Any = module
        layer.quant_method = Int8Method(method)
        layers += 1
    torch.cuda.empty_cache()
    return layers, saved
