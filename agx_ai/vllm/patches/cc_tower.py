# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415, PLW0603  (runs inside vLLM: a lazy import of the JIT loader, module state)
"""agx-ai patch: vision and audio towers on the CUDA cores (VLLM_CUDA_CORE_TOWER=1).

For GPUs whose cuBLAS GEMMs are slow, e.g. the T550 (TU117, no usable tensor cores): there, cuBLAS ran the FP16
GEMMs of Gemma 4 26B-A4B's vision tower at 0.37 TFLOPS and FP32 at 0.48, while its CUDA cores sustain 3.2 TFLOPS of
FP32 FMAs. Three changes made the tower 3.6 times as fast for a 1280x960 image (9.6 -> 2.7 s), with the same error
against an FP32 reference:

- The unquantized linear layers on cc_gemm.cu (next to this file, compiled on first use with torch's JIT extension
  loader): FP16 inputs and FP32 sums, 1.6-2.0 TFLOPS for the tower's shapes, 4.4-4.8 times cuBLAS. With
  VLLM_CC_GEMM_HALF2=1, half2 FMAs with FP16 sums over 32 values of K: the tower 18 % faster, but with 10-50 % more
  error against FP32.
- The attention of transformers' towers on cc_attn of cc_gemm.cu (FP32 sums and softmax, 1.4-1.6 times PyTorch's
  FP32 SDPA for head size 72, 1.1 for 64; the tower 9-10 % faster) and otherwise in FP32 (PyTorch's SDPA: 0.9-1.0
  TFLOPS in FP32, 0.42 in FP16).

cc_gemm_bf16w() and cc_attn_fp32() are for a tower computed in FP32 with BF16 weights (cpu_vision.py's StreamedTower).

stage_offloaded_weights() copies the weights of towers in pinned RAM (UVA offloading) to the GPU per module.

With VLLM_CUDA_CORE_LINEAR=1 (all models) or a comma-separated list of model types (e.g. qwen4_exp_text, the
model_type of the text config), the unquantized FP16 linear layers of the language model run on cc_gemm in prefills
(use_cuda_cores_for_linears, called after the weights are loaded): Qwen4-35B-A3B keeps its router, the Gated
DeltaNet's a/b projections and the QSA indexer's projection unquantized, which cuBLAS ran at 0.3-0.6 TFLOPS on the
T550 (1.7 s of a 4352-token prefill); cc_gemm is 2.2-7 times as fast for those shapes with the same error. Batches of
up to 4 rows (decode) take cc_gemv instead, a warp per output column: for one row 13 instead of 17 us for the router
(256 x 2048) and 4.7 instead of 10.4 us for 64 columns; cuBLAS ran 2-4 rows at ~5 GB/s, 9-15 times as slow. Narrower
layers (such as the 1-column shared-expert gate) stay on cuBLAS.
"""

import logging
import os
from pathlib import Path
import threading
from typing import Any

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

logger: logging.Logger = init_logger(__name__)

_ATTN = "agx_sdpa_fp32"
_ext = None
_ext_lock = threading.Lock()


def enabled() -> bool:
    """Whether the towers run on the CUDA cores (VLLM_CUDA_CORE_TOWER=1)."""
    return os.environ.get("VLLM_CUDA_CORE_TOWER", "0") == "1" and torch.cuda.is_available()


def _load_ext() -> Any:
    """The compiled GEMM (compiled on the first call)."""
    global _ext
    with _ext_lock:
        if _ext is None:
            from torch.utils.cpp_extension import load

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
            logger.info("Compiling the CUDA-core GEMM for sm_%s (cached in TORCH_EXTENSIONS_DIR)", arch)
            _ext = load(
                name=f"agx_cc_gemm_sm{arch}",
                sources=[str(Path(__file__).resolve().parent / "cc_gemm.cu")],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            )
    return _ext


_fp32: bool | None = None


def _use_fp32() -> bool:
    """Whether cc_gemm sums in FP32: unless VLLM_CC_GEMM_HALF2=1 on sm_70+ (Pascal's FP16 is a fraction of FP32)."""
    global _fp32
    if _fp32 is None:
        _fp32 = os.environ.get("VLLM_CC_GEMM_HALF2", "0") != "1" or torch.cuda.get_device_capability()[0] < 7
    return _fp32


def cc_gemv(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """X [M <= 4, K] times w [N, K]^T (+ bias [N]), all FP16, contiguous and 16-byte aligned, K a multiple of 8."""
    return _load_ext().cc_gemv(x, w, bias)


def cc_gemm(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """X [M, K] times w [N, K]^T (+ bias [N]), all FP16 and contiguous, K a multiple of 8: [M, N] FP16."""
    return _load_ext().cc_gemm(x, w, bias, _use_fp32())


def cc_gemm_bf16w(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """X [M, K] in FP32 times w [N, K]^T in BF16 (+ bias [N] in FP32), contiguous, K a multiple of 8: [M, N] FP32."""
    return _load_ext().cc_gemm_bf16w(x, w, bias)


def cc_attn_fp32(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, scale: float) -> None:
    """Bidirectional FP32 attention into out: q and out [N, H, 72], k and v [Nk, H, 72], any strides of N and H."""
    _load_ext().cc_attn_fp32(q, k, v, out, scale)


class CudaCoreLinearMethod(UnquantizedLinearMethod):
    """An unquantized linear layer of a tower on cc_gemm (FP16 with K a multiple of 8; otherwise as before)."""

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """The layer's output for x."""
        w = layer.weight
        k = x.shape[-1]
        if x.dtype != torch.float16 or w.dtype != torch.float16 or k % 8 != 0 or not w.is_contiguous():
            return super().apply(layer, x, bias)
        out = cc_gemm(x.reshape(-1, k).contiguous(), w, None if bias is None else bias.to(torch.float16).contiguous())
        return out.reshape(*x.shape[:-1], w.shape[0])


def linear_enabled(model_types: tuple[str, ...] = ()) -> bool:
    """Whether the model's unquantized linear layers run on cc_gemm (prefills) and cc_gemv (decode).

    VLLM_CUDA_CORE_LINEAR is 1 (all models) or lists one of the model's types (comma-separated).
    """
    value = os.environ.get("VLLM_CUDA_CORE_LINEAR", "0")
    listed = {t.strip() for t in value.split(",")}
    return torch.cuda.is_available() and (value == "1" or any(t in listed for t in model_types))


class PrefillCudaCoreLinearMethod(CudaCoreLinearMethod):
    """CudaCoreLinearMethod for batches where cc_gemm or cc_gemv beat cuBLAS on the T550, cuBLAS otherwise.

    Measured for K = 2048: cc_gemm 2-7 times as fast from 128 rows for 128+ columns and from 512 rows for 32+ columns;
    slower for fewer rows or columns (e.g. 1 column: 0.85 instead of 0.11 ms for 2176 rows). cc_gemv for up to 4 rows
    (decode): 1.05-2.2 times as fast for one row, 9-15 times for 2-4 rows.
    """

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """The layer's output for x."""
        w = layer.weight
        n = w.shape[0]
        k = x.shape[-1]
        m = x.numel() // k
        if m <= 4 and x.dtype == torch.float16 and k % 8 == 0:
            x2 = x.reshape(m, k).contiguous()
            if x2.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0:
                b = None if bias is None else bias.to(torch.float16).contiguous()
                return cc_gemv(x2, w, b).reshape(*x.shape[:-1], n)
        if (n >= 128 and m >= 128) or (n >= 32 and m >= 512):
            return super().apply(layer, x, bias)
        return UnquantizedLinearMethod.apply(self, layer, x, bias)


def use_cuda_cores_for_linears(model: nn.Module) -> int:
    """Put the unquantized FP16 linear layers with weights on the GPU on cc_gemm/cc_gemv; returns their count."""
    count = 0
    for module in model.modules():
        if type(getattr(module, "quant_method", None)) is not UnquantizedLinearMethod:
            continue
        w = getattr(module, "weight", None)
        if (
            isinstance(w, torch.Tensor)
            and w.is_cuda
            and not getattr(w, "_vllm_is_uva_offloaded", False)
            and w.dtype == torch.float16
            and w.dim() == 2
            and w.shape[0] >= 32
            and w.shape[1] % 8 == 0
            and w.is_contiguous()
        ):
            module.quant_method = PrefillCudaCoreLinearMethod()
            count += 1
    if count:
        _load_ext()
        logger.info("%d unquantized linear layers on the CUDA cores (VLLM_CUDA_CORE_LINEAR)", count)
    return count


_CC_ATTN_HEAD_SIZES = (64, 72)


def _sdpa_fp32(module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
               attention_mask: torch.Tensor | None, **kwargs: Any) -> tuple[torch.Tensor, Any]:
    """Transformers' SDPA attention on cc_attn where it applies, otherwise with FP32 inputs.

    The output is in the inputs' dtype. cc_attn: FP16 inputs of head size 64 or 72, bidirectional, no mask or a boolean
    one, no dropout, softcap or position bias.
    """
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    scaling = kwargs.get("scaling")
    if (
        query.dtype == torch.float16
        and key.dtype == value.dtype == torch.float16
        and query.shape[-1] in _CC_ATTN_HEAD_SIZES
        and (attention_mask is None or attention_mask.dtype == torch.bool)
        and not kwargs.get("dropout")
        and kwargs.get("softcap") is None
        and kwargs.get("position_bias") is None
        and kwargs.get("is_causal", getattr(module, "is_causal", False)) is not True
        and all(t.stride(-1) == 1 and t.stride(-2) % 8 == 0 and t.data_ptr() % 16 == 0 for t in (query, key, value))
    ):
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        return _load_ext().cc_attn(query, key, value, attention_mask, float(scale)), None
    if attention_mask is not None and attention_mask.is_floating_point():
        attention_mask = attention_mask.float()
    out, weights = sdpa_attention_forward(module, query.float(), key.float(), value.float(), attention_mask, **kwargs)
    return out.to(query.dtype), weights


_registered = False


def _register_attention() -> None:
    """Register _sdpa_fp32 with transformers, with the SDPA masks (other names get other mask formats)."""
    global _registered
    if not _registered:
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        from transformers.modeling_utils import AttentionInterface

        AttentionInterface.register(_ATTN, _sdpa_fp32)
        AttentionMaskInterface.register(_ATTN, sdpa_mask)
        _registered = True


def stage_offloaded_weights(tower: nn.Module) -> int:
    """Copy the UVA-offloaded weights of each module of the tower to the GPU for its forward; returns the modules.

    Read in place over PCIe, the weights of a GEMM are fetched again for every tile of output rows (20 times for the
    2520 patches of a 1280x960 image with the 128-row tiles of cc_gemm.cu). One copy per module and call by the copy
    engines reads them once. The copy is freed after the module's forward, so the VRAM holds the weights of one module
    at a time (at most 10 MB for Gemma 4 26B-A4B). Independent of VLLM_CUDA_CORE_TOWER; GEMMA4_TOWER_STAGE=0 reads them
    in place.
    """
    if os.environ.get("GEMMA4_TOWER_STAGE", "1") == "0":
        return 0

    def pre_hook(mod: nn.Module, args: object) -> None:
        params = mod._agx_uva_params  # noqa: SLF001
        mod._agx_uva_data = [p.data for p in params]  # noqa: SLF001
        for p in params:
            gpu = torch.empty_like(p.data)
            gpu.copy_(p.data, non_blocking=True)
            p.data = gpu

    def post_hook(mod: nn.Module, args: object, output: object) -> None:
        for p, data in zip(mod._agx_uva_params, mod.__dict__.pop("_agx_uva_data", ()), strict=False):  # noqa: SLF001
            p.data = data

    count = 0
    for module in tower.modules():
        params = [p for p in module.parameters(recurse=False) if getattr(p, "_vllm_is_uva_offloaded", False)]
        if params:
            module._agx_uva_params = params  # noqa: SLF001
            module.register_forward_pre_hook(pre_hook)
            module.register_forward_hook(post_hook)
            count += 1
    return count


def use_cuda_cores(tower: nn.Module) -> int:
    """Put the tower's unquantized vLLM linear layers on cc_gemm and its SDPA attention in FP32; returns the layers."""
    _load_ext()
    count = 0
    for module in tower.modules():
        if type(getattr(module, "quant_method", None)) is UnquantizedLinearMethod:
            module.quant_method = CudaCoreLinearMethod()
            count += 1
        config = getattr(module, "config", None)
        if config is not None and getattr(config, "_attn_implementation", None) == "sdpa":
            _register_attention()
            config._attn_implementation = _ATTN  # noqa: SLF001
    return count
