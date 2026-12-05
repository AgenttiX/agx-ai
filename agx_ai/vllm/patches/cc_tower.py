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

stage_offloaded_weights() copies the weights of towers in pinned RAM (UVA offloading) to the GPU per module.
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


def cc_gemm(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """X [M, K] times w [N, K]^T (+ bias [N]), all FP16 and contiguous, K a multiple of 8: [M, N] FP16."""
    return _load_ext().cc_gemm(x, w, bias, _use_fp32())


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
