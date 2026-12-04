"""Routing bias toward the experts outside the CPU (agx-ai, Qwen3.8-Flash-Next), after Millie Runtime's hot experts.

In decode, the CPU computes the cold experts and is the slowest part of a step; the RTX 3090 holds 24 hot experts
per layer and the Radeon VII 135 more. Millie Runtime's low-memory mode adds a bias to the router logits of the
experts in memory, so that a token picks one of them instead of a slightly better cold expert, and computes the
mixture weights from the original logits (normalized over the selected experts). This does the same in decode steps
(at most ``QWEN38_ROUTE_BIAS_MAX_TOKENS`` tokens): ``QWEN38_ROUTE_BIAS`` is the bias added to the logits of the
GPU's and the Radeon VII's experts (0 = off). Prefill keeps the model's own routing. It changes the model's output,
so its value is chosen with the quality test.

For measurements, ``QWEN38_ROUTE_BIAS_FILE`` names a file whose number replaces the bias when it changes (checked at
each prefill step; 0 there gives the model's own top-k routing): the hook is installed if either is set.
"""

# ruff: noqa: PLC0415, PLW0603, SLF001, PTH116  (runs inside the runtime: lazy imports, module state, the router's method)
from __future__ import annotations

import logging
import os
from typing import Any

logger: logging.Logger = logging.getLogger("vllm.agx_route_bias")

BIAS = float(os.environ.get("QWEN38_ROUTE_BIAS", "0") or 0)
MAX_TOKENS = int(os.environ.get("QWEN38_ROUTE_BIAS_MAX_TOKENS", "8"))
WITH_RVII = os.environ.get("QWEN38_ROUTE_BIAS_RVII", "1") == "1"
BIAS_FILE: str = os.environ.get("QWEN38_ROUTE_BIAS_FILE", "")

_mask: Any = None  # [layers, experts] float32 on the GPU: BIAS for the resident experts, else 0
_filled = False
_file_mtime: float | None = None


def _check_file() -> bool:
    """Read the bias from QWEN38_ROUTE_BIAS_FILE if it has changed; True if it has."""
    global BIAS, _file_mtime
    if not BIAS_FILE:
        return False
    try:
        mtime = os.stat(BIAS_FILE).st_mtime
        if mtime == _file_mtime:
            return False
        _file_mtime = mtime
        with open(BIAS_FILE) as f:  # noqa: PTH123 (plain open, as in rvii_prefill.py)
            BIAS = float(f.read().strip() or 0)
    except (OSError, ValueError) as e:
        logger.warning("Routing bias file %s: %s", BIAS_FILE, e)
        return False
    return True


def _find_router(module: Any) -> Any:
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

    seen = set()
    stack = [module]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, BaseRouter):
            return obj
        values = vars(obj).values() if hasattr(obj, "__dict__") else ()
        stack.extend(v for v in values if hasattr(v, "__dict__") and not isinstance(v, type)
                     and type(v).__module__.startswith("vllm"))
    return None


def _refresh(device: Any) -> None:
    """Fill the mask once the hot sets and the Radeon VII's sets are known (outside CUDA graph capture)."""
    global _filled
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        cpu_experts,
        rvii_prefill,
    )

    hot = getattr(cpu_experts, "_HOT", {})
    if not hot:
        return
    worker = getattr(rvii_prefill, "_worker", None)
    rvii = getattr(worker, "all_sets", None) if worker is not None and WITH_RVII else None
    if WITH_RVII and rvii is None and int(getattr(rvii_prefill, "N", 0)) > 0:
        return  # the Radeon VII's sets come with its worker, attached at the first prefill chunk
    import torch

    mask = torch.zeros_like(_mask, device="cpu")
    for layer, ids in hot.items():
        if layer < mask.shape[0]:
            mask[layer, list(ids)] = BIAS
    if rvii is not None:
        for layer, ids in enumerate(rvii):
            if layer < mask.shape[0] and ids:
                mask[layer, sorted(ids)] = BIAS
    _mask.copy_(mask.to(device))
    _filled = True
    resident = (mask > 0).sum(dim=1)
    logger.info("Routing bias %.2f on %d-%d resident experts per layer (GPU%s)", BIAS, int(resident.min()),
                int(resident.max()), " and Radeon VII" if rvii is not None else "")


def install(block: Any, layer: int, num_layers: int, num_experts: int) -> None:
    """Wrap the router of a decoder layer's MoE block (no-op when QWEN38_ROUTE_BIAS is 0)."""
    global _mask
    if BIAS == 0 and not BIAS_FILE:
        return
    import torch

    router = _find_router(block.experts)
    if router is None:
        raise RuntimeError("route bias: no router found in the MoE block")
    if _mask is None:
        _mask = torch.zeros(num_layers, num_experts, dtype=torch.float32, device="cuda")
    original = router._compute_routing
    top_k = router.top_k

    def compute_routing(hidden_states: Any, router_logits: Any, indices_type: Any, **kwargs: Any) -> Any:
        global _filled
        if router_logits.shape[0] > MAX_TOKENS:
            if layer == 0 and _check_file():
                _filled = False
            if not _filled and not torch.cuda.is_current_stream_capturing():
                _refresh(router_logits.device)
            return original(hidden_states, router_logits, indices_type, **kwargs)
        logits = router_logits.float()
        ids = torch.topk(logits + _mask[layer], top_k, dim=-1).indices
        # The softmax renormalized over the selected experts is the softmax of their logits.
        weights = torch.softmax(logits.gather(1, ids), dim=-1)
        return weights, ids.to(indices_type or torch.int32)

    router._compute_routing = compute_routing
