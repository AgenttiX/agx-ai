# SPDX-License-Identifier: Apache-2.0
"""agx-ai: MoE experts read from the SSD into a cache in RAM, for Intel iGPUs with less free RAM than the model needs.

Turned on with {"expert_cache_gib": N} in vLLM's additional-config, for compressed-tensors int4 experts on moe.cl
(xpu_moe.py). vLLM then neither allocates nor loads the routed experts (hooks in vllm-intel-qwen4.patch). The cache
(expert_cache.py, ../../../vllm-intel/expert_cache.cpp) is memory of the driver that the iGPU reads in place and the
CPU writes. Between the kernels of each MoE layer, a host task on the GPU's queue takes the layer's routing, has the
missing experts read, and writes the experts' slots, which the kernels then use in place of the experts' numbers.
Python does not wait for it and launches the next kernels meanwhile, as without the cache. For prompts, the next
layer's router, applied to this layer's input, predicts the experts of the next layer, which are read ahead while the
GPU computes this one.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import time
from typing import Any

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger

from . import ocl, xpu_moe
from .expert_cache import ExpertCache, ExpertFiles, check, is_expert_weight

logger: Any = init_logger(__name__)

THREADS: int = int(os.environ.get("AGX_EXPERT_THREADS", "8"))
# The experts per token that the next layer's router predicts, for prompts and for steps of generated tokens (0: no
# reading ahead). Prompt chunks of at least PREFETCH_LARGE tokens, which use nearly all experts, predict more: 32
# instead of 8 cut their waits for the SSD by about two thirds (prompts +2 %). Shorter chunks gained nothing from it.
# Of those predicted for generated tokens that were not in the cache, only 29 % (8 per token) to 50 % (1 per token)
# were used: more reads, and useful experts evicted. On 2026-12-22, 1-4 per token spared 2-7 of 31 misses per step, but
# made the steps ~10 ms longer.
PREFETCH_K: int = int(os.environ.get("AGX_EXPERT_PREFETCH_K", "8"))
PREFETCH_LARGE: int = int(os.environ.get("AGX_EXPERT_PREFETCH_LARGE", "512"))
PREFETCH_LARGE_K: int = int(os.environ.get("AGX_EXPERT_PREFETCH_LARGE_K", "32"))
PREFETCH_DECODE_K: int = int(os.environ.get("AGX_EXPERT_PREFETCH_DECODE_K", "0"))
# Log the cache's statistics every N steps with generated tokens, and after each prompt chunk (0: never).
LOG_STEPS: int = int(os.environ.get("AGX_EXPERT_LOG_STEPS", "0"))

_LAYER = re.compile(r"(^|\.)layers\.(\d+)\.")


class _State:
    """The experts' cache of this process (the model and its MTP drafter share it)."""

    gib: float = 0.0
    model: str = ""
    num_layers: int = 0
    store: ExpertStore | None = None
    # The routers by the number of their layer.
    gates: dict[int, torch.nn.Module] = {}  # noqa: RUF012


def layer_number(name: str) -> int:
    """The number of the layer of a module (those of the MTP drafter follow the model's)."""
    m = _LAYER.search(name)
    if m is None:
        raise ValueError(f"no layer number in {name}")
    n = int(m.group(2))
    return n + _State.num_layers if "mtp" in name and n < _State.num_layers else n


def offloaded() -> bool:
    """Whether the experts of the model being created are read from the SSD (vLLM's additional-config)."""
    config = get_current_vllm_config_or_none()
    if config is not None and not _State.gib:
        extra = config.additional_config
        _State.gib = float(extra.get("expert_cache_gib", 0) if isinstance(extra, dict)
                           else getattr(extra, "expert_cache_gib", 0))
        _State.model = config.model_config.model
        _State.num_layers = int(config.model_config.hf_text_config.num_hidden_layers)
    return _State.gib > 0


def skip_weight(name: str) -> bool:
    """Whether vLLM's loader skips a tensor of the checkpoint, as the cache reads it."""
    return _State.gib > 0 and is_expert_weight(name)


def register_gate(name: str, gate: torch.nn.Module) -> None:
    """Remember the router of a layer, with which the layer before it predicts its experts."""
    if offloaded():
        _State.gates[layer_number(name)] = gate


def store() -> ExpertStore:
    """The store of this process (allocated on the first call)."""
    if _State.store is None:
        _State.store = ExpertStore(Path(_State.model), _State.num_layers, _State.gib)
    return _State.store


class ExpertStore:
    """The cache's memory, and the MoE layers computed from it."""

    def __init__(self, model: Path, num_layers: int, gib: float) -> None:
        """Allocate the cache of gib GiB."""
        files = ExpertFiles(model, num_layers)
        inter, k8 = files.shapes["gate", "packed"]
        hidden, i8 = files.shapes["down", "packed"]
        k_groups, i_groups = files.shapes["gate", "scale"][1], files.shapes["down", "scale"][1]
        expert_bytes = 4 * (2 * inter * k8 + hidden * i8) + 2 * (2 * inter * k_groups + hidden * i_groups)
        slots = min(int(gib * 2**30) // expert_bytes, files.num_layers * files.num_experts)

        def allocate(n: int, groups: int, dtype: torch.dtype) -> torch.Tensor:
            return ocl.ext().shared_memory(slots * n * groups * dtype.itemsize).view(dtype).view(slots, n, groups)

        self.w13: torch.Tensor = allocate(2 * inter, k8, torch.int32)
        self.w2: torch.Tensor = allocate(hidden, i8, torch.int32)
        self.s13: torch.Tensor = allocate(2 * inter, k_groups, torch.float16)
        self.s2: torch.Tensor = allocate(hidden, i_groups, torch.float16)
        for scales in (self.s13, self.s2):
            scales.zero_()
        self.num_experts: int = files.num_experts
        self.cache: ExpertCache = ExpertCache(files, self.w13.numpy(), self.w2.numpy(), self.s13.numpy(),
                                              self.s2.numpy(), THREADS)
        # Per layer, the routing for the host task and the slots that it writes: a layer's kernels are done when its
        # next host task runs.
        self.buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.serve: int = ctypes.cast(self.cache.lib.expert_cache_serve, ctypes.c_void_p).value or 0
        self.steps: int = 0
        self.last_chunk: int = 0
        self.last_log: float = 0.0
        logger.info("%d experts of %d layers read from the SSD (%s), a cache of %d (%.1f GiB)",
                    files.num_layers * files.num_experts, files.num_layers,
                    "direct I/O" if files.direct else "page cache", slots, slots * expert_bytes / 2**30)

    def forward(self, layer: int, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, act: int,
                out: torch.Tensor) -> None:
        """The MoE output of x [M, K] into out, as xpu_moe.moe_impl."""
        m, topk = topk_ids.shape
        if not m:
            return
        cold = m > xpu_moe.DECODE_MAX_M
        n = m * topk
        ids = topk_ids.reshape(-1).to(torch.int32)
        ahead_k = PREFETCH_DECODE_K
        if cold:
            ahead_k = PREFETCH_LARGE_K if m >= PREFETCH_LARGE else PREFETCH_K
        gate = _State.gates.get(layer + 1) if ahead_k and layer + 1 != _State.num_layers else None
        ahead: torch.Tensor | None = None
        if gate is not None:
            weight: torch.Tensor = gate.weight  # type: ignore[assignment]
            likely = torch.nn.functional.linear(x.to(weight.dtype), weight).topk(ahead_k, dim=-1, sorted=False)
            ahead = likely.indices.reshape(-1).to(torch.int32)
        n_ahead = 0 if ahead is None else ahead.numel()
        routing, slots = self._buffers(layer, n + n_ahead)
        ocl.launch(ocl.kernel("moe.cl", "moe_routing"), [n + n_ahead], [1], [ids, n, ahead, routing])
        check(ocl.ext().serve_experts(self.serve, self.cache.handle, layer, routing, n, slots, cold, n_ahead))
        xpu_moe.moe_impl(x, self.w13, self.s13, self.w2, self.s2, topk_weights, slots[:n].view(m, topk), act, out,
                         max_experts=self.num_experts)
        if LOG_STEPS and layer == 0:
            self._log(m if cold else 0)

    def _buffers(self, layer: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's buffers for at least n experts each."""
        buffers = self.buffers.get(layer)
        if buffers is None or buffers[0].numel() < n:
            ocl.wait()  # the old ones may still be in use
            size = max(n, 256)
            both = ocl.ext().shared_memory(8 * size).view(torch.int32)
            buffers = self.buffers[layer] = (both[:size], both[size:])
        return buffers

    def _log(self, chunk: int) -> None:
        """Log the statistics at the start of a step: of a prompt chunk of that many tokens, or of generated tokens."""
        last, self.last_chunk = self.last_chunk, chunk
        self.steps += 1
        # A chunk's own statistics: those before its first step are logged at its start, and its own at the next step.
        n = self.steps if chunk or last else LOG_STEPS
        if self.steps < n or not n:
            return
        self.steps = 0
        used, missed, ahead, wait_s = self.cache.stats()
        now = time.perf_counter()
        what = f"prompt chunk of {last} tokens" if last else f"{n} steps"
        logger.info("%s, per step: %.0f experts used, %.1f not in the cache, %.1f read ahead; %.1f of %.1f ms waiting "
                    "for the SSD", what, used / n, missed / n, ahead / n, wait_s / n * 1e3,
                    (now - self.last_log) / n * 1e3)
        t = self.cache.timing()
        logger.info("per step: %.1f host tasks, %.1f ms in them; %.1f reads, %.1f ms reading, %.1f ms copying, "
                    "%.1f ms queued (summed over the threads)", t["tasks"] / n, t["serve_s"] / n * 1e3,
                    t["reads"] / n, t["read_s"] / n * 1e3, t["copy_s"] / n * 1e3, t["queue_s"] / n * 1e3)
        self.last_log = now
