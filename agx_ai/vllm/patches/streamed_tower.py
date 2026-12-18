# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL's vision tower on the GPU with its weights in pinned RAM, and the token embedding read from RAM.

For small embedding and reranker models (Qwen3-VL-Embedding-2B, Qwen3-VL-Reranker-2B) next to a large language model on
the same GPU (../../../vllm-rtx-a4000-qwen4/README.md). Their decoder layers can stay in RAM with vLLM's own prefetch
offloading (offload-backend: prefetch), but it covers only the decoder layers. This module adds the rest:

- VLLM_STREAM_VISION_TOWER=1 (StreamedTower): the weights of the vision tower (0.78 GB for the 2B models) are copied to
  the GPU module by module while it computes, the next one while the current one computes, into two buffers that exist
  only during an image. vLLM's own tower computes, so its attention backends and the deepstack features (the outputs of
  three more mergers) work as without it. The images of a step are computed in batches of up to
  VLLM_STREAM_VISION_PATCHES patches.
- VLLM_EMBED_TOKENS_UVA=1 (token_embedding_in_ram): the token embedding (0.62 GB) is in pinned RAM and the GPU reads the
  rows of a batch over PCIe (4 KB per token).

streamed_vision.py of ../hyperqwen does the same for transformers' tower in HyperQwen's images.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]

#: The patches of 16 x 16 pixels that are computed at once (an image has at least one batch of its own)
MAX_PATCHES: int = int(os.environ.get("VLLM_STREAM_VISION_PATCHES", "4096"))
#: The alignment of the parameters in a buffer, in elements
ALIGN: int = 64


def tower_enabled() -> bool:
    """Whether the weights of the vision tower stay in RAM."""
    return os.environ.get("VLLM_STREAM_VISION_TOWER", "0") == "1"


def embedding_enabled() -> bool:
    """Whether the token embedding stays in RAM."""
    return os.environ.get("VLLM_EMBED_TOKENS_UVA", "0") == "1"


def image_batches(grid: list[list[int]], max_patches: int) -> list[tuple[int, int, list[list[int]]]]:
    """Split the images of grid_thw (t, h, w) into batches of up to max_patches patches, with at least one image each.

    Returns the first and the last row (exclusive) of pixel_values and the grid_thw of each batch.
    """
    batches: list[tuple[int, int, list[list[int]]]] = []
    start = row = 0
    current: list[list[int]] = []
    for t, h, w in grid:
        patches = t * h * w
        if current and row + patches - start > max_patches:
            batches.append((start, row, current))
            start, current = row, []
        current.append([t, h, w])
        row += patches
    if current:
        batches.append((start, row, current))
    return batches


def _empty_host(numel: int, dtype: torch.dtype, pin: bool) -> torch.Tensor:
    """A CPU buffer, pinned with exactly its size where vLLM has empty_pinned (the v0.35 image, the gfx906 one).

    PyTorch's pin_memory rounds it up to the next power of two.
    """
    if pin:
        from vllm.utils import torch_utils  # noqa: PLC0415  # pyrefly: ignore[missing-import]

        empty_pinned = getattr(torch_utils, "empty_pinned", None)
        if empty_pinned is not None:
            return empty_pinned((numel,), dtype)
    return torch.empty(numel, dtype=dtype, pin_memory=pin)


class HostModule:
    """The parameters of a module in one pinned buffer in RAM."""

    def __init__(self, module: nn.Module, pin: bool = True) -> None:
        self.params: list[tuple[nn.Parameter, int, torch.Size]] = []
        offset = 0
        for param in module.parameters():
            self.params.append((param, offset, param.shape))
            offset += (param.numel() + ALIGN - 1) // ALIGN * ALIGN
        dtypes = {param.dtype for param, _, _ in self.params}
        if len(dtypes) != 1:
            raise ValueError(f"the parameters of {type(module).__name__} have several types: {dtypes}")
        self.host: torch.Tensor = _empty_host(offset, dtypes.pop(), pin)
        for param, start, shape in self.params:
            self.host[start:start + shape.numel()].copy_(param.data.reshape(-1))
        self.bind(self.host)

    def bind(self, buffer: torch.Tensor) -> None:
        """Let the parameters use a copy of the buffer."""
        for param, start, shape in self.params:
            param.data = buffer[start:start + shape.numel()].view(shape)


class StreamedTower:
    """Runs vLLM's Qwen3_VisionTransformer with its weights in RAM; replaces its forward function.

    The weights are collected at the first image, as the weight loader may replace the tensors of the parameters before.
    """

    def __init__(self, visual: Any, device: torch.device) -> None:
        self.visual: Any = visual
        self.device: torch.device = device
        self.compute: Callable[..., torch.Tensor] = visual.forward
        for param in visual.parameters():
            param.data = param.data.cpu()
        #: The modules in the order in which the tower uses them
        self.order: list[nn.Module] = self._execution_order()
        self.streamed: list[HostModule] = []
        self.rest: list[HostModule] = []
        self.slots: list[torch.Tensor] = []
        self.ready: list[Any] = [None, None]
        self.stream: Any = None
        for i, module in enumerate(self.order):
            # Not PyTorch's hooks: vLLM's torch.compile wrapper of the blocks calls forward without them.
            module.forward = self._streamed(i, module.forward)
        visual.forward = self

    def _execution_order(self) -> list[nn.Module]:
        """The blocks, each deepstack merger after its block, and the merger."""
        visual = self.visual
        order: list[nn.Module] = []
        for i, block in enumerate(visual.blocks):
            order.append(block)
            if i in visual.deepstack_visual_indexes:
                order.append(visual.deepstack_merger_list[list(visual.deepstack_visual_indexes).index(i)])
        return [*order, visual.merger]

    def _streamed(self, i: int, forward: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """The forward function of module i with its weights on the GPU, which then starts the copy of module i + 2."""
        def streamed(*args: Any, **kwargs: Any) -> torch.Tensor:
            self._use(i)
            output = forward(*args, **kwargs)
            self._prefetch(i + 2)
            return output

        return streamed

    def _collect(self) -> None:
        self.streamed = [HostModule(m) for m in self.order]
        self.rest = [HostModule(m) for m in (self.visual.patch_embed, self.visual.pos_embed)]
        self.stream = torch.cuda.Stream(self.device)

    def _prefetch(self, i: int) -> None:
        """Start copying the weights of module i, after the GPU's work so far, which used the slot."""
        if i >= len(self.streamed):
            return
        host = self.streamed[i].host
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.slots[i % 2][:host.numel()].copy_(host, non_blocking=True)
        self.ready[i % 2] = self.stream.record_event()

    def _use(self, i: int) -> None:
        if i == 0:
            self._prefetch(0)
            self._prefetch(1)
        self.ready[i % 2].wait(torch.cuda.current_stream(self.device))
        self.streamed[i].bind(self.slots[i % 2])

    def __call__(self, x: torch.Tensor, grid_thw: Any, **kwargs: Any) -> torch.Tensor:
        """The embeddings of the images, as the tower's own forward function returns them."""
        if not self.streamed:
            self._collect()
        grid = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
        # What the prompts left of PyTorch's cached memory is often in too small pieces.
        torch.cuda.empty_cache()
        rest = [b.host.to(self.device, non_blocking=True) for b in self.rest]
        for block, buffer in zip(self.rest, rest, strict=True):
            block.bind(buffer)
        size = max(b.host.numel() for b in self.streamed)
        self.slots = [torch.empty(size, dtype=self.streamed[0].host.dtype, device=self.device) for _ in range(2)]
        try:
            return torch.cat([self.compute(x[start:stop], part, **kwargs)
                              for start, stop, part in image_batches(grid, MAX_PATCHES)])
        finally:
            # The copies of the other stream have to end before the slots are given back.
            self.stream.synchronize()
            for block in (*self.rest, *self.streamed):
                block.bind(block.host)
            self.slots = []
            del rest, buffer
            torch.cuda.empty_cache()


def stream_tower(visual: Any) -> None:
    """Keep the weights of a Qwen3_VisionTransformer in RAM (VLLM_STREAM_VISION_TOWER=1)."""
    if not tower_enabled() or not hasattr(visual, "blocks"):  # no tower with limit-mm-per-prompt 0
        return
    device = next(visual.parameters()).device
    StreamedTower(visual, device)
    torch.cuda.empty_cache()


def token_embedding_in_ram(embed_tokens: nn.Module) -> None:
    """Move the token embedding to pinned RAM, from which the GPU reads the rows (VLLM_EMBED_TOKENS_UVA=1)."""
    if not embedding_enabled():
        return
    from vllm.utils import torch_utils  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    # vLLM v0.33 (the gfx906 image of ../../../vllm-radeon-vii) has no pin_memory_exact.
    pin = getattr(torch_utils, "pin_memory_exact", lambda t: t.cpu().pin_memory())
    for param in embed_tokens.parameters():
        param.data = torch_utils.get_accelerator_view_from_cpu_tensor(pin(param.data))
        # As vLLM's UVA offloader marks its parameters, so that the weight loader leaves them in place
        param._vllm_is_uva_offloaded = True  # noqa: SLF001
    torch.cuda.empty_cache()
