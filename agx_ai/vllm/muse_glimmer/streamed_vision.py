"""Muse Glimmer's vision tower (50 layers, 3.6 GB in bf16) on the GPU with its weights in pinned RAM.

The weights of its layers are copied to the GPU layer by layer while vLLM's own tower computes, the next layer while the
current one computes, into two buffers of one layer each that exist only during an image or a video (as
``../nemochonk/agx_vision.py`` for Mistral 5 Nano). The patch embedding, the norms and the adapter stay on the GPU.
``MUSE_VISION_STREAM=0`` keeps the whole tower in the VRAM.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

import torch
from torch import nn

#: The alignment of the parameters in a buffer, in elements
ALIGN: int = 64


#: The patches that an MLP of the tower computes at once, as its hidden layer is 6 times as wide as the tower
MLP_PATCHES: int = 2048


def chunk_mlp(mlp: Any) -> None:
    """Let an MLP compute its rows in chunks: for the 16384 patches of a large image, its hidden layer has 0.3 GB."""
    forward: Callable[[torch.Tensor], torch.Tensor] = mlp.forward

    def chunked(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= MLP_PATCHES:
            return forward(x)
        out = torch.empty_like(x)
        for start in range(0, x.shape[0], MLP_PATCHES):
            out[start:start + MLP_PATCHES] = forward(x[start:start + MLP_PATCHES])
        return out

    mlp.forward = chunked


def enabled() -> bool:
    """Whether the weights of the tower's layers stay in RAM."""
    return os.environ.get("MUSE_VISION_STREAM", "1") == "1"


class HostModule:
    """The parameters of a module in one pinned buffer in RAM."""

    def __init__(self, module: nn.Module) -> None:
        self.params: list[tuple[nn.Parameter, int, torch.Size]] = []
        offset = 0
        for param in module.parameters():
            self.params.append((param, offset, param.shape))
            offset += (param.numel() + ALIGN - 1) // ALIGN * ALIGN
        dtypes = {param.dtype for param, _, _ in self.params}
        if len(dtypes) != 1:
            raise ValueError(f"the parameters of {type(module).__name__} have several types: {dtypes}")
        self.host: torch.Tensor = torch.empty(offset, dtype=dtypes.pop(), pin_memory=torch.cuda.is_available())
        for param, start, shape in self.params:
            self.host[start:start + shape.numel()].copy_(param.data.reshape(-1))
        self.bind(self.host)

    def bind(self, buffer: torch.Tensor) -> None:
        """Let the parameters use a copy of the buffer."""
        for param, start, shape in self.params:
            param.data = buffer[start:start + shape.numel()].view(shape)


class StreamedTower:
    """Replaces the forward function of a vision tower with one that streams the weights of its layers.

    ``chunk`` is the name of the method of the tower that runs all layers once, for one batch of images.
    """

    def __init__(self, tower: Any, layers: nn.ModuleList, device: torch.device) -> None:
        self.device: torch.device = device
        self.compute: Callable[..., torch.Tensor] = tower.forward
        self.streamed: list[HostModule] = [HostModule(layer) for layer in layers]
        self.slots: list[torch.Tensor] = []
        self.ready: list[Any] = [None, None]
        self.stream: Any = torch.cuda.Stream(device)
        for i, layer in enumerate(layers):
            layer.forward = self._streamed(i, layer.forward)
        tower.forward = self

    def _streamed(self, i: int, forward: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """The forward function of layer i with its weights on the GPU, which then starts the copy of layer i + 2."""
        def streamed(*args: Any, **kwargs: Any) -> torch.Tensor:
            if i == 0:
                self._prefetch(0)
                self._prefetch(1)
            self.ready[i % 2].wait(torch.cuda.current_stream(self.device))
            self.streamed[i].bind(self.slots[i % 2])
            output = forward(*args, **kwargs)
            self._prefetch(i + 2)
            return output

        return streamed

    def _prefetch(self, i: int) -> None:
        """Start copying the weights of layer i, after the GPU's work so far, which used the slot."""
        if i >= len(self.streamed):
            return
        host = self.streamed[i].host
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.slots[i % 2][:host.numel()].copy_(host, non_blocking=True)
        self.ready[i % 2] = self.stream.record_event()

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """The output of the tower's own forward function."""
        # What the prompts left of PyTorch's cached memory is often in too small pieces.
        torch.cuda.empty_cache()
        size = max(module.host.numel() for module in self.streamed)
        self.slots = [torch.empty(size, dtype=self.streamed[0].host.dtype, device=self.device) for _ in range(2)]
        try:
            return self.compute(*args, **kwargs)
        finally:
            # The copies of the other stream have to end before the slots are given back.
            self.stream.synchronize()
            for module in self.streamed:
                module.bind(module.host)
            self.slots = []
            torch.cuda.empty_cache()
