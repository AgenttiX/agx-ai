"""Mistral 5 Nano's vision tower (Pixtral, 30 layers, 3.3 GB in BF16) on the RTX 3090 with its weights in pinned RAM.

The RTX 3090 has ~1.6 GiB left at the peak of a 1M-token prompt, less than the tower's weights. With
NEMOCHONK_VISION_STREAM=1 (the default), the weights of its transformer layers stay in pinned RAM and are copied to the
GPU layer by layer while vLLM's own tower computes, the next layer while the current one computes, into two buffers of
109 MB that exist only during an image (as ../patches/streamed_tower.py for Qwen3-VL); 3.3 GB of pinned RAM. The patch
embedding, the norms, the patch merger and the adapter to the language model (68 MB) stay on the GPU. The images of a
step are encoded in batches of up to NEMOCHONK_VISION_PATCHES patches of 14 x 14 pixels (a 1540 x 1540 image has 12100).
"""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any

import torch
from torch import nn
from vllm.models.mistral.mistral_large5.nvidia import agx_ampere  # pyrefly: ignore[missing-import]

#: The patches that are encoded at once (an image has at least one batch of its own)
MAX_PATCHES: int = int(os.environ.get("NEMOCHONK_VISION_PATCHES", "16384"))
#: The alignment of the parameters in a buffer, in elements
ALIGN: int = 64


def enabled() -> bool:
    """Whether the weights of the vision tower's layers stay in RAM (NEMOCHONK_VISION_STREAM, on by default)."""
    return os.environ.get("NEMOCHONK_VISION_STREAM", "1") == "1"


def image_batches(sizes: list[int], max_patches: int) -> list[tuple[int, int]]:
    """Split images of these patch counts into batches of up to max_patches patches, with at least one image each.

    Returns the first and the last image (exclusive) of each batch.
    """
    batches: list[tuple[int, int]] = []
    start = total = 0
    for i, size in enumerate(sizes):
        if i > start and total + size > max_patches:
            batches.append((start, i))
            start, total = i, 0
        total += size
    if sizes:
        batches.append((start, len(sizes)))
    return batches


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
        self.host: torch.Tensor = agx_ampere.empty_pinned(offset, dtypes.pop())
        for param, start, shape in self.params:
            self.host[start:start + shape.numel()].copy_(param.data.reshape(-1))
        self.bind(self.host)

    def bind(self, buffer: torch.Tensor) -> None:
        """Let the parameters use a copy of the buffer."""
        for param, start, shape in self.params:
            param.data = buffer[start:start + shape.numel()].view(shape)


class StreamedPixtral:
    """Runs vLLM's Pixtral VisionTransformer with the weights of its layers in RAM; replaces its forward function.

    The weights are collected at the first image, as the weight loader may replace the tensors of the parameters before.
    """

    def __init__(self, tower: Any, device: torch.device) -> None:
        self.tower: Any = tower
        self.device: torch.device = device
        self.compute: Callable[..., Any] = tower.forward
        self.layers: list[nn.Module] = list(tower.transformer.layers)
        for layer in self.layers:
            for param in layer.parameters():
                param.data = param.data.cpu()
        self.streamed: list[HostModule] = []
        self.slots: list[torch.Tensor] = []
        self.ready: list[Any] = [None, None]
        self.stream: Any = None
        for i, layer in enumerate(self.layers):
            # Not PyTorch's hooks, as in streamed_tower.py
            layer.forward = self._streamed(i, layer.forward)
        tower.forward = self

    def _streamed(self, i: int, forward: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        """The forward function of layer i with its weights on the GPU, which then starts the copy of layer i + 2."""
        def streamed(*args: Any, **kwargs: Any) -> torch.Tensor:
            self._use(i)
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

    def _use(self, i: int) -> None:
        if i == 0:
            self._prefetch(0)
            self._prefetch(1)
        self.ready[i % 2].wait(torch.cuda.current_stream(self.device))
        self.streamed[i].bind(self.slots[i % 2])

    def __call__(self, images: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """The features of the images, as the tower's own forward function returns them."""
        if not self.streamed:
            self.streamed = [HostModule(layer) for layer in self.layers]
            self.stream = torch.cuda.Stream(self.device)
        # What the prompts left of PyTorch's cached memory is often in too small pieces.
        torch.cuda.empty_cache()
        size = max(m.host.numel() for m in self.streamed)
        self.slots = [torch.empty(size, dtype=self.streamed[0].host.dtype, device=self.device) for _ in range(2)]
        patch = self.tower.args.patch_size
        sizes = [(image.shape[1] // patch) * (image.shape[2] // patch) for image in images]
        try:
            out: list[torch.Tensor] = []
            for start, stop in image_batches(sizes, MAX_PATCHES):
                out.extend(self.compute(images[start:stop]))
            return tuple(out)
        finally:
            # The copies of the other stream have to end before the slots are given back.
            self.stream.synchronize()
            for module in self.streamed:
                module.bind(module.host)
            self.slots = []
            torch.cuda.empty_cache()


def stream_tower(model: Any) -> None:
    """Keep the weights of the layers of a Pixtral model's vision tower in RAM (NEMOCHONK_VISION_STREAM=1)."""
    tower = getattr(model, "vision_encoder", None)
    if not enabled() or tower is None or not hasattr(tower, "transformer"):  # no tower with language-model-only
        return
    weight = next(iter(tower.parameters()), None)
    if weight is None:  # language-model-only: the tower has no weights
        return
    StreamedPixtral(tower, weight.device)
    torch.cuda.empty_cache()
