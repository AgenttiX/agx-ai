# SPDX-License-Identifier: Apache-2.0
"""A Qwen3-VL vision tower on the GPU whose weights stay in pinned RAM (an agx-ai addition to the HyperQwen images).

See ../../../vllm-rtx3090-hyperqwen-qwen4/README.md. QWEN38_VISION_DEVICE=stream (cpu_vision.py): the tower takes no
VRAM between the images. While it computes, each block's weights (~30 MB of the 0.83 GiB) are copied to one of two
buffers on the GPU, the next one while the current one computes, and the frames of a video and the images are computed
in batches of up to QWEN38_VISION_PATCHES patches, as the tower attends only within a frame. The buffers and the
activations come from PyTorch's cached memory, which the language model uses for its prompts.
"""

import os
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]

#: The patches of 16 x 16 pixels that are computed at once (4096: an image of 1 megapixel)
MAX_PATCHES: int = int(os.environ.get("QWEN38_VISION_PATCHES", "4096"))


def frame_batches(grid: list[list[int]], max_patches: int) -> list[tuple[int, int, list[list[int]]]]:
    """Split the frames of grid_thw (t, h, w per image or video) into batches of up to max_patches patches.

    Returns the first and the last row (exclusive) of pixel_values and the grid_thw of each batch; a batch has at least
    one frame.
    """
    batches: list[tuple[int, int, list[list[int]]]] = []
    start = row = 0
    current: list[list[int]] = []
    for t, h, w in grid:
        frames = h * w
        in_item = False
        for _ in range(t):
            if current and row + frames - start > max_patches:
                batches.append((start, row, current))
                start, current, in_item = row, [], False
            if in_item:
                current[-1][0] += 1
            else:
                current.append([1, h, w])
                in_item = True
            row += frames
    if current:
        batches.append((start, row, current))
    return batches


class _Block:
    """The parameters of a module in one pinned buffer in RAM."""

    def __init__(self, module: nn.Module) -> None:
        self.params: list[tuple[nn.Parameter, int, torch.Size]] = []
        offset = 0
        for param in module.parameters():
            self.params.append((param, offset, param.shape))
            offset += (param.numel() + 63) // 64 * 64
        dtype = next(module.parameters()).dtype
        self.host: torch.Tensor = torch.empty(offset, dtype=dtype, pin_memory=True)
        for param, start, shape in self.params:
            self.host[start:start + shape.numel()].copy_(param.data.reshape(-1))
            param.data = self.host[start:start + shape.numel()].view(shape)

    def bind(self, buffer: torch.Tensor) -> None:
        """Let the parameters use a copy of the buffer."""
        for param, start, shape in self.params:
            param.data = buffer[start:start + shape.numel()].view(shape)


class StreamedVision:
    """Runs transformers' Qwen3VLVisionModel (on the CPU, with its weights loaded) on the GPU."""

    def __init__(self, model: Any, device: torch.device) -> None:
        self.model: Any = model
        self.device: torch.device = device
        self.blocks: list[_Block] = [_Block(block) for block in model.blocks]
        self.rest: list[_Block] = [_Block(m) for m in (model.patch_embed, model.pos_embed, model.merger)]
        self.stream: Any = torch.cuda.Stream(device)
        self.buffers: list[torch.Tensor] = []
        self.ready: list[Any] = []
        for i, block in enumerate(model.blocks):
            block.register_forward_pre_hook(lambda _m, _a, i=i: self._use(i))
            block.register_forward_hook(lambda _m, _a, _o, i=i: self._prefetch(i + 2))
        # The patch embedding is a Conv3d whose kernel equals its stride, i.e. a linear layer over each patch.
        proj = model.patch_embed.proj

        def patch_embed(hidden_states: torch.Tensor) -> torch.Tensor:
            weight = proj.weight.reshape(proj.out_channels, -1)
            return nn.functional.linear(hidden_states.reshape(-1, weight.shape[1]).to(weight.dtype), weight, proj.bias)

        model.patch_embed.forward = patch_embed

    def _prefetch(self, i: int) -> None:
        """Start copying the weights of block i, after the GPU's work so far, which used the buffer."""
        if i >= len(self.blocks):
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.buffers[i % 2].copy_(self.blocks[i].host, non_blocking=True)
        self.ready[i % 2] = self.stream.record_event()

    def _use(self, i: int) -> None:
        self.ready[i % 2].wait(torch.cuda.current_stream(self.device))
        self.blocks[i].bind(self.buffers[i % 2])

    def __call__(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """The embeddings in the weights' dtype on the GPU for normalized pixel patches on the CPU."""
        dtype = self.blocks[0].host.dtype
        rest = [b.host.to(self.device, non_blocking=True) for b in self.rest]
        for block, buffer in zip(self.rest, rest, strict=True):
            block.bind(buffer)
        self.buffers = [torch.empty_like(self.blocks[0].host, device=self.device) for _ in range(2)]
        self.ready = [None, None]
        out = []
        try:
            for start, stop, part in frame_batches(grid.tolist(), MAX_PATCHES):
                self._prefetch(0)
                self._prefetch(1)
                result = self.model(pixels[start:stop].to(self.device, dtype),
                                    grid_thw=torch.tensor(part, device=self.device))
                out.append(result.pooler_output if hasattr(result, "pooler_output") else result)
            return torch.cat(out)
        finally:
            # The copies of the other stream have to end before the buffers are given back.
            self.stream.synchronize()
            for block in (*self.rest, *self.blocks):
                block.bind(block.host)
            self.buffers = []
