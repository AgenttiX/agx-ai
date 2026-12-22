# SPDX-License-Identifier: Apache-2.0
"""A Qwen3-VL vision tower on the GPU whose weights stay in pinned RAM (an agx-ai addition to the HyperQwen images).

See ../../../vllm-rtx3090-hyperqwen-qwen4/README.md. QWEN38_VISION_DEVICE=stream (cpu_vision.py): the tower takes no
VRAM between the images. While it computes, each block's weights (~30 MB of the 0.83 GiB) are copied to one of two
buffers on the GPU, the next one while the current one computes, and the frames of a video and the images are computed
in batches of up to QWEN38_VISION_PATCHES patches, as the tower attends only within a frame. The buffers and the
activations come from PyTorch's cached memory, which the language model uses for its prompts.

To fit next to a nearly full 16 GB card (../../../vllm-rtx-a4000-hyperqwen-qwen4/README.md), the position embeddings,
the rotary embedding (FP32 copies of the queries and keys) and the MLPs are computed for SLICE patches at a time, and
the merger's weights (61 MB) replace the blocks' buffers after the last block in the same allocation, with the same
arithmetic. With VLLM_ENCODER_EMPTY_CACHE=1, PyTorch's cached memory is returned to the driver before and after the
tower, as the pieces that a prompt left are too small for it (407 MiB were reserved but unused when an allocation of 64
MiB failed).
"""

from __future__ import annotations

import os
from typing import Any

# The module runs in the vLLM image, which has these packages; the development environment does not have them.
import torch  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]

#: The patches of 16 x 16 pixels that are computed at once (4096: an image of 1 megapixel)
MAX_PATCHES: int = int(os.environ.get("QWEN38_VISION_PATCHES", "4096"))
#: The patches of the rotary embedding and the MLPs that are computed at once
SLICE: int = 512
#: Return PyTorch's cached memory to the driver before and after the tower
EMPTY_CACHE: bool = os.environ.get("VLLM_ENCODER_EMPTY_CACHE", "0") == "1"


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


def rotate_in_place(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transformers' apply_rotary_pos_emb_vision (FP32 arithmetic), SLICE patches at a time, into q and k."""
    for start in range(0, q.shape[0], SLICE):
        part = slice(start, start + SLICE)
        c, s = cos[part].unsqueeze(-2).float(), sin[part].unsqueeze(-2).float()
        for x in (q, k):
            x32 = x[part].float()
            x1, x2 = x32.chunk(2, dim=-1)
            x[part] = (x32 * c + torch.cat((-x2, x1), dim=-1) * s).to(x.dtype)
    return q, k


class SlicedLookup:
    """The position embeddings of the corners around each patch, looked up only when they are summed.

    The tower computes (pos_embed(indices) * weights[:, :, None]).sum(1) with indices and weights [patches, corners],
    whose FP32 product takes 75 MB at once for an image of 1 megapixel.
    """

    def __init__(self, table: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor | None = None) -> None:
        self.table: torch.Tensor = table
        self.indices: torch.Tensor = indices
        self.weights: torch.Tensor | None = weights

    def __mul__(self, weights: torch.Tensor) -> SlicedLookup:
        """The lookup with the weights of the corners."""
        return SlicedLookup(self.table, self.indices, weights)

    def sum(self, dim: int) -> torch.Tensor:
        """The interpolated embeddings in the table's dtype, SLICE patches at a time."""
        if self.weights is None:
            raise ValueError("no weights")
        return torch.cat([
            (self.table[indices] * weights).sum(dim).to(self.table.dtype)
            for indices, weights in zip(self.indices.split(SLICE), self.weights.split(SLICE), strict=True)
        ])


def _sliced(forward: Any) -> Any:
    """The forward function of an MLP for SLICE rows at a time."""
    def sliced(hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.cat([forward(part) for part in hidden_states.split(SLICE)])
    return sliced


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
        self.rest: list[_Block] = [_Block(m) for m in (model.patch_embed, model.pos_embed)]
        self.merger: _Block = _Block(model.merger)
        self.stream: Any = torch.cuda.Stream(device)
        #: The GPU memory of the two buffers of a block, and of the merger after the last block
        self.arena: torch.Tensor | None = None
        self.buffers: list[torch.Tensor] = []
        self.ready: list[Any] = []
        for i, block in enumerate(model.blocks):
            block.register_forward_pre_hook(lambda _m, _a, i=i: self._use(i))
            block.register_forward_hook(lambda _m, _a, _o, i=i: self._prefetch(i + 2))
            block.mlp.forward = _sliced(block.mlp.forward)
        model.merger.register_forward_pre_hook(lambda _m, _a: self._use_merger())
        # The tower's attention looks the function up in its module. (Imported here, as the unit tests do not need it.)
        from transformers.models.qwen3_vl import modeling_qwen3_vl  # noqa: PLC0415  # pyrefly: ignore[missing-import]

        modeling_qwen3_vl.apply_rotary_pos_emb_vision = rotate_in_place
        # The patch embedding is a Conv3d whose kernel equals its stride, i.e. a linear layer over each patch.
        proj = model.patch_embed.proj

        def patch_embed(hidden_states: torch.Tensor) -> torch.Tensor:
            weight = proj.weight.reshape(proj.out_channels, -1)
            return nn.functional.linear(hidden_states.reshape(-1, weight.shape[1]).to(weight.dtype), weight, proj.bias)

        model.patch_embed.forward = patch_embed
        pos_embed = model.pos_embed
        pos_embed.forward = lambda indices: SlicedLookup(pos_embed.weight, indices)

    def _prefetch(self, i: int) -> None:
        """Start copying the weights of block i, after the GPU's work so far, which used the buffer."""
        if i >= len(self.blocks):
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.buffers[i % 2].copy_(self.blocks[i].host, non_blocking=True)
        self.ready[i % 2] = self.stream.record_event()

    def _use(self, i: int) -> None:
        if i == 0:
            # Not earlier: the position embeddings need their memory.
            size = self.blocks[0].host.numel()
            if self.arena is None:
                self.arena = torch.empty(max(2 * size, self.merger.host.numel()), dtype=self.merger.host.dtype,
                                         device=self.device)
            self.buffers = [self.arena[:size], self.arena[size:2 * size]]
            self._prefetch(0)
            self._prefetch(1)
        self.ready[i % 2].wait(torch.cuda.current_stream(self.device))
        self.blocks[i].bind(self.buffers[i % 2])

    def _use_merger(self) -> None:
        """Copy the merger's weights over the blocks' buffers, after the last block has used them."""
        assert self.arena is not None
        weights = self.arena[:self.merger.host.numel()]
        # On the stream that computed the blocks, so after them
        weights.copy_(self.merger.host, non_blocking=True)
        self.merger.bind(weights)

    def __call__(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """The embeddings in the weights' dtype on the GPU for normalized pixel patches on the CPU."""
        if EMPTY_CACHE:
            torch.cuda.empty_cache()
        dtype = self.blocks[0].host.dtype
        rest = [b.host.to(self.device, non_blocking=True) for b in self.rest]
        for block, buffer in zip(self.rest, rest, strict=True):
            block.bind(buffer)
        self.ready = [None, None]
        out = []
        try:
            for start, stop, part in frame_batches(grid.tolist(), MAX_PATCHES):
                result = self.model(pixels[start:stop].to(self.device, dtype),
                                    grid_thw=torch.tensor(part, device=self.device))
                out.append(result.pooler_output if hasattr(result, "pooler_output") else result)
            return torch.cat(out)
        finally:
            # The copies of the other stream have to end before the buffers are given back.
            self.stream.synchronize()
            for block in (*self.rest, *self.blocks, self.merger):
                block.bind(block.host)
            self.buffers = []
            self.arena = None
            if EMPTY_CACHE:
                torch.cuda.empty_cache()
