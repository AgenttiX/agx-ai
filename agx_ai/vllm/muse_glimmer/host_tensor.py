"""Tensors in pinned RAM that the GPU reads over PCIe, for data of which a step needs only little."""

from __future__ import annotations

from typing import Any

import torch


class _CudaArray:
    """An address as a CUDA array (``__cuda_array_interface__``), as ``nemochonk/agx_ampere.py`` does."""

    def __init__(self, address: int, size: int) -> None:
        self.__cuda_array_interface__: dict[str, Any] = {
            "shape": (size,), "typestr": "|u1", "data": (address, False), "version": 3, "strides": None}


#: The memory of the tensors, which their views do not keep alive
_HOST: list[torch.Tensor] = []
#: The rotary embeddings (by id) whose tables are in RAM
_ROPES: set[int] = set()


def to_ram(tensor: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
    """A copy of the tensor in pinned RAM, as a tensor of the GPU. It is kept until the process ends."""
    host = torch.empty(tensor.numel() * tensor.element_size(), dtype=torch.uint8, pin_memory=True)
    host.copy_(tensor.contiguous().view(-1).view(torch.uint8))
    _HOST.append(host)
    flat = torch.as_tensor(_CudaArray(host.data_ptr(), host.numel()), device=device or tensor.device)
    return flat.view(tensor.dtype).view(tensor.shape)


def parameters_to_ram(module: torch.nn.Module) -> None:
    """Move the parameters of a module to pinned RAM."""
    for param in module.parameters():
        param.data = to_ram(param.data)


def ropes_to_ram(min_bytes: int = 1 << 26) -> int:
    """Move the large tables of vLLM's rotary embeddings to pinned RAM. Returns the bytes."""
    from vllm.model_executor.layers import rotary_embedding  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    moved = 0
    for rope in rotary_embedding._ROPE_DICT.values():  # noqa: SLF001
        table = rope.cos_sin_cache
        size = table.numel() * table.element_size()
        if table.is_cuda and size >= min_bytes and id(rope) not in _ROPES:
            rope.cos_sin_cache = to_ram(table)
            _ROPES.add(id(rope))
            moved += size
    return moved
