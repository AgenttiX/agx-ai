"""The weights of the vision tower of Meta's INT4 checkpoint of Muse Glimmer 1.5, dequantized to bf16.

``packed_quant_config.json`` of the checkpoint describes the two formats, both with groups of 32 columns:

- int4_affine: ``weight_packed`` (the low nibble is the even column), ``W = q * weight_scale + weight_min``
- int8_symmetric: ``weight`` in int8, ``W = q * weight_scale``
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

#: The columns per scale
GROUP: int = 32
#: The parts of a quantized weight that belong together, by the part that has the codes
PARTS: dict[str, tuple[str, ...]] = {
    "weight_packed": ("weight_packed", "weight_scale", "weight_min"),
    "weight": ("weight", "weight_scale"),
}


def dequantize(parts: dict[str, torch.Tensor]) -> torch.Tensor:
    """The bf16 weight of a layer from its parts."""
    if "weight_packed" in parts:
        packed = parts["weight_packed"]
        q = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(packed.shape[0], -1, GROUP).float()
        w = q * parts["weight_scale"].float()[..., None] + parts["weight_min"].float()[..., None]
    else:
        codes = parts["weight"]
        w = codes.float().reshape(codes.shape[0], -1, GROUP) * parts["weight_scale"].float()[..., None]
    return w.reshape(w.shape[0], -1).to(torch.bfloat16)


def _complete(parts: dict[str, torch.Tensor]) -> bool:
    if "weight_packed" in parts:
        return all(name in parts for name in PARTS["weight_packed"])
    # An int8 weight has no minimum, so a minimum without codes belongs to an int4 weight whose codes are still to come.
    return "weight_min" not in parts and all(name in parts for name in PARTS["weight"])


def unpack(weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
    """Replace the quantized weights of the vision tower in a stream of tensors with bf16 ones, in any order."""
    waiting: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        module, _, part = name.rpartition(".")
        quantized = part in {"weight_packed", "weight_scale", "weight_min"} or tensor.dtype == torch.int8
        if "vision_tower" not in name or not quantized:
            yield name, tensor
            continue
        parts = waiting.setdefault(module, {})
        parts[part] = tensor
        if _complete(parts):
            yield f"{module}.weight", dequantize(waiting.pop(module))
    if waiting:
        raise ValueError(f"incomplete quantized weights of the vision tower: {sorted(waiting)}")
