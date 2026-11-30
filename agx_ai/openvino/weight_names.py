"""Mapping the weight constants of an OpenVINO IR exported by optimum-intel to the tensors of the PyTorch checkpoint.

optimum-intel names the constants of the linear layers and embeddings after their PyTorch parameters, e.g.
``self.model.language_model.layers.0.self_attn.q_proj._openvino_orig_weight`` for
``model.language_model.layers.0.self_attn.q_proj.weight``, and the compressed (FP16) embeddings
``self.model.model.language_model.embed_tokens.weight_compressed``. The other constants, e.g. the norms, have generic
names (``Constant_123_compressed``) and have to be matched by value (see convert_gemma4_qat.py).

This module uses only the Python standard library, so that it can be tested without OpenVINO.
"""

import re

_ORIG_WEIGHT = re.compile(r"^self\.(?:model\.)*(model\.(?!model\.).+)\._openvino_orig_weight$")
_COMPRESSED = re.compile(
    r"^self\.(?:model\.)*?((?:model\.)?(?:language_model|vision_tower|embed_vision)\..+)_compressed$")


def checkpoint_key(constant_name: str) -> str | None:
    """The checkpoint tensor of a named weight constant of the IR, or None for a generic constant name."""
    if match := _ORIG_WEIGHT.match(constant_name):
        return match.group(1) + ".weight"
    if match := _COMPRESSED.match(constant_name):
        key = match.group(1)
        return key if key.startswith("model.") else "model." + key
    return None


# The multiplication by the weight of an RMS norm, e.g.
# "__module.model.language_model.layers.0.input_layernorm/aten::mul/Multiply_1", and by the layer scalar of a decoder
# layer, e.g. "__module.model.language_model.layers.0/aten::mul_/Multiply".
_NORM_WEIGHT = re.compile(r"^__module\.(?:model\.)*(model\.(?!model\.)[^/]*norm)/aten::mul/Multiply_1$")
_LAYER_SCALAR = re.compile(r"^__module\.(?:model\.)*(model\.(?!model\.)[^/]*\.layers\.\d+)/aten::mul_/Multiply$")


def consumer_key(consumer_name: str) -> str | None:
    """The checkpoint tensor of an unnamed constant, from the name of the operation that uses it, or None."""
    if match := _NORM_WEIGHT.match(consumer_name):
        return match.group(1) + ".weight"
    if match := _LAYER_SCALAR.match(consumer_name):
        return match.group(1) + ".layer_scalar"
    return None
