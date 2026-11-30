"""Tests of agx_ai.openvino.weight_names, which maps the weight constants of an OpenVINO IR to checkpoint tensors."""

import pytest

from agx_ai.openvino.weight_names import checkpoint_key, consumer_key


@pytest.mark.parametrize(("name", "key"), [
    ("self.model.language_model.layers.0.self_attn.q_proj._openvino_orig_weight",
     "model.language_model.layers.0.self_attn.q_proj.weight"),
    ("self.model.language_model.per_layer_model_projection._openvino_orig_weight",
     "model.language_model.per_layer_model_projection.weight"),
    ("self.model.model.vision_tower.encoder.layers.3.mlp.up_proj.linear._openvino_orig_weight",
     "model.vision_tower.encoder.layers.3.mlp.up_proj.linear.weight"),
    ("self.model.model.embed_vision.embedding_projection._openvino_orig_weight",
     "model.embed_vision.embedding_projection.weight"),
    ("self.model.language_model.embed_tokens.weight_compressed", "model.language_model.embed_tokens.weight"),
    ("self.model.model.language_model.embed_tokens.weight_compressed", "model.language_model.embed_tokens.weight"),
    ("self.language_model.embed_tokens_per_layer.weight_compressed",
     "model.language_model.embed_tokens_per_layer.weight"),
    ("self.model.model.vision_tower.patch_embedder.position_embedding_table_compressed",
     "model.vision_tower.patch_embedder.position_embedding_table"),
])
def test_named_constants(name: str, key: str) -> None:
    assert checkpoint_key(name) == key


@pytest.mark.parametrize("name", [
    "Constant_216637_compressed", "10_compressed",
    "__module.model.language_model.rotary_emb/aten::to/Convert_compressed",
    "__module.model.model.vision_tower.pooler/aten::masked_fill/ConvertLike_compressed",
])
def test_generic_constants(name: str) -> None:
    assert checkpoint_key(name) is None


@pytest.mark.parametrize(("name", "key"), [
    ("__module.model.language_model.layers.0.input_layernorm/aten::mul/Multiply_1",
     "model.language_model.layers.0.input_layernorm.weight"),
    ("__module.model.language_model.layers.7.self_attn.q_norm/aten::mul/Multiply_1",
     "model.language_model.layers.7.self_attn.q_norm.weight"),
    ("__module.model.language_model.norm/aten::mul/Multiply_1", "model.language_model.norm.weight"),
    ("__module.model.language_model.per_layer_projection_norm/aten::mul/Multiply_1",
     "model.language_model.per_layer_projection_norm.weight"),
    ("__module.model.model.vision_tower.encoder.layers.0.post_feedforward_layernorm/aten::mul/Multiply_1",
     "model.vision_tower.encoder.layers.0.post_feedforward_layernorm.weight"),
    ("__module.model.language_model.layers.12/aten::mul_/Multiply", "model.language_model.layers.12.layer_scalar"),
    ("__module.model.language_model.layers.0.input_layernorm/aten::pow/Power", None),
    ("__module.model.language_model/aten::mul/Multiply", None),
    ("__module.model.language_model.layers.0.self_attn/aten::matmul/MatMul_1", None),
])
def test_consumer_keys(name: str, key: str | None) -> None:
    assert consumer_key(name) == key
