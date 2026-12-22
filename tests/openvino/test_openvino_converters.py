"""Tests of the converters of agx_ai.openvino with tiny random models instead of the downloads.

These find the incompatibilities between the versions of the libraries that an import does not, e.g. PyTorch 2.16
without the TorchScript tracing that OpenVINO 2026.5 needs. They need the versions of the converter container, and are
skipped in the development environment:

    uv run --project openvino-npu-convert --isolated --with pytest pytest -o addopts= tests/openvino
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ov: Any = pytest.importorskip("openvino")
nncf: Any = pytest.importorskip("nncf")
torch: Any = pytest.importorskip("torch")
pytest.importorskip("openvino_tokenizers")
transformers: Any = pytest.importorskip("transformers")

from agx_ai.openvino import convert_embeddinggemma2, convert_int4_sym  # noqa: E402

TEXTS = ["title: none | text: An example document.", "short text"]


def run(model: Any, inputs: list[Any]) -> np.ndarray:
    """The first output of an OpenVINO model on the CPU in FP32."""
    return ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})(inputs)[0]


def constant_types(model: Any) -> set[str]:
    """The element types of the constants of an OpenVINO model."""
    return {op.get_element_type().get_type_name() for op in model.get_ops() if op.get_type_name() == "Constant"}


@pytest.fixture
def tokenizer() -> Any:
    """A small BPE tokenizer."""
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = tokenizers.decoders.ByteLevel()
    backend.train_from_iterator(TEXTS, tokenizers.trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<pad>", "<unk>"],
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet()))
    return transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>")


def test_export_embeddinggemma2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokenizer: Any) -> None:
    """The exported model gives the same embeddings as transformers, also with padding and dynamic shapes."""
    modeling = transformers.models.embedding_gemma2.modeling_embedding_gemma2
    config = transformers.models.embedding_gemma2.configuration_embedding_gemma2.EmbeddingGemma2TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    torch.manual_seed(0)
    model = modeling.EmbeddingGemma2TextModel(config).float()

    def from_pretrained(value: Any) -> SimpleNamespace:
        return SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: value)

    monkeypatch.setattr(convert_embeddinggemma2, "AutoTokenizer", from_pretrained(tokenizer))
    monkeypatch.setattr(convert_embeddinggemma2, "AutoModel", from_pretrained(SimpleNamespace(language_model=model)))
    monkeypatch.setattr(convert_embeddinggemma2, "AutoConfig", from_pretrained(SimpleNamespace(text_config=config)))
    # The export replaces repeat_kv of transformers. Count the calls to see that transformers still uses it,
    # and restore the original function after the test.
    calls = []
    repeat_kv = convert_embeddinggemma2.repeat_kv
    monkeypatch.setattr(convert_embeddinggemma2, "repeat_kv", lambda x, n: (calls.append(n), repeat_kv(x, n))[1])
    monkeypatch.setattr(transformers.integrations.sdpa_attention, "repeat_kv",
                        transformers.integrations.sdpa_attention.repeat_kv)
    monkeypatch.setattr(modeling, "repeat_kv", modeling.repeat_kv)

    convert_embeddinggemma2.export(tmp_path, "revision")
    assert calls

    batch = tokenizer(TEXTS, return_tensors="pt", padding=True)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    assert not mask.all()
    with torch.no_grad():
        expected = convert_embeddinggemma2.TextModel(model, config.sliding_window)(ids, mask).numpy()
    actual = run(tmp_path / "openvino_model.xml", [ids.numpy(), mask.numpy()])
    valid = mask.bool().numpy()
    np.testing.assert_allclose(actual[valid], expected[valid], atol=1e-3)

    # The tokenizer is an OpenVINO model too. The import of openvino_tokenizers registers its operations.
    tokenize = ov.Core().compile_model(tmp_path / "openvino_tokenizer.xml", "CPU")
    np.testing.assert_array_equal(tokenize([TEXTS[0]])["input_ids"][0], tokenizer(TEXTS[0])["input_ids"])
    exported = transformers.AutoConfig.from_pretrained(tmp_path)
    assert exported.max_position_embeddings == convert_embeddinggemma2.MAX_POSITION_EMBEDDINGS


def test_convert_int4_sym(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The weights of the FP16 language model are in INT4, and the other files are those of the INT4 model."""
    ops = pytest.importorskip("openvino.opset13")
    rng = np.random.default_rng(0)
    x = ops.parameter([-1, 256], np.float32)
    y = x
    for _ in range(3):  # NNCF keeps the first and the last layer in INT8.
        y = ops.matmul(y, ops.constant(rng.normal(size=(256, 256)).astype(np.float32) / 16), False, True)
    name = convert_int4_sym.LANGUAGE_MODEL
    repos = {"int4": tmp_path / "int4", "fp16": tmp_path / "fp16"}
    for path in repos.values():
        path.mkdir()
    ov.save_model(ov.Model([y], [x]), repos["fp16"] / f"{name}.xml", compress_to_fp16=True)
    (repos["int4"] / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(convert_int4_sym, "snapshot_download", lambda repo, **_kwargs: str(repos[repo]))

    output = tmp_path / "output"
    output.mkdir()
    convert_int4_sym.convert(output, dict.fromkeys(repos, "revision"), "int4", "fp16", 128)

    assert (output / "config.json").read_text(encoding="utf-8") == "{}"
    assert "i4" in constant_types(ov.Core().read_model(output / f"{name}.xml"))
    inputs = [rng.normal(size=(8, 256)).astype(np.float32)]
    actual, expected = run(output / f"{name}.xml", inputs), run(repos["fp16"] / f"{name}.xml", inputs)
    assert np.corrcoef(actual.ravel(), expected.ravel())[0, 1] > 0.95
