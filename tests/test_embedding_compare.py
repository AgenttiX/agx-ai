"""Tests of agx_ai.benchmark.embedding_compare with a fake server."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

from agx_ai.benchmark import embedding_compare as ec
from tests.fake_server import EMBEDDING_MODEL, FakeServer, embed_text


def test_cosine() -> None:
    assert ec.cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert ec.cosine([1.0, 0.0], [0.0, 2.0]) == pytest.approx(0.0)
    assert ec.cosine([1.0, 1.0], [2.0, 2.0]) == pytest.approx(1.0)
    assert ec.cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="longer"):
        ec.cosine([1.0], [1.0, 2.0])


def test_texts_cover_short_long_and_languages() -> None:
    texts = ec.texts()
    assert len(texts) == 10
    assert min(len(t) for t in texts) < 40
    assert max(len(t) for t in texts) > 5000
    assert any(not t.isascii() for t in texts)
    assert ec.texts() == texts  # deterministic, so that saved references stay comparable


def test_read_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / "x.env"
    env.write_text('OTHER=1\nLLAMA_API_KEY="secret"\n', encoding="utf-8")
    assert ec.read_api_key(str(env)) == "secret"
    monkeypatch.setenv("LLAMA_API_KEY", "from-env")
    assert ec.read_api_key(None) == "from-env"
    monkeypatch.delenv("LLAMA_API_KEY")
    assert ec.read_api_key(None) is None


def test_embed_with_fake_server() -> None:
    with FakeServer("vllm", api_key="k") as server:
        model, vectors = ec.embed(server.url, "k", EMBEDDING_MODEL, ["llamas eat grass", "the GPU"])
    assert model == EMBEDDING_MODEL
    assert len(vectors) == 2
    assert ec.cosine(vectors[0], embed_text("llamas eat grass")) == pytest.approx(1.0)


def test_save_and_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    ref = tmp_path / "ref.json"
    with FakeServer("vllm") as server:
        args = ["embedding_compare", "--url", server.url, "--model", EMBEDDING_MODEL]
        monkeypatch.setattr(sys, "argv", [*args, "--save", str(ref)])
        ec.main()
        saved = json.loads(ref.read_text(encoding="utf-8"))
        assert saved["texts"] == ec.texts()
        assert len(saved["embeddings"]) == len(saved["texts"])
        monkeypatch.setattr(sys, "argv", [*args, "--reference", str(ref)])
        ec.main()
    out = capsys.readouterr().out
    assert "min 1.000000, mean 1.000000" in out


def test_reference_with_other_texts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"model": "m", "texts": ["other"], "embeddings": [[1.0]]}), encoding="utf-8")
    with FakeServer("vllm") as server:
        monkeypatch.setattr(sys, "argv", ["embedding_compare", "--url", server.url, "--model", EMBEDDING_MODEL,
                                          "--reference", str(ref)])
        with pytest.raises(SystemExit, match="differ"):
            ec.main()


def test_sentence_transformers_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """--sentence-transformers embeds in FP32 on the CPU without the model's prompts; compared with the fake server."""
    calls: list[dict] = []

    class FakeEncoder:
        def __init__(self, model: str, **kwargs: object) -> None:
            calls.append({"model": model, **kwargs})

        def encode(self, texts: list[str], **kwargs: object) -> list[FakeVector]:
            calls.append(kwargs)
            return [FakeVector(embed_text(texts[0]))]

    class FakeVector(list):
        def tolist(self) -> list[float]:
            return list(self)

    real_import = ec.importlib.import_module

    def fake_import(name: str) -> object:
        if name == "sentence_transformers":
            return types.SimpleNamespace(SentenceTransformer=FakeEncoder)
        return real_import(name)

    monkeypatch.setattr(ec.importlib, "import_module", fake_import)
    ref = tmp_path / "ref.json"
    args = ["embedding_compare", "--sentence-transformers", EMBEDDING_MODEL, "--save", str(ref)]
    monkeypatch.setattr(sys, "argv", args)
    ec.main()
    assert calls[0] == {"model": EMBEDDING_MODEL, "device": "cpu", "model_kwargs": {"dtype": "float32"}}
    assert calls[1] == {"prompt": "", "normalize_embeddings": True}
    assert json.loads(ref.read_text(encoding="utf-8"))["model"] == EMBEDDING_MODEL
    with FakeServer("vllm") as server:
        monkeypatch.setattr(sys, "argv", ["embedding_compare", "--url", server.url, "--model", EMBEDDING_MODEL,
                                          "--reference", str(ref)])
        ec.main()
    assert "min 1.000000, mean 1.000000" in capsys.readouterr().out
