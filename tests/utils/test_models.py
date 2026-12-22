"""Tests of agx_ai.utils.models, which reads ``models.yaml``."""

import datetime
from pathlib import Path

import pytest

from agx_ai.utils.models import display_name, read_models

TEXT = """\
updated: 2030-01-01
progress_index_version: "1"
intelligence_index_version: "5.1"
llms:
  - model: org/A-Preview
    name: Model A
    served_names: [org/a]
    aa_slug: a
    release_date: 2029-01-01
    progress_index: 200.0
    evaluated_as: high
  - model: org/A-tuned
    base: org/A-Preview
    release_date: 2029-02-01
  - model: org/A-tuned-GGUF
    base: org/A-tuned
    release_date: 2029-03-01
embedding_models:
  - model: org/E
    release_date: 2029-01-01
    mmteb: 60.5
rerankers:
  - model: org/R
    release_date: 2029-01-01
"""


@pytest.mark.parametrize(("repository", "name"), [
    ("google/gemma-4-31B-it", "Gemma 4 31B"),
    ("google/gemma-4-26B-A4B-it-qat-q4_0-unquantized", "Gemma 4 26B A4B QAT"),
    ("google/gemma-4-E4B-it-qat-q4_0-unquantized", "Gemma 4 E4B QAT"),
    ("google/diffusiongemma-26B-A4B-it", "DiffusionGemma 26B A4B"),
    ("google/embeddinggemma-2", "EmbeddingGemma 2"),
    ("Qwen/Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next"),
    ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-Embedding-0.6B"),
    ("org/Italic-it-GGUF", "Italic"),
])
def test_display_name(repository: str, name: str) -> None:
    assert display_name(repository) == name


def test_read_models(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(TEXT, encoding="utf-8")
    ranking = read_models(path)
    assert (ranking.updated, ranking.intelligence_index_version) == (datetime.date(2030, 1, 1), "5.1")
    a, tuned, gguf = ranking.llms
    assert (a.name, a.served_names, a.progress_index, a.intelligence_index) == ("Model A", ("org/a",), 200.0, None)
    assert a.release_date == datetime.date(2029, 1, 1)
    assert a.evaluated is a
    assert (gguf.name, gguf.base, gguf.progress_index) == ("A-tuned", tuned, None)
    assert gguf.evaluated is a
    assert ranking.embedding_models[0].mmteb == 60.5
    assert ranking.rerankers[0].model == "org/R"


def test_unknown_base(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(TEXT.replace("base: org/A-Preview", "base: org/B"), encoding="utf-8")
    with pytest.raises(ValueError, match="base of org/A-tuned is not before it"):
        read_models(path)
