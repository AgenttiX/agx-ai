"""Read ``models.yaml``, the ranking of the models of the configurations, into dataclasses.

``read_models()`` returns a :class:`Ranking` with the LLMs, embedding models and rerankers as :class:`Model` objects.
The fields of the file are described at its start. To update the results in it, see :mod:`agx_ai.utils.model_index`.
"""

from collections.abc import Iterable
from dataclasses import dataclass
import datetime
from pathlib import Path
import re
from typing import Any

import yaml

MODELS_FILE: Path = Path(__file__).resolve().parents[2] / "models.yaml"
#: The endings of the repository names that are not a part of the name of the model
_SUFFIX_RE = re.compile(r"-(?:it|gguf|q4_0|unquantized)(?=-|$)", re.IGNORECASE)
#: The words of the names of the Gemma models whose capitalization differs from str.capitalize()
_GEMMA_WORDS: dict[str, str] = {"diffusiongemma": "DiffusionGemma", "embeddinggemma": "EmbeddingGemma", "qat": "QAT"}


@dataclass(frozen=True, slots=True)
class Model:
    """A model of ``models.yaml``."""

    #: The repository on Hugging Face
    model: str
    #: The human-readable name, e.g. "Gemma 4 26B A4B QAT"
    name: str
    release_date: datetime.date
    #: The names that the configurations serve it with, if they differ from the repository
    served_names: tuple[str, ...] = ()
    #: The model that this one was fine-tuned or quantized from
    base: Model | None = None
    #: The last part of the address of its page on Artificial Analysis
    aa_slug: str | None = None
    #: The results of this model itself. For those that also cover the models without results, see :attr:`evaluated`.
    progress_index: float | None = None
    intelligence_index: float | None = None
    #: The reasoning effort of the indexes
    evaluated_as: str | None = None
    #: The results of the embedding models
    mmteb: float | None = None
    mmeb_v2: float | None = None

    @property
    def evaluated(self) -> Model:
        """The model whose index values to use for this one: itself, or if it has not been evaluated, its base."""
        return self if self.base is None or self.aa_slug is not None else self.base.evaluated


@dataclass(frozen=True, slots=True)
class Ranking:
    """The contents of ``models.yaml``, each list from the best model to the worst."""

    updated: datetime.date
    progress_index_version: str
    intelligence_index_version: str
    llms: tuple[Model, ...]
    embedding_models: tuple[Model, ...]
    rerankers: tuple[Model, ...]


def display_name(repository: str) -> str:
    """The human-readable name of a model from its repository, e.g. "Gemma 4 31B" from "google/gemma-4-31B-it".

    The names of the Gemma models are written with spaces, and those of the others as in their repository.
    """
    name = _SUFFIX_RE.sub("", repository.rpartition("/")[2])
    words = name.split("-")
    if not words[0].lower().endswith("gemma"):
        return name
    return " ".join(_GEMMA_WORDS.get(w.lower(), w[:1].upper() + w[1:]) for w in words)


def _parse(section: Iterable[dict[str, Any]]) -> tuple[Model, ...]:
    """Convert a section of the file. The base of a model has to be before it."""
    models: dict[str, Model] = {}
    for fields in section:
        repository, base = fields["model"], fields.get("base")
        if base is not None and base not in models:
            raise ValueError(f"The base of {repository} is not before it in the file: {base}")
        values: dict[str, Any] = {
            "name": display_name(repository), **fields,
            "served_names": tuple(fields.get("served_names", ())), "base": None if base is None else models[base]}
        models[repository] = Model(**values)
    return tuple(models.values())


def read_models(path: Path = MODELS_FILE) -> Ranking:
    """Read ``models.yaml``."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    sections = ("llms", "embedding_models", "rerankers")
    values: dict[str, Any] = {key: _parse(value) if key in sections else value for key, value in data.items()}
    return Ranking(**values)
