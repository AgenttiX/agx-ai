"""Tests of the ranking of the models in ``models.yaml``."""

import datetime
from pathlib import Path
import re
from typing import Any

import pytest
import yaml

REPO_DIR: Path = Path(__file__).resolve().parent.parent
RANKING: dict[str, Any] = yaml.safe_load((REPO_DIR / "models.yaml").read_text(encoding="utf-8"))
_SERVED_NAME_RE = re.compile(
    r"^\s*served-model-name: *[\"']?([^\s\"'#]+)|--served-model-name[ =]+[\"']?([^\s\"'\\]+)", re.M)
_PRESET_RE = re.compile(r"^\[([^\]*]+/[^\]]+)\]", re.M)


def names(section: str) -> list[str]:
    """The names of the models of a section in lower case, with those that the configurations serve them with."""
    return [n.lower() for m in RANKING[section] for n in (m["model"], *m.get("served_names", ()))]


def served_models() -> dict[str, str]:
    """The names of the models that the configurations serve in lower case, each with one of the files that has it."""
    result: dict[str, str] = {}
    for pattern, regex in (("*.y*ml", _SERVED_NAME_RE), ("*.container", _SERVED_NAME_RE), ("*.ini", _PRESET_RE)):
        for directory in ("llama-cpp*", "vllm*"):
            for path in REPO_DIR.glob(f"{directory}/{pattern}"):
                for match in regex.finditer(path.read_text(encoding="utf-8")):
                    name = next(g for g in match.groups() if g)
                    if "$" not in name:
                        result[name.lower()] = str(path.relative_to(REPO_DIR))
    return result


@pytest.mark.parametrize(("section", "score"), [("llms", "progress_index"), ("embedding_models", "mmteb")])
def test_sorted(section: str, score: str) -> None:
    """The models are from the best to the worst, and those without a result follow their base."""
    models = RANKING[section]
    scores = [m[score] for m in models if score in m]
    assert scores == sorted(scores, reverse=True)
    group: set[str] = set()
    for m in models:
        if score in m:
            group = {m["model"]}
        else:
            assert m["base"] in group, m["model"]
            group.add(m["model"])


def test_fields() -> None:
    """Every model has a release date, and every LLM can be updated with ``agx_ai.utils.model_index``."""
    models = [m for section in ("llms", "embedding_models", "rerankers") for m in RANKING[section]]
    assert [m["model"] for m in models if type(m.get("release_date")) is not datetime.date] == []
    assert [m["model"] for m in RANKING["llms"] if "aa_slug" not in m and "base" not in m] == []
    assert [m["model"] for m in RANKING["llms"] if ("aa_slug" in m) != ("progress_index" in m)] == []


def test_unique() -> None:
    all_names = [n for section in ("llms", "embedding_models", "rerankers") for n in names(section)]
    assert len(all_names) == len(set(all_names))


def test_complete() -> None:
    """Every model that a llama.cpp or vLLM configuration serves is in the ranking."""
    served = served_models()
    assert len(served) > 10
    known = {n for section in ("llms", "embedding_models", "rerankers") for n in names(section)}
    assert {name: path for name, path in served.items() if name not in known} == {}
