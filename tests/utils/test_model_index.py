"""Tests of agx_ai.utils.model_index with synthetic pages, without network access."""

import datetime
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from agx_ai.utils import model_index
from agx_ai.utils.model_index import ModelIndexError

TODAY = datetime.date(2030, 2, 3)
OLD = """\
# Header
updated: 2030-01-01
progress_index_version: "1"
intelligence_index_version: "4"

llms:
  - model: org/A  # Note of A
    served_names: [org/a-quantized]
    aa_slug: a
    release_date: 2029-01-01
    progress_index: 200.0
    intelligence_index: 20.0  # Note of the value
    evaluated_as: high
  # Comment of the fine-tuned model
  - model: org/A-tuned
    base: org/A
    release_date: 2029-02-01
  # Comment of B
  - model: org/B
    aa_slug: b

# The next section
rerankers:
  - model: org/R
"""


def page(key: str, models: list[dict[str, Any]], version: str) -> str:
    """A page with the data split into two scripts in the middle of a string, as on the real site."""
    data = f'1:["$",{{"other":[{{"slug":"x"}}],"{key}":{json.dumps(models)},"name":"Artificial Analysis {version}"}}]\n'
    middle = data.index("releaseDate") + 3 if "releaseDate" in data else len(data) // 2
    return "<html>" + "".join(
        f"<script>self.__next_f.push([1,{json.dumps(part)}])</script>" for part in (data[:middle], data[middle:]))


def progress_page(a: float = 200.04, b: float | None = 150.0) -> str:
    return page("models", [
        {"slug": "a", "name": "A (Xhigh)", "releaseDate": "2029-01-01", "progressIndex": a},
        {"slug": "b", "name": "B \"2\"", "releaseDate": "2029-03-01", "progressIndex": b},
    ], "Progress Index v1")


def intelligence_page(a: float | None = 21.26, b: float | None = None) -> str:
    return page("initialModels", [
        {"name": "A (Xhigh)", "release": {}, "intelligenceIndex": a},
        {"name": "A (Low)", "release": {}, "intelligenceIndex": 5.0},
        {"name": "B \"2\"", "release": {}, "intelligenceIndex": b},
    ], "Intelligence Index v5.1")


def update(progress: str, intelligence: str, text: str = OLD) -> str:
    return model_index.update_text(text, model_index.parse_results(progress, intelligence), TODAY)


def test_update() -> None:
    """The values are updated and added, and everything else is kept, also the comments."""
    expected = (
        OLD.replace("updated: 2030-01-01", "updated: 2030-02-03").replace('version: "4"', 'version: "5.1"')
        .replace("20.0  #", "21.3  #").replace("evaluated_as: high", "evaluated_as: xhigh")
        .replace("aa_slug: b\n", "aa_slug: b\n    release_date: 2029-03-01\n    progress_index: 150.0\n"))
    new = update(progress_page(), intelligence_page())
    assert new == expected
    assert update(progress_page(), intelligence_page(), new) == new


def test_order() -> None:
    """The entries are sorted with their comments, and the fine-tuned model follows its base."""
    new = update(progress_page(b=300.0), intelligence_page())
    assert [m["model"] for m in yaml.safe_load(new)["llms"]] == ["org/B", "org/A", "org/A-tuned"]
    assert "llms:\n  # Comment of B\n  - model: org/B\n" in new
    assert "  # Comment of the fine-tuned model\n  - model: org/A-tuned\n" in new
    assert new.endswith("\n\n# The next section\nrerankers:\n  - model: org/R\n")


def test_base_of_base() -> None:
    """A model that is based on a fine-tuned model follows it."""
    text = OLD.replace("  # Comment of B\n", "  # Comment of B\n  - model: org/A-tuned-GGUF\n    base: org/A-tuned\n")
    models = yaml.safe_load(update(progress_page(b=300.0), intelligence_page(), text))["llms"]
    assert [m["model"] for m in models] == ["org/B", "org/A", "org/A-tuned", "org/A-tuned-GGUF"]


def test_same_result() -> None:
    """Models with the same result stay in their order, and the fine-tuned model stays with its base."""
    models = yaml.safe_load(update(progress_page(b=200.0), intelligence_page()))["llms"]
    assert [m["model"] for m in models] == ["org/A", "org/A-tuned", "org/B"]


def test_result_removed() -> None:
    """A result of an older version of the index is removed if the current version has none."""
    models = yaml.safe_load(update(progress_page(), intelligence_page(a=None, b=10.0)))["llms"]
    assert "intelligence_index" not in models[0]
    assert models[2]["intelligence_index"] == 10.0


def test_not_on_intelligence_page() -> None:
    """A missing model is fine if it has no result in the file, but else it may only have been renamed."""
    intelligence = intelligence_page(b=10.0)
    assert "progress_index: 150.0" in update(progress_page(), intelligence_page().replace("B ", "C "))
    with pytest.raises(ModelIndexError, match="org/A is no longer on"):
        update(progress_page(), intelligence.replace("A (Xhigh)", "A (xhigh)"))


@pytest.mark.parametrize(("progress", "intelligence", "message"), [
    (progress_page(b=None), intelligence_page(), "no Progress Index for b"),
    ("<html></html>", intelligence_page(), "progressIndex"),
    (progress_page(), "<html></html>", "intelligenceIndex"),
    (progress_page(), intelligence_page(a=None), "No model has both indexes"),
    (progress_page().replace("Progress Index v1", "Progress Index"), intelligence_page(), "version of the Progress"),
])
def test_unexpected_page(progress: str, intelligence: str, message: str) -> None:
    with pytest.raises(ModelIndexError, match=message):
        update(progress, intelligence)


@pytest.mark.parametrize(("old", "new", "message"), [
    ("    aa_slug: b\n", "", "org/B needs an aa_slug or a base"),
    ("base: org/A", "base: org/C", "base of org/A-tuned is not in the file"),
    ("base: org/A", "base: org/A-tuned", "do not lead to an aa_slug: org/A-tuned"),
    ("model: org/B", "model: org/A", "twice"),
    ("    aa_slug: b\n", "    aa_slug: b\n  # Comment\n", "comment without a model"),
    ("updated: ", "changed: ", "one line with updated"),
])
def test_unexpected_file(old: str, new: str, message: str) -> None:
    assert old in OLD
    with pytest.raises(ModelIndexError, match=message):
        update(progress_page(), intelligence_page(), OLD.replace(old, new))


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A dry run and an error leave the file as it is."""
    path = tmp_path / "models.yaml"
    path.write_text(OLD, encoding="utf-8")
    pages = {model_index.PROGRESS_URL: progress_page(), model_index.INTELLIGENCE_URL: intelligence_page()}
    monkeypatch.setattr(model_index, "fetch", pages.__getitem__)

    model_index.main(["--dry-run", "--file", str(path)])
    assert "+    progress_index: 150.0" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == OLD

    model_index.main(["--file", str(path)])
    assert "progress_index: 150.0" in path.read_text(encoding="utf-8")
    capsys.readouterr()
    model_index.main(["--file", str(path)])
    assert "up to date" in capsys.readouterr().out

    path.write_text(OLD, encoding="utf-8")
    pages[model_index.PROGRESS_URL] = "<html></html>"
    with pytest.raises(SystemExit, match="was not changed"):
        model_index.main(["--file", str(path)])
    assert path.read_text(encoding="utf-8") == OLD
