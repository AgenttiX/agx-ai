"""Tests of agx_ai.structure.evolution, the interactive figures of the models."""

import datetime
import json
import re

import pytest

from agx_ai.structure.evolution import Point, figure, place_labels, points, render_html
from agx_ai.utils.models import Model, Ranking, read_models

DATE = datetime.date(2030, 1, 1)


def _ranking() -> Ranking:
    a = Model("org/Qwen-A", "Qwen-A", DATE, aa_slug="a", progress_index=200.0, intelligence_index=20.0,
              evaluated_as="high")
    tuned = Model("org/T", "Tuned <T>", DATE + datetime.timedelta(days=60), base=a)
    b = Model("org/B", "B", DATE + datetime.timedelta(days=200), aa_slug="b", progress_index=150.0)
    return Ranking(DATE, "1", "5.1", (a, tuned, b), (), ())


def test_points() -> None:
    """The models without own results have the values of their base, and those without any value are left out."""
    progress = points(_ranking(), "progress_index")
    assert [(p.model.name, p.value, p.inherited, p.family()) for p in progress] == [
        ("Qwen-A", 200.0, False, "Qwen"), ("Tuned <T>", 200.0, True, "Qwen"), ("B", 150.0, False, "Other")]
    assert [p.model.name for p in points(_ranking(), "intelligence_index")] == ["Qwen-A", "Tuned <T>"]
    text = progress[1].hover("progress_index")
    for part in ("Tuned &lt;T&gt;", "2030-03-02", "Progress Index v1: 200.0", "high", "base model Qwen-A"):
        assert part in text


def test_figure() -> None:
    fig = figure(_ranking(), "progress_index")
    content = json.loads(str(fig.to_json()))
    qwen = next(trace for trace in content["data"] if trace.get("name") == "Qwen")
    assert qwen["y"] == [200.0, 200.0]
    assert qwen["marker"]["color"][0] == qwen["marker"]["line"]["color"] != qwen["marker"]["color"][1]
    assert "Progress Index v1" in content["layout"]["yaxis"]["title"]["text"]
    page = render_html(fig, "T & T", "test-figure")
    assert page == render_html(figure(_ranking(), "progress_index"), "T & T", "test-figure")
    assert "<title>T &amp; T</title>" in page
    assert '<div id="test-figure"' in page
    assert "https://cdn.plot.ly/plotly-" in page
    # Plotly's JavaScript is not included
    assert len(page) < 50_000
    # Each tag is on its own line, except for those that are empty or have only a short text
    assert [line for line in page.splitlines() if re.search(r"<[^>]+>\s*<(?!/)", line)] == []
    # The texts of the figure cannot have tags that would end the script
    script = page.partition("Plotly.newPlot(")[2].partition("</script>")[0]
    assert "<" not in script


def test_figure_without_values() -> None:
    ranking = Ranking(DATE, "1", "5.1", (Model("org/A", "A", DATE),), (), ())
    with pytest.raises(ValueError, match="No model has a value"):
        figure(ranking, "progress_index")


def test_labels() -> None:
    """Models at the same place get their labels on different sides, and those without space for it get none."""
    models = tuple(Model(f"org/{i}", f"Model {i}", DATE, aa_slug=str(i), progress_index=200.0) for i in range(6))
    labels = place_labels(points(Ranking(DATE, "1", "5.1", models, (), ()), "progress_index"))
    assert labels == {"Model 0": "middle left", "Model 1": "middle right"}


@pytest.mark.parametrize(("name", "family"), [
    ("Gemma 4 31B", "Gemma"), ("DiffusionGemma 26B A4B", "Gemma"), ("Mistral 5 Nano", "Mistral"),
    ("Qwen4-35B-A3B", "Qwen"), ("Inkling 2 Mini", "Other"),
])
def test_family(name: str, family: str) -> None:
    assert Point(Model("org/model", name, DATE, aa_slug="a"), 1.0, "1").family() == family


def test_models_yaml() -> None:
    """The figures can be drawn from the actual file, and nearly all models have a label."""
    ranking = read_models()
    assert figure(ranking, "intelligence_index").data
    pts = points(ranking, "progress_index")
    assert len(pts) == len(ranking.llms)
    assert {p.model.name for p in pts if not p.inherited} <= place_labels(pts).keys()
