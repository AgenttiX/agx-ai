"""Interactive figures of the release dates and the intelligence of the models in ``../../models.yaml``.

The HTML files load Plotly's JavaScript from its CDN, so they are small but need an internet connection.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import datetime
import html
import json
import re
from typing import Literal

import plotly.graph_objects as go

from agx_ai.structure.draw import FONT, INK, LINE, MUTED, text_width
from agx_ai.utils.models import Model, Ranking

PAGE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ margin: 0; }}
#{div_id} {{ width: 100%; height: 100vh; }}
</style>
{cdn_tag}
</head>
<body>
<div id="{div_id}"></div>
<script>
Plotly.newPlot({script});
</script>
</body>
</html>
"""

type Index = Literal["intelligence_index", "progress_index"]
type Box = tuple[float, float, float, float]

NAMES: dict[Index, str] = {"intelligence_index": "Intelligence Index", "progress_index": "Progress Index"}
SOURCE_URL = "https://artificialanalysis.ai"
#: The families of models: name, start of the model names, color and marker. Fine-tuned models belong to the family of
#: their base. The colors are from the logos of the models:
#: - Gemma: the middle of the gradient of the star
#: - Mistral: the middle stripe of the M
#: - Qwen: the middle of the gradient from #665CEE to #332E91, as its lighter end is too close to the blue of Gemma
FAMILIES: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    ("Gemma", ("Gemma", "DiffusionGemma"), "#2e96ff", "square"),
    ("Mistral", ("Mistral",), "#fa500f", "triangle-up"),
    ("Qwen", ("Qwen",), "#4c45c0", "circle"),
    ("Other", ("",), "#676767", "diamond"),
)
GRID = "#e8ebee"
SURFACE = "#ffffff"
MARKER_SIZE = 11
LABEL_SIZE = 12
#: The size of the plot area in pixels for which the labels are placed. The figure itself fills the browser window.
PLOT_SIZE = (1000, 620)
#: The space between a marker and its label, which Plotly cannot set
GAP = "\N{NO-BREAK SPACE}"


@dataclass(frozen=True, slots=True)
class Point:
    """A model in a figure."""

    model: Model
    value: float
    version: str

    @property
    def inherited(self) -> bool:
        """Whether the value is that of the base model."""
        return self.model.evaluated is not self.model

    def family(self) -> str:
        """The family of the model, which is that of its original base model."""
        return next(name for name, starts, _, _ in FAMILIES if self.model.evaluated.name.startswith(starts))

    def hover(self, index: Index) -> str:
        """The text that is shown when pointing at the model."""
        evaluated = self.model.evaluated
        lines = [f"<b>{html.escape(self.model.name)}</b>", f"Released {self.model.release_date.isoformat()}",
                 f"{NAMES[index]} v{self.version}: {self.value:.1f}"]
        if evaluated.evaluated_as:
            lines.append(f"Evaluated as: {html.escape(evaluated.evaluated_as)}")
        if self.inherited:
            lines.append(f"Value of its base model {html.escape(evaluated.name)}")
        return "<br>".join(lines)


def points(ranking: Ranking, index: Index) -> list[Point]:
    """The LLMs that have a value of the index, themselves or through their base model."""
    version = ranking.progress_index_version if index == "progress_index" else ranking.intelligence_index_version
    values = ((m, getattr(m.evaluated, index)) for m in ranking.llms)
    return [Point(m, value, version) for m, value in values if value is not None]


def axis_ranges(pts: Sequence[Point]) -> tuple[tuple[datetime.date, datetime.date], tuple[float, float]]:
    """The ranges of the axes, with space around the points for the markers and the labels."""
    dates = [p.model.release_date for p in pts]
    values = [p.value for p in pts]
    days = max((max(dates) - min(dates)).days, 30)
    # There is more space on the left, as the labels of the first models are there
    left, right = (datetime.timedelta(days=max(days // part, 4)) for part in (6, 9))
    space = 0.08 * max(max(values) - min(values), 1)
    return (min(dates) - left, max(dates) + right), (min(values) - space, max(values) + space)


def _overlaps(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_labels(pts: Sequence[Point]) -> dict[str, str]:
    """The positions of the labels by the names of the models.

    The labels do not cover each other, the markers or the lines between the models.
    The models with their own results come first. A model is left out if it has no space for its label.
    """
    (x0, x1), (y0, y1) = axis_ranges(pts)
    width, height = PLOT_SIZE
    radius = MARKER_SIZE / 2 + 1
    centers = {p.model.name: ((p.model.release_date - x0).days / (x1 - x0).days * width,
                              (y1 - p.value) / (y1 - y0) * height) for p in pts}
    occupied: list[Box] = [(x - radius, y - radius, x + radius, y + radius) for x, y in centers.values()]
    for p in pts:
        if p.inherited:
            x, y = centers[p.model.name]
            occupied.append((centers[p.model.evaluated.name][0], y - 1, x, y + 1))
    placed: dict[str, str] = {}
    for p in sorted(pts, key=lambda p: p.inherited):
        x, y = centers[p.model.name]
        w, h = text_width(p.model.name + " ", LABEL_SIZE) + 2, LABEL_SIZE + 3
        sides: dict[str, Box] = {
            "middle right": (x + radius, y - h / 2, x + radius + w, y + h / 2),
            "middle left": (x - radius - w, y - h / 2, x - radius, y + h / 2),
            "top center": (x - w / 2, y - radius - h, x + w / 2, y - radius),
            "bottom center": (x - w / 2, y + radius, x + w / 2, y + radius + h),
        }
        # The base models are often followed by others with the same value, so their labels are on the left if possible
        order = sides if p.inherited else ("middle left", "middle right", "top center", "bottom center")
        for side in order:
            box = sides[side]
            if box[0] >= 0 and box[2] <= width and not any(_overlaps(box, other) for other in occupied):
                occupied.append(box)
                placed[p.model.name] = side
                break
    return placed


def _label(p: Point, position: str | None) -> str:
    """The label of a model, with a space on the side of the marker, or an empty one if it has no position."""
    if position is None:
        return ""
    name = html.escape(p.model.name)
    return {"middle right": GAP + name, "middle left": name + GAP}.get(position, name)


def _base_lines(pts: Iterable[Point]) -> go.Scatter:
    """The lines from the base models to those that have their values."""
    x: list[datetime.date | None] = []
    y: list[float | None] = []
    for p in pts:
        if p.inherited:
            x += [p.model.evaluated.release_date, p.model.release_date, None]
            y += [p.value, p.value, None]
    return go.Scatter(x=x, y=y, mode="lines", line={"color": LINE, "width": 1, "dash": "dot"}, opacity=0.5,
                      hoverinfo="skip", showlegend=False)


def title(index: Index) -> str:
    """The title of the figure of an index."""
    return f"{NAMES[index]} of the local models by release date"


def figure(ranking: Ranking, index: Index) -> go.Figure:
    """The figure of an index as a function of the release dates of the models."""
    pts = points(ranking, index)
    if not pts:
        raise ValueError(f"No model has a value of the {NAMES[index]}")
    labels = place_labels(pts)
    fig = go.Figure()
    subtitle = f'Source: <a href="{SOURCE_URL}">Artificial Analysis</a>, {ranking.updated.isoformat()}'
    # The lines are drawn first, so that they are below the markers
    if any(p.inherited for p in pts):
        fig.add_trace(_base_lines(pts))
    for family, _, color, symbol in FAMILIES:
        members = [p for p in pts if p.family() == family]
        if not members:
            continue
        fig.add_trace(go.Scatter(
            x=[p.model.release_date for p in members], y=[p.value for p in members], name=family,
            mode="markers+text",
            text=[_label(p, labels.get(p.model.name)) for p in members],
            textposition=[labels.get(p.model.name, "middle right") for p in members],
            textfont={"size": LABEL_SIZE, "color": INK}, cliponaxis=False,
            marker={"size": MARKER_SIZE, "symbol": symbol, "opacity": 1,
                    "color": [SURFACE if p.inherited else color for p in members],
                    "line": {"width": 2, "color": color}},
            hovertext=[p.hover(index) for p in members], hoverinfo="text",
        ))
    if any(p.inherited for p in pts):
        # Only for the legend
        fig.add_trace(go.Scatter(
            x=[None], y=[None], name="Value of the base model", mode="lines+markers",
            line={"color": LINE, "width": 1, "dash": "dot"},
            marker={"size": MARKER_SIZE, "color": SURFACE, "line": {"width": 2, "color": LINE}}))
    x_range, y_range = axis_ranges(pts)
    # One tick for each month, unless there are only a few months
    ticks = {"tickformat": "%b\n%Y", "dtick": "M1"} if (x_range[1] - x_range[0]).days > 120 else {}
    version = pts[0].version
    fig.update_layout(
        title={"text": title(index), "x": 0.01, "xanchor": "left",
               "font": {"size": 20}, "subtitle": {"text": subtitle, "font": {"size": 13, "color": MUTED}}},
        font={"family": FONT, "color": INK}, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        hovermode="closest", hoverdistance=24,
        hoverlabel={"bgcolor": SURFACE, "bordercolor": LINE, "font": {"color": INK, "family": FONT}},
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.01, "yanchor": "bottom"},
        margin={"l": 70, "r": 30, "t": 100, "b": 60},
        xaxis={"title": {"text": "Release date"}, "type": "date", "range": x_range, "gridcolor": GRID,
               **ticks},
        yaxis={"title": {"text": f"Artificial Analysis {NAMES[index]} v{version}"}, "range": y_range,
               "gridcolor": GRID, "zeroline": False},
    )
    return fig


def render_html(fig: go.Figure, title: str, div_id: str) -> str:
    """The figure as an HTML page that fills the window and is the same on every run with the same data.

    Plotly's own HTML has everything on one line. Only the tag that loads its JavaScript from the CDN is used from it,
    as it has the address of the right version and its hash.
    """
    cdn_tag = re.search(r'<script [^>]*\bsrc="https://[^>]*></script>', go.Figure().to_html(include_plotlyjs="cdn"))
    if cdn_tag is None:
        raise RuntimeError("The HTML of Plotly does not load its JavaScript from the CDN")
    content = json.loads(str(fig.to_json()))
    arguments = (div_id, content["data"], content["layout"], {"displaylogo": False, "responsive": True})
    # "<" is escaped so that a text cannot end the script, e.g. with "</script>"
    script = ", ".join(json.dumps(a, indent=2, ensure_ascii=False).replace("<", "\\u003c") for a in arguments)
    return PAGE.format(title=html.escape(title), div_id=html.escape(div_id), cdn_tag=cdn_tag.group(), script=script)
