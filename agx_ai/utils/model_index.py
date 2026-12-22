"""Update the intelligence indexes and the release dates of the LLMs in ``models.yaml`` from Artificial Analysis.

Run with ``uv run -m agx_ai.utils.model_index`` (``--dry-run`` shows the changes without saving them). For every LLM
with an ``aa_slug`` (the last part of the address of its page, https://artificialanalysis.ai/models/<aa_slug>) this
updates ``release_date``, ``progress_index``, ``intelligence_index`` and ``evaluated_as``, and then sorts the LLMs by
the Progress Index, each followed by the models without own results that are based on it (``base``). The comments
directly above an entry move with it. The embedding models and the rerankers have no results there and are left as
they are.

The values are in the data that the web pages embed for their charts, as the API of Artificial Analysis has no Progress
Index. The format of that data is not documented and can change at any time: if a page or a model is not as expected,
the script stops without changing the file. The terms of use of the site restrict automated requests, so each run makes
only one request for each of the two pages. Run it by hand when needed, not on a schedule.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import datetime
import difflib
import json
from pathlib import Path
import re
from typing import Any
import urllib.request

import yaml

from agx_ai.utils.models import MODELS_FILE

PROGRESS_URL: str = "https://artificialanalysis.ai/evaluations/artificial-analysis-progress-index"
#: This page has the Intelligence Index of all current models. The page of the index itself has only a selection.
INTELLIGENCE_URL: str = "https://artificialanalysis.ai/leaderboards/models"
#: The order of the fields of an LLM in the file
FIELDS: tuple[str, ...] = (
    "model", "name", "served_names", "base", "aa_slug", "release_date", "progress_index", "intelligence_index",
    "evaluated_as")

_NEXT_DATA_RE = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
_EFFORT_RE = re.compile(r"\(([^()]+)\)$")
_ENTRY_RE = re.compile(r"  - model: *(\S+)")
_FIELD_RE = re.compile(r"(?:  - |    )(\w+):")


class ModelIndexError(Exception):
    """The web pages or the file are not as expected."""


@dataclass(frozen=True, slots=True)
class Result:
    """The results of a model."""

    release_date: str
    progress_index: float
    #: None if there is no result for the current version of the index
    intelligence_index: float | None
    #: Whether the model is on the page of the Intelligence Index, with or without a result
    on_intelligence_page: bool
    #: The reasoning effort, if the name of the model has it, e.g. "xhigh"
    evaluated_as: str | None


@dataclass(frozen=True, slots=True)
class Results:
    """The results of all models by their slug, and the versions of the indexes."""

    models: dict[str, Result]
    progress_version: str
    intelligence_version: str


def fetch(url: str) -> str:
    """The HTML of a web page."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def page_data(html: str) -> str:
    """The data that a Next.js page embeds in its scripts, as text that has JSON in it."""
    return "".join(json.loads(part) for part in _NEXT_DATA_RE.findall(html))


def find_models(data: str, *keys: str) -> list[dict[str, Any]]:
    """The longest JSON list in the data of a page whose items all have the given keys."""
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    for match in re.finditer(r'\[\{"', data):
        try:
            items, _ = decoder.raw_decode(data, match.start())
        except json.JSONDecodeError:
            continue
        if len(items) > len(found) and all(isinstance(i, dict) and all(k in i for k in keys) for i in items):
            found = items
    if not found:
        raise ModelIndexError(f"The page has no list of models with {', '.join(keys)}: has its format changed?")
    return found


def find_version(data: str, index: str) -> str:
    """The version of an index that a page is about, e.g. "5.1"."""
    versions = set(re.findall(rf'"Artificial Analysis {index} v(\d+(?:\.\d+)*)"', data))
    if len(versions) != 1:
        raise ModelIndexError(f"The version of the {index} is unclear: {sorted(versions) or 'not found'}")
    return versions.pop()


def parse_results(progress_html: str, intelligence_html: str) -> Results:
    """Combine the results of the two pages. The second one has no slugs, so its models are found by their names."""
    progress_data, intelligence_data = page_data(progress_html), page_data(intelligence_html)
    intelligence = {
        m["name"]: m["intelligenceIndex"]
        for m in find_models(intelligence_data, "name", "release", "intelligenceIndex")}
    models: dict[str, Result] = {}
    matches = 0
    for m in find_models(progress_data, "slug", "name", "releaseDate", "progressIndex"):
        if m["progressIndex"] is None or m["releaseDate"] is None:
            continue
        value = intelligence.get(m["name"])
        matches += value is not None
        effort = _EFFORT_RE.search(m["name"])
        models[m["slug"]] = Result(
            release_date=datetime.date.fromisoformat(m["releaseDate"]).isoformat(),
            progress_index=round(float(m["progressIndex"]), 1),
            intelligence_index=None if value is None else round(float(value), 1),
            on_intelligence_page=m["name"] in intelligence,
            evaluated_as=effort.group(1).lower() if effort else None)
    if not matches:
        raise ModelIndexError("No model has both indexes: do the pages still use the same names?")
    return Results(
        models, find_version(progress_data, "Progress Index"), find_version(intelligence_data, "Intelligence Index"))


def set_field(entry: list[str], name: str, value: str | None) -> list[str]:
    """Set a field of an entry of the file, or remove it if the value is None. A comment after the value is kept."""
    rank = FIELDS.index(name)
    position = 0
    for i, line in enumerate(entry):
        match = _FIELD_RE.match(line)
        if match is None:
            continue
        if match.group(1) == name:
            comment = re.search(r"\s+#.*$", line)
            new = [] if value is None else [f"    {name}: {value}{comment.group() if comment else ''}"]
            return [*entry[:i], *new, *entry[i + 1:]]
        if match.group(1) not in FIELDS or FIELDS.index(match.group(1)) < rank:
            position = i + 1
    return entry if value is None else [*entry[:position], f"    {name}: {value}", *entry[position:]]


def split_entries(lines: Sequence[str]) -> dict[str, list[str]]:
    """The entries of a section by the names of their models, each with the comments directly above it."""
    entries: dict[str, list[str]] = {}
    comments: list[str] = []
    current: list[str] | None = None
    for line in lines:
        if match := _ENTRY_RE.match(line):
            current = [*comments, line]
            comments = []
            if match.group(1) in entries:
                raise ModelIndexError(f"{match.group(1)} is in the file twice")
            entries[match.group(1)] = current
        elif line.startswith("  #"):
            comments.append(line)
        elif current is not None and not comments and line.startswith("    "):
            current.append(line)
        else:
            raise ModelIndexError(f"Unexpected line in the file: {line!r}")
    if comments:
        raise ModelIndexError(f"A comment without a model after it: {comments[0]!r}")
    return entries


def with_derived(model: str, models: dict[str, dict[str, Any]]) -> list[str]:
    """A model followed by the models without own results that are based on it, directly or through another model."""
    derived = [m for m, fields in models.items() if "aa_slug" not in fields and fields.get("base") == model]
    return [model, *(m for d in derived for m in with_derived(d, models))]


def update_text(text: str, results: Results, today: datetime.date) -> str:
    """The text of ``models.yaml`` with the new results. The file is edited as text to keep its comments."""
    parsed = {m["model"]: m for m in yaml.safe_load(text)["llms"]}
    lines = text.splitlines()
    start = lines.index("llms:") + 1
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith(" ")), len(lines))
    entries = split_entries(lines[start:end])

    for model, fields in parsed.items():
        slug, base = fields.get("aa_slug"), fields.get("base")
        if slug is None and base is None:
            raise ModelIndexError(f"{model} needs an aa_slug or a base")
        if slug is None:
            if base not in parsed:
                raise ModelIndexError(f"The base of {model} is not in the file: {base}")
            continue
        result = results.models.get(slug)
        if result is None:
            raise ModelIndexError(f"Artificial Analysis has no Progress Index for {slug} ({model})")
        if "intelligence_index" in fields and not result.on_intelligence_page:
            # The model may only have a different name there, so its result is not removed automatically
            raise ModelIndexError(
                f"{model} is no longer on {INTELLIGENCE_URL} with the same name as on {PROGRESS_URL}. "
                "If it has no Intelligence Index any more, remove the value from the file.")
        entry = set_field(entries[model], "release_date", result.release_date)
        entry = set_field(entry, "progress_index", str(result.progress_index))
        entry = set_field(
            entry, "intelligence_index",
            None if result.intelligence_index is None else str(result.intelligence_index))
        if result.evaluated_as is not None:
            entry = set_field(entry, "evaluated_as", result.evaluated_as)
        entries[model] = entry

    # The sort is stable: the models with the same result stay in their order
    ranked = sorted((m for m in entries if "aa_slug" in parsed[m]),
                    key=lambda m: -results.models[parsed[m]["aa_slug"]].progress_index)
    ordered = [m for r in ranked for m in with_derived(r, parsed)]
    if missing := entries.keys() - set(ordered):
        raise ModelIndexError(f"The bases of these models do not lead to an aa_slug: {', '.join(sorted(missing))}")
    lines[start:end] = [line for m in ordered for line in entries[m]]

    for name, value in (("updated", today.isoformat()), ("progress_index_version", f'"{results.progress_version}"'),
                        ("intelligence_index_version", f'"{results.intelligence_version}"')):
        found = [i for i, line in enumerate(lines) if line.startswith(f"{name}:")]
        if len(found) != 1:
            raise ModelIndexError(f"The file should have one line with {name}:")
        lines[found[0]] = f"{name}: {value}"
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """The command-line interface."""
    parser = argparse.ArgumentParser(
        prog="python -m agx_ai.utils.model_index",
        description="Update the intelligence indexes and the release dates of the LLMs in models.yaml.")
    parser.add_argument("--dry-run", action="store_true", help="show the changes without saving them")
    parser.add_argument("--file", type=Path, default=MODELS_FILE, help="the file to update (default: models.yaml)")
    args = parser.parse_args(argv)

    old = args.file.read_text(encoding="utf-8")
    try:
        new = update_text(old, parse_results(fetch(PROGRESS_URL), fetch(INTELLIGENCE_URL)),
                          datetime.datetime.now().astimezone().date())
    except (ModelIndexError, OSError) as e:
        raise SystemExit(f"{args.file.name} was not changed: {e}") from e
    if new == old:
        print(f"{args.file.name} is up to date.")
        return
    print("\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), "old", "new", lineterm="", n=2)))
    if not args.dry_run:
        args.file.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
