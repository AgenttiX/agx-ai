"""Tests for running the Umber Finch check."""

from pathlib import Path
import sys

import pytest

from agx_ai.claude import umber_finch


@pytest.mark.parametrize("up_to_date", [True, False])
def test_main_clones_before_import(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], up_to_date: bool) -> None:
    script_dir = tmp_path / "Umber-Finch-check"
    urls: list[str] = []

    def clone_or_pull(url: str, path: Path) -> bool:
        urls.append(url)
        path.mkdir()
        (path / "umber_finch_check.py").write_text("def main():\n    return 2\n", encoding="utf-8")
        return up_to_date

    monkeypatch.setattr(umber_finch, "UMBER_SCRIPT_DIR", script_dir)
    monkeypatch.setattr(umber_finch, "clone_or_pull", clone_or_pull)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.delitem(sys.modules, "umber_finch_check", raising=False)
    try:
        assert umber_finch.main() == 2
    finally:
        sys.modules.pop("umber_finch_check", None)
    assert urls == [umber_finch.UMBER_URL]
    assert ("existing version" in capsys.readouterr().err) is not up_to_date
