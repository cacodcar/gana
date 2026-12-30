"""Check the downloadable example against the embedded comparison."""

import json
from pathlib import Path
from runpy import run_path

PLOTS = Path(__file__).resolve().parents[1] / "docs/_static/plots"


def orders(path):
    """Read the quantities independently of fonts and layout."""
    text = path.read_text(encoding="utf-8")
    record = text.split('<script type="application/json">')[1].split(
        "</script>"
    )[0]
    data = json.loads(record)
    assert data["compare"]
    entries = []
    for case in data["cases"]:
        (row,) = case["rows"]
        assert row["x"] == ["morning", "afternoon", "evening"]
        entries.append((case["name"], row["values"]))
    return entries


def test_price_cut_moves_three_units_from_evening(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_path(str(PLOTS / "orders.py"))
    expected = [("Before", [4, 1, 4]), ("After", [4, 4, 1])]
    for directory in (PLOTS, tmp_path):
        assert orders(directory / "orders.html") == expected
        assert (directory / "orders.png").read_bytes().startswith(b"\x89PNG")
