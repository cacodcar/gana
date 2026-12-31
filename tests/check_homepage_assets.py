"""Compare homepage exports with the checked documentation examples."""

import argparse
import json
import sys
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

from bs4 import BeautifulSoup
from numpy.testing import assert_allclose
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "docs/_static/plots/homepage"


def read_map(folder):
    page = BeautifulSoup(
        (folder / "transport.html").read_bytes(), "html.parser"
    )
    assert page.select_one(".graph img")["src"].startswith(
        "data:image/svg+xml;base64,"
    )
    data = json.loads(
        page.select_one('script[type="application/json"]').string
    )
    (case,) = data["cases"]
    (row,) = case["rows"]
    return row


def check_studies():
    expected = ("diet", "machine", "batch", "energy", "facility", "transport")
    for slug in expected:
        with Image.open(PLOTS / f"{slug}-card.png") as image:
            assert image.width >= 600 and image.height >= 300
            image.verify()
    examples = run_path(str(ROOT / "docs/_examples.py"))
    assert tuple(row[0] for row in examples["STUDIES"]) == expected


def check_results(assets):
    expected = {
        "multiscale": (620, 2),
        "variables": (620, 2),
        "multiparametric": (465, 1.5),
        "symbolic-parameters": (620, 2),
        "reoptimization": (560, 0),
        "reduction": (620, 2),
    }
    saved = json.loads(
        (ROOT / "docs/_generated/homepage-results.json").read_text(
            encoding="utf-8"
        )
    )
    assert list(saved) == list(expected)
    examples = run_path(str(ROOT / "docs/_examples.py"))
    assert examples["battery_results"]() == saved
    assert len(list(examples["battery_views"]())) == 6
    actual = assets["capture_results"]()
    for key, (bill, packs) in expected.items():
        result = actual[key]
        assert result == saved[key], key
        assert_allclose([result["bill"], result["packs"]], [bill, packs])
        assert result["math"] and result["text"]
    assert "block" in actual["multiscale"]["math"][0]
    assert "load" in "".join(actual["multiparametric"]["math"])
    assert "fee" in "".join(actual["symbolic-parameters"]["math"])
    assert "12, 7" in actual["reduction"]["text"]


def check_map(assets):
    saved = read_map(PLOTS)
    assert saved["labels"] == ["First demand (units)", "Second demand (units)"]
    assert saved["points"] == [[400, 300]]
    assert len(saved["regions"]) == 3
    with Image.open(PLOTS / "transport.png") as picture:
        picture.verify()

    with TemporaryDirectory() as temp:
        folder = Path(temp)
        shipments, cost = assets["export_map"](folder)
        assert_allclose(shipments, [350, 0, 50, 300], atol=1e-7)
        assert_allclose(cost, 116950)
        expected = read_map(folder)
        for left, right in zip(
            saved["regions"], expected["regions"], strict=True
        ):
            assert left["label"] == right["label"]
            assert_allclose(
                sorted(left["vertices"]), sorted(right["vertices"]), atol=1e-7
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", type=Path, required=True)
    notebooks = parser.parse_args().notebooks
    sys.path.insert(0, str(ROOT / "tools"))
    assets = run_path(str(ROOT / "tools/homepage_assets.py"))
    assets["verify"](notebooks)
    check_studies()
    check_results(assets)
    check_map(assets)
    print("Verified six feature outputs and the transportation map.")
