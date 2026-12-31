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


def check_map(notebooks):
    saved = read_map(PLOTS)
    assert saved["labels"] == ["First demand (units)", "Second demand (units)"]
    assert saved["points"] == [[400, 300]]
    assert len(saved["regions"]) == 3
    with Image.open(PLOTS / "transport.png") as picture:
        picture.verify()

    sys.path.insert(0, str(ROOT / "tools"))
    assets = run_path(str(ROOT / "tools/homepage_assets.py"))
    assets["verify"](notebooks)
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
    check_map(parser.parse_args().notebooks)
    print("Verified the transportation map and marked shipment.")
