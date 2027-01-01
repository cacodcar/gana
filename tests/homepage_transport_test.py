"""The homepage's three shipping rules meet at exact capacity boundaries."""

import json
from pathlib import Path


def test_transport_map_has_shared_edges():
    """Each boundary must have the same endpoints on both sides."""
    path = "docs/_static/plots/homepage/transport.html"
    html = (Path(__file__).parents[1] / path).read_text(encoding="utf-8")
    payload = html.split('<script type="application/json">')[1].split(
        "</script>"
    )[0]
    (case,) = json.loads(payload)["cases"]
    (row,) = case["rows"]
    local, second_short, first_short = (
        set(map(tuple, region["vertices"])) for region in row["regions"]
    )
    full = (350, 600)
    assert local & first_short == {(350, 0), full}
    assert local & second_short == {(0, 600), full}
    assert first_short & second_short == {full}
    assert first_short - local == {(950, 0)}
    assert second_short - local == {(0, 950)}
