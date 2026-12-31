"""Two-parameter maps preserve geometry and labelled observations offline."""

import json
from base64 import b64decode
from dataclasses import replace

import pytest
from matplotlib import pyplot as plt

from gana import Prg, T, V, inf
from gana.plotting import grid, interactive, line
from gana.plotting.plot import Layer, Plot


def example():
    """Either lower bound may bind, with a gap above the capacity."""
    model = Prg()
    model.x = V()
    model.a = T(_=(0, 4))
    model.b = T(_=(0, 4))
    model.first = model.x >= model.a
    model.second = model.x >= model.b
    model.capacity = model.x <= 3
    model.cost = inf(model.x)
    return model.solve().plot(
        points=[(2, 1), (2, 2.5)], xlabel="First", ylabel="Second"
    )


def records(view):
    html = view.to_html()
    raw = html.split('<script type="application/json">')[1].split("</script>")[
        0
    ]
    return json.loads(raw)["cases"][0]["rows"]


def test_map_retains_patterns_points_and_shared_boundary(tmp_path):
    plot = example().with_options(legend=False)  # Count polygon fills only.
    view = interactive(plot)
    (record,) = records(view)
    assert record["labels"] == ["First", "Second"]
    assert record["limits"] == [[0, 4], [0, 4]]
    assert record["points"] == [[2, 1], [2, 2.5]]
    assert len(record["regions"]) == 2
    for area, data in zip(record["regions"], plot.data[:2], strict=True):
        assert area["ids"] == list(data.region_ids)
        assert area["label"] == data.label
        assert area["vertices"] == [list(p) for p in data.coordinates]
    svg = b64decode(view.to_html().split("base64,")[1].split('"')[0])
    assert svg.count(b"<pattern ") == 2
    assert view.save(tmp_path / "map.html").read_text() == view.to_html()


def test_grid_keeps_maps_separate_from_profile_coordinates():
    figure = grid([line([2, 3]), example()])
    first, second = records(interactive(figure))
    assert first["values"] == [2, 3]
    assert second["bounds"][0] > 0.5
    assert "positions" not in second
    assert "regions" not in first


def test_map_rejects_unrepresentable_overlays_and_axes():
    before = plt.get_fignums()
    plot = example()
    with pytest.raises(ValueError, match="linear axes"):
        interactive(plot.with_options(xscale="log", xlim=(0.1, 4)))
    lines = Layer("line", (replace(plot.data[-1], label="Line"),))
    with pytest.raises(ValueError, match="scatter points"):
        interactive(Plot([*plot.layers, lines], **plot.options))
    assert plt.get_fignums() == before
