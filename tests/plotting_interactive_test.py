"""Browser snapshots retain observations rather than model references."""

import json
from base64 import b64decode
from dataclasses import replace
from html import unescape

import pytest
from matplotlib import pyplot as plt

from gana import I, Prg, V, inf, sigma
from gana.plotting import (
    Series,
    area,
    grid,
    interactive,
    line,
    scatter,
    stacked,
)
from gana.plotting import _view as views


def payload(view):
    return json.loads(
        view.to_html()
        .split('<script type="application/json">')[1]
        .split("</script>")[0]
    )


def profile(key, values, **kwargs):
    return Series(
        x=(1, 2),
        coordinates=(1, 2),
        domain=("hour",),
        key=(key,),
        values=values,
        label=key,
        unit="MWh",
        **kwargs,
    )


def dispatch(first, second):
    panel = (
        stacked(profile("Local", first))
        + stacked(profile("Grid", second))
        + scatter(profile("Demand", (4, 6)))
    )
    return grid(
        [panel.with_options(title="Power", ylim=(0, 8))],
        [line(profile("Heat", (3, 5)), title="Heat")],
        sharex=True,
        xlabel="Hour",
        ticks=(1, 2),
    )


def example():
    return interactive(
        {
            "Low": dispatch((4.250825, 6.468647), (0, 0)),
            "High": dispatch((0, 4.444444), (4.666667, 2.555556)),
        },
        selector="Gas price",
        compare=True,
        captions={"Low": "Cost < 1500"},
    )


def test_grid_matches_quantities_preserves_contributions_and_units(tmp_path):
    caller = plt.figure()
    try:
        before = plt.get_fignums()
        view = example()
        assert plt.get_fignums() == before
        path = tmp_path / "dispatch.html"
        assert view.save(path) == path
        assert path.read_text(encoding="utf-8") == view.to_html()
        assert "Cost &lt; 1500" in view.to_html()
        with pytest.raises(ValueError, match="HTML"):
            view.save(tmp_path / "plot.pdf")
        records = payload(view)
        assert records["schema"] == 1 and records["compare"]
        assert records["selector"] == "Gas price"
        low, high = records["cases"]
        assert [low["name"], high["name"]] == ["Low", "High"]
        a, b = low["rows"], high["rows"]
        assert [r["panel"] for r in a] == ["Power"] * 3 + ["Heat"]
        assert [r["key"] for r in a] == [r["key"] for r in b]
        assert len({r["key"] for r in b}) == 4
        assert len({r["group"] for r in a + b}) == 1
        assert {r["unit"] for r in a + b} == {"MWh"}
        assert a[1]["values"] == [0, 0]
        assert b[1]["values"] == [4.666667, 2.555556]
        assert b[2]["values"] == [4, 6]
        x, y = b[0]["positions"]
        assert 0 < x < y < 1
        assert b[0]["bounds"] != b[-1]["bounds"]
    finally:
        plt.close(caller)


def test_text_data_and_source_are_isolated_in_repeated_output(monkeypatch):
    bad = '</script><img src=x onerror="bad()">'
    unselected = "unselected result"
    record = profile(bad, (0, None), source=unselected)
    plot = line(record, title=bad)
    view = interactive({bad: plot}, selector=bad)
    assert bad not in view.to_html()
    assert unselected not in view.to_html()
    assert str(id(record)) not in view.to_html()
    assert 'sandbox="allow-scripts"' in view._repr_html_()
    assert view.to_html() in unescape(view._repr_html_())
    assert view._repr_png_().startswith(b"\x89PNG")
    row = payload(view)["cases"][0]["rows"][0]
    assert row["label"] == bad
    assert row["values"] == [0, None]
    seen = []
    monkeypatch.setattr(views, "display", seen.append)
    assert view.display() is None
    assert seen == [view]


def test_input_mutation_and_static_exports(tmp_path):
    values = [2, 3, float("nan")]
    plot = line(values, x=[1, 5, 20], step="mid", xscale="log")
    file = tmp_path / "plot.png"
    plot.save(file, profile="print")
    before = file.read_bytes()
    view = interactive(plot)
    plot.save(file, profile="print")
    assert file.read_bytes() == before
    plot.options["title"] = "Changed later"
    values[0] = 42
    row = payload(view)["cases"][0]["rows"][0]
    assert row["x"] == ["1", "5", "20"]
    assert row["values"] == [2, 3, None]
    assert "Changed later" not in view.to_html()
    a, b, c = row["positions"]
    assert (b - a) / (c - a) == pytest.approx(0.53724357368)


def test_unaligned_and_repeated_coordinates_cannot_generate_changes():
    a = profile("Heat", (3, 5))
    cases = {
        "Base": line(a),
        "Reordered": line(replace(a, coordinates=(2, 1))),
        "Units": line(replace(a, unit="kWh")),
        "Site": line(replace(a, key=("Other",))),
        "Other hours": line(replace(a, domain=("another day",))),
        "First": line(replace(a, x=(1, 1))),
        "Second": line(replace(a, x=(1, 1))),
    }
    rows = [
        c["rows"][0]
        for c in payload(interactive(cases, compare=True))["cases"]
    ]
    assert len({r["key"] for r in rows}) == len(cases)
    assert rows[0]["group"] != rows[1]["group"]
    assert rows[-1]["group"] != rows[-2]["group"]


def test_equal_array_lengths_do_not_identify_cases():
    view = interactive({"A": line([1, 2]), "B": line([5, 6])}, compare=True)
    a, b = [c["rows"][0] for c in payload(view)["cases"]]
    assert a["group"] != b["group"]


def test_native_cases_survive_expiry():
    p = Prg(history_limit=2)
    p.t = I(size=2)
    p.v = V(p.t)
    p.min1 = p.v >= [1, 2]
    p.cost = inf(sigma(p.v))
    p.opt()
    p.min2 = p.v >= [2, 3]
    p.opt()
    view = interactive({"A": p.v.line(), "B": p.v.line(n_sol=1)}, compare=True)
    p.opt()
    assert list(p.solutions) == [1, 2]
    a, b = [c["rows"][0] for c in payload(view)["cases"]]
    assert a["key"] == b["key"]
    assert a["values"] == [1, 2]
    assert b["values"] == [2, 3]
    assert str(id(p.v)) not in view.to_html()
    with pytest.raises(ValueError, match="No stored solution"):
        p.v.line()


def test_blank_cell_and_sparse_categorical_profiles():
    plot = grid([None, line([-1, 2], x=["west", "east"])])
    view = interactive(plot)
    (row,) = payload(view)["cases"][0]["rows"]
    assert row["bounds"][0] > 0.5
    assert row["x"] == ["west", "east"]
    svg = view.to_html().split("base64,")[1].split('"')[0]
    assert b"<svg" in b64decode(svg)


@pytest.mark.parametrize(
    ("data", "exc"),
    [({}, ValueError), ({" ": line([1])}, ValueError), ({"X": 1}, TypeError)],
)
def test_invalid_cases(data, exc):
    with pytest.raises(exc):
        interactive(data)


def test_invalid_labels_and_failed_render_leave_caller_figures_alone():
    with pytest.raises(ValueError, match="selector"):
        interactive(line([1]), selector="")
    with pytest.raises(ValueError, match="captions"):
        interactive({"known": line([1])}, captions={"unknown": "text"})
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="observations"):
        interactive(grid([None]))
    with pytest.raises(ValueError, match="one coordinate"):
        interactive(line(replace(profile("A", (1, 2)), coordinates=(1,))))
    with pytest.raises(ValueError, match="support area"):
        interactive(area([1, 2]))
    with pytest.raises(ValueError, match="matching units"):
        s = profile("A", (1, 2))
        interactive(line(s) + line(replace(s, unit="kWh")))
    assert plt.get_fignums() == before
