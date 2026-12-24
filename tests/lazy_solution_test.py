"""Solve-time snapshots, lazy display, and versioned result histories."""

import json
from copy import deepcopy

import pytest

from gana import I, Prg, V, inf, sigma
from gana.block.solution import Solution


def test_numeric_reads_skip_all_coordinate_formatting(monkeypatch):
    """A value read must leave ordered members and display records unborn."""
    p = Prg()
    p.hour, p.site = I(size=24), I(size=50)
    p.flow = V(p.site, p.hour)
    p.spare = V(p.site)
    p.o = inf(sigma(p.flow))
    expected = list(range(len(p.flow)))
    p._load_values((expected, sum(expected)))
    site_count = len(p.site._.family.cache)
    hour_count = len(p.hour._.family.cache)
    calls = []
    original = V.latex

    def observed(variable):
        calls.append(1)
        return original(variable)

    monkeypatch.setattr(V, "latex", observed)
    p._birth_solution()
    solution = p.solution
    assert solution.asdict() == {"flow": expected, "spare": [None] * 50}
    assert calls == []
    assert len(p.site._.family.cache) == site_count
    assert len(p.hour._.family.cache) == hour_count
    assert p.flow._symbol_storage.states == {}
    assert solution(p.flow[-1])["values"] == expected[-1]
    selected = p.flow(p.site[1:3], p.hour[5:1:-2])
    assert solution(selected)["values"] == [29, 27, 53, 51]
    assert len(calls) == 5
    assert list(p.flow._symbol_storage.states) == [len(expected) - 1]
    assert solution["spare"]["n"] == list(range(1200, 1250))
    assert len(calls) == 55
    assert p.spare._symbol_storage.states == {}


def test_solve_time_labels_survive_edits_and_copy():
    """Member edits and later model changes cannot rewrite prior output."""
    p = Prg()
    p.hour = I(size=4, start=5)
    p.x = V(p.hour)
    p.hour[0].name = "dawn"
    p.x[1]._ltx = "custom"
    p.x[2].index = (p.hour[0],)
    p.x[3].index = {(p.hour[1],), (p.hour[2],)}
    p.o = inf(sigma(p.x))
    p._load_values(([1, 2, 3, 4], 10))
    p._birth_solution()
    reference = Solution()
    reference.update(list(p.variables))
    old = p.solution
    p.x[1]._ltx = "changed"
    p.hour[0].name = "late"
    p.hour._ltx = "other"
    p.X[0][0] = 90
    p.x[1].X[0] = 91
    p._load_values(([4, 3, 2, 1], 10))
    p._birth_solution()
    clone = deepcopy(old)
    assert old(p.x[1]) == reference(p.x[1])
    assert old["x"] == clone["x"] == reference["x"]
    assert p.solution["x"]["latex"] != old["x"]["latex"]
    assert p.solution.asdict()["x"] == [4, 3, 2, 1]


def test_interleaved_growth_and_public_list_identity():
    """Noncontiguous columns keep their order, values and original extent."""
    p = Prg()
    p.i, p.j, p.k = I("a", "b"), I("c"), I("d")
    p.x = V(p.i, mutable=True)
    p.y = V(p.i)
    p.x |= V(p.j)
    p.o = inf(sigma(p.x) + sigma(p.y))
    p._load_values(([1, 2, 3, 4, 5], 15))
    p._birth_solution()
    old = p.solution
    p.x |= V(p.k)
    with pytest.raises(IndexError):
        old(p.x[-1])
    assert old(p.x[2])["index"] == {"c": {"j": 0}}
    assert deepcopy(old)["x"]["n"] == [0, 1, 4]
    public = old.asdict()["x"]
    assert public == [1, 2, 5]
    public[2] = -4
    assert old(p.x[2])["values"] == -4
    assert old["x"]["values"] is public
    assert old["x"]["n"] == [0, 1, 4]
    assert old["x"] is old["x"]
    assert p.x[2].X == {0: 5}
    assert old.asdict() == {"x": [1, 2, -4], "y": [3, 4]}


@pytest.mark.parametrize("extra", [{}, {"V2": 7}])
def test_export_uses_frozen_values_and_actual_column_names(tmp_path, extra):
    """Retain optional columns, status and binary names across later edits."""
    p = Prg()
    p.x, p.flag, p.spare = V(), V(bnr=True), V()
    p.o = inf(p.x + p.flag)
    snapshot = p._native_export()
    record = {
        "format_version": 1,
        "formulation_fingerprint": p._solution_fingerprint(snapshot),
        "objective_sense": "min",
        "objective_value": 4.25,
        "status": "incumbent",
        "values": {"V0": 3.25, "X1": 1, **extra},
    }
    path = tmp_path / "import.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    p.import_solution(path)
    assert p.solution.asdict()["spare"] == [extra.get("V2")]
    p.solution.asdict()["x"][0] = -3
    p.X[0][0] = -2
    p.flag[0].X[0] = 0
    with pytest.raises(TypeError):
        p.flag[0].bnr = False
    p.overwrite = True
    p.flag = V()
    p.o = inf(p.x + p.flag)
    out = tmp_path / "out.json"
    p.export_solution(out, n_sol=0)
    assert json.loads(out.read_text(encoding="utf-8")) == record


def test_copied_product_and_explicit_scalar_history():
    """Read edited scalar values in a new snapshot of a prior solve."""
    p = Prg()
    p.a, p.b = I(size=4), I(size=3)
    p.x = V(p.a, p.b)
    p.o = inf(sigma(p.x))
    p._load_values((list(range(12)), 66))
    p._birth_solution()
    p.x[4].X[0] = 14
    manual = Solution()
    manual.update(p.variables)
    restored = deepcopy(manual)
    expected = Solution()
    expected.update(list(p.variables))
    assert restored.asdict()["x"][4] == 14
    assert manual(p.x[4]) == expected(p.x[4])
    assert restored["x"] == expected["x"]
    saved = p.solutions[0]
    assert isinstance(saved, Solution)
    assert saved is p.solution
    assert saved(p.x[4])["values"] == 4


def test_export_matches_sorted_json_for_mixed_columns(tmp_path, monkeypatch):
    """Check lexical ordering across decimal widths and omitted variables."""
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.i = I(size=62)
    p.unused, p.flag, p.x = V(p.i), V(p.i, bnr=True), V(p.i)
    p.o = inf(sigma(p.x) + sigma(p.flag))
    p.opt()
    out = tmp_path / "mixed.json"
    p.export_solution(out)
    text = out.read_text(encoding="utf-8")
    record = json.loads(text)
    assert text == json.dumps(record, indent=2, sort_keys=True) + "\n"
    assert record["values"] == {
        **{f"X{n}": 0 for n in range(62, 124)},
        **{f"V{n}": 0 for n in range(124, 186)},
    }
