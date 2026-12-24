"""Check direct arrays, solve-time label snapshots and bulk result reads."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from gana import I, Prg, V, inf, sigma
from gana.backends import _highs_sparse
from gana.block.result_identity import _coordinate_hash
from gana.block.solution import Solution
from gana.indexing.label_runs import LabelCapture


def test_direct_arrays_follow_solver_order_and_unused_columns():
    """A removed row still anchors a column. Integer columns come last."""
    p = Prg()
    p.count = V(itg=True, nn=False)
    p.idle = V()
    p.flag = V(bnr=True)
    p.spare = V()
    p.cost_only = V()
    p.balance = p.flag + p.count == 1
    p.floor = p.spare >= 0
    p.goal = inf(3 * p.cost_only - p.count + 7)
    snapshot = p._native_export()
    data = _highs_sparse.arrays(snapshot)
    assert snapshot.prefixes == b"V\0XVV"
    assert replace(snapshot, compiled=None).prefixes == snapshot.prefixes
    np.testing.assert_equal(data["columns"], [2, 3, 4, 0])
    np.testing.assert_equal(data["integer"], [1, 0, 0, 1])
    np.testing.assert_equal(data["cost"], [0, 0, 3, -1])
    np.testing.assert_equal(data["offset"].item(), 7)
    np.testing.assert_equal(data["lower"], [0, 0, 0, -np.inf])
    np.testing.assert_equal(data["upper"], [1, np.inf, np.inf, np.inf])
    np.testing.assert_equal(data["row_lower"], [1])
    np.testing.assert_equal(data["row_upper"], [1])
    with pytest.raises(IndexError):
        snapshot.compiled.export_prefixes(b"ICBCC", [5])
    with pytest.raises(ValueError):
        snapshot.compiled.export_prefixes(b"IC", [])


@pytest.mark.parametrize("start", [-3, 7])
def test_mixed_label_stream_matches_explicit_json(monkeypatch, start):
    """Compare complete hashes across batches and a changed parent label."""
    p = Prg()
    p.site = I("east", "west")
    p.t = I(size=4173, start=start)
    p.x = V(p.site, p.t)
    p.y = V(p.east, p.t[5:])
    original = _coordinate_hash(p)
    p.t.name = '期 "A"\\☀'
    p.t[41].name = "special\nperiod"
    p.t[55].pos = [12]
    renamed = _coordinate_hash(p)
    assert original != renamed
    monkeypatch.setattr(LabelCapture, "runs", lambda *_: iter(()))
    assert _coordinate_hash(p) == renamed


def test_output_freezes_mixed_labels_before_edits(tmp_path):
    """Compare compact display records against scalar iteration at solve."""
    p = Prg()
    p.site = I("north", "south")
    p.h = I(size=63, start=2)
    p.x = V(p.north, p.h)
    p.y = V(p.h[2:], p.site)
    p.h[27].name = "late"
    p.cost = inf(sigma(p.x) + sigma(p.y))
    p.opt()
    path = tmp_path / "solution.json"
    p.export_solution(path)
    record = json.loads(path.read_bytes())
    expected = Solution()
    expected.update(list(p.variables))
    p.h[11].name = "renamed"
    p.h.name = "weekday"
    assert _coordinate_hash(p) != record["coordinate_fingerprint"]
    frozen = deepcopy(p.solution)
    for family in ("x", "y"):
        assert frozen[family] == p.solution[family] == expected[family]
    with pytest.raises(ValueError, match="coordinates"):
        p.import_solution(path)
    assert p.n_solutions == 1


def test_list_output_observes_edits_and_omitted_members_without_wrappers():
    """Use original IDs in reversed views and preserve stored None values."""
    p = Prg()
    p.h = I(size=10)
    p.x, p.idle = V(p.h), V(p.h)
    p.cap = p.x == list(range(10))
    p.cost = inf(sigma(p.x))
    p.opt()
    states = p.x._symbol_storage.owner.states
    view = p.x(p.h[::-2])
    assert p.x.output(aslist=True) == list(range(10))
    assert view.output(aslist=True) == [9, 7, 5, 3, 1]
    assert p.idle.output(aslist=True) == [None] * 10
    assert not states
    p.X[0][1] = 99
    p.x[7].X[0] = 22
    del p.x[3].X[0]
    assert view.output(aslist=True) == [9, 22, 5, 1]
    assert view.output(n_sol=1, aslist=True) == []
    assert set(states) == {3, 7}
    assert p.solution.asdict()["x"] == list(range(10))


def test_read_prior_to_interleaved_growth_skips_later_columns():
    p = Prg()
    p.i, p.j, p.k = I("a", "b"), I("c"), I("d")
    p.x = V(p.i, mutable=True)
    p.y = V(p.i)
    p.x |= V(p.j)
    p.goal = inf(sigma(p.x) + sigma(p.y))
    p._load_values(([1, 2, 3, 4, 5], 15))
    p._birth_solution()
    p.x |= V(p.k)
    assert p.x.output(aslist=True) == [1, 2, 5]
    p.x[-1].X[0] = 9
    assert p.x.output(aslist=True) == [1, 2, 5, 9]


def test_scalar_output_keeps_explicit_history_without_a_selection():
    """A scalar already has its history, including missing and null entries."""
    p = Prg()
    p.h = I(size=3)
    p.x = V(p.h)
    member = p.x[2]
    member.X = {0: None, 1: 7}
    assert member.output(aslist=True) == [None]
    assert member.output(n_sol=1, aslist=True) == [7]
    del member.X[1]
    assert member.output(n_sol=1, aslist=True) == []
