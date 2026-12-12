"""Exercise the named MPS handoff within the solver worker."""

import numpy as np
import pytest

from gana import Prg, V, inf
from gana.backends import _gurobi_solver
from gana.isolated import _build, _save


def test_worker_maps_mixed_columns_and_offset(tmp_path):
    """The binary precedes the integer in MPS but follows it in Gana."""
    m = Prg()
    m.units, m.on = V(itg=True), V(bnr=True)
    m.demand = 2 * m.units + m.on >= 5
    m.cost = inf(2 * m.units + m.on + 3.125)
    columns = _build(lambda: m, tmp_path)
    _gurobi_solver.run_worker(tmp_path, {"Threads": 1, "OutputFlag": 0})
    path = tmp_path / "solution.json"
    assert _save(tmp_path, columns, path) == "optimal"
    m.import_solution(path)
    assert m.obj() == 8.125
    assert m.X[0] == [2, 1]


def test_worker_releases_environment_and_publishes_no_infeasible_primal(
    tmp_path,
):
    """An invalid option must not affect a subsequent solve in this process."""
    m = Prg()
    m.x = V()
    m.limit = m.x <= -1
    m.cost = inf(m.x)
    _build(lambda: m, tmp_path)
    with pytest.raises(RuntimeError, match="Isolated Gurobi solve failed"):
        _gurobi_solver.run_worker(tmp_path, {"UnknownGanaParameter": 1})
    _gurobi_solver.run_worker(tmp_path, {"OutputFlag": 0})
    assert not (tmp_path / "primal.csv").exists()


def test_ordered_reduced_bounds_share_their_storage():
    """Keep contiguous domain arrays when the integer already comes last."""
    m = Prg()
    m.x, m.y = V(), V(itg=True)
    m.floor = m.x >= 1.25
    m.cap = m.y <= 3.75
    r = m.crumple()
    snapshot = r._native_export()
    lower, upper = snapshot._endpoints(snapshot.selected)
    assert np.shares_memory(lower, r.effective_bounds.lower)
    assert np.shares_memory(upper, r.effective_bounds.upper)
    assert lower.tolist() == [1.25, 0]
    assert upper.tolist() == [np.inf, 3]
