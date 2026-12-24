"""Packed solver order is independent of public SciPy exports."""

from dataclasses import replace

import numpy as np
import pytest

from gana import I, Prg, V, inf, sigma
from gana.backends import _highs_sparse


def mixed():
    p = Prg()
    p.t = I(size=3)
    p.count = V(p.t, itg=True, nn=False)
    p.idle = V(p.t)
    p.on = V(p.t, bnr=True)
    p.dispatch = V(p.t)
    p.floor = p.dispatch >= 0
    p.balance = p.count + p.dispatch - p.on == 0
    p.limit = p.dispatch <= 5
    p.goal = inf(sigma(p.dispatch - 2 * p.count) + 3)
    return p._native_export()


def test_filtered_reordered_matrix_moves_directly_to_solver(monkeypatch):
    snapshot = mixed()
    expected = _highs_sparse.arrays(replace(snapshot, compiled=None))

    def reject_projection(*args):
        pytest.fail("The native solver path built a SciPy submatrix")

    monkeypatch.setattr(snapshot, "sparse_matrix", reject_projection)
    actual = _highs_sparse.arrays(snapshot)
    assert actual.keys() == expected.keys()
    for name, data in actual.items():
        assert data.shape == expected[name].shape
        assert data.dtype == expected[name].dtype
        assert data.tobytes() == expected[name].tobytes()
    actual["value"][:] = 0
    actual["columns"][:] = 0
    again = _highs_sparse.arrays(snapshot)
    np.testing.assert_array_equal(again["value"], expected["value"])
    np.testing.assert_array_equal(again["columns"], expected["columns"])


def test_replacing_the_objective_reuses_the_column_permutation():
    model = mixed()
    for costs in ({1: 9.0, 8: -2.0}, {0: 0.0, 2: 7.5}, {}):
        changed = replace(model, objective=costs)
        expected = _highs_sparse.arrays(replace(changed, compiled=None))
        np.testing.assert_equal(_highs_sparse.costs(changed), expected["cost"])
