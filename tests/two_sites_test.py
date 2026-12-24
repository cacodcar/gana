"""Compare equivalent capacity rows through the public Python interface."""

import numpy as np
import pytest
from highspy import Highs

from gana import I, P, Prg, V, inf, sigma
from gana.backends import _highs_sparse


def sites(summed, size=2):
    """Put an unused continuous family between quantities and flows."""
    p = Prg()
    p.site, p.h = I(size=size), I(size=1)
    p.qty = V(p.site, p.h, itg=True)
    p.idle = V(p.site, p.h)
    p.flow = V(p.site, p.h)
    p.price = P(p.site, _=[i + 1.125 for i in range(size)])
    p.floor = p.flow >= 0
    capacity = p.flow + p.qty
    p.cap = (sigma(capacity, p.h) if summed else capacity) <= 5
    p.goal = inf(sigma(p.price * p.flow - p.qty))
    return p


def edit_capacity(p, coefficient, summed):
    """Change one site while retaining the flow and integer column order."""
    site = p.site[1]
    capacity = p.flow(site, p.h) + coefficient * p.qty(site, p.h)
    p.cap |= (sigma(capacity, p.h) if summed else capacity) <= 5


def test_identical_inputs_before_and_after_reads():
    plain, summed = sites(False), sites(True)
    with plain.reuse(), summed.reuse():
        for coefficient in (1, 2, 3, 1):
            for p in (plain, summed):
                assert str(p.cap)
                assert p.A[1][1] == p.cap[1].A[1]
                edit_capacity(p, coefficient, p is summed)
                assert p.A_sparse[1, 1] == coefficient
            left = _highs_sparse.arrays(plain._native_export())
            right = _highs_sparse.arrays(summed._native_export())
            assert left.keys() == right.keys()
            for key, value in left.items():
                assert value.dtype == right[key].dtype
                assert value.shape == right[key].shape
                assert value.tobytes() == right[key].tobytes()
            np.testing.assert_array_equal(left["columns"], [4, 5, 0, 1])
            np.testing.assert_array_equal(
                left["value"], [1, 1, 1, coefficient]
            )


@pytest.mark.parametrize("summed", [False, True])
def test_reused_and_fresh_solutions_agree(summed, monkeypatch, tmp_path):
    live = sites(summed)
    loads, changes = [], []
    load, change = Highs.passModel, Highs.changeCoeff

    def record_load(model, *args):
        loads.append(model)
        return load(model, *args)

    def record_edit(model, *args):
        changes.append(args)
        return change(model, *args)

    def reject_mps(*args):
        pytest.fail("A direct edit tried to read an MPS file")

    first = tmp_path / "first.json"
    expected = []
    for factor in (1, 2):
        fresh = sites(summed)
        if factor != 1:
            edit_capacity(fresh, factor, summed)
        fresh.opt()
        expected.append((fresh.obj(), fresh.X[0]))

    monkeypatch.setattr(Highs, "passModel", record_load)
    monkeypatch.setattr(Highs, "changeCoeff", record_edit)
    monkeypatch.setattr(Highs, "readModel", reject_mps)
    with live.reuse(solver=True):
        live.opt()
        live.export_solution(first)
        assert (live.obj(), live.X[0]) == expected[0]
        assert live.X[0] == [5, 5, None, None, 0, 0]
        assert live.obj() == -10
        saved = live.A_sparse
        edit_capacity(live, 2, summed)
        assert saved[1, 1] == 1
        assert live.A[1][1] == 2
        live.opt()
        assert (live.obj(), live.X[1]) == expected[1]
        assert live.X[1] == [5, 2, None, None, 0, 0]
        assert live.obj() == -7
        assert changes == [(1, 3, 2.0)]
        assert loads == [live.formulation]
        again = tmp_path / "again.json"
        live.export_solution(again, n_sol=0)
        assert first.read_bytes() == again.read_bytes()
