"""Verify derived views and transfer against independent declaration rows."""

from copy import deepcopy
from dataclasses import replace
from math import inf, nextafter
from types import SimpleNamespace

import pytest

from gana import I, Prg, T, V
from gana import inf as minimize
from gana.backends._highs_sparse import check_transfer
from gana.backends.native.constraints import NativeConstraint
from gana.backends.native.export import arrays
from gana.reduction import exact
from gana.reduction.bounds import Bounds

from .exact_inputs import integer
from .objective_copy_test import roundtrip


def _forbid(*_args):
    pytest.fail("Export enumerated scalar Python declarations")


def test_derived_rows_use_all_declarations_without_scalar_replay(monkeypatch):
    m = Prg()
    m.h = I(size=2)
    m.x, m.y = V(m.h), V(nn=False)
    m.eq = m.x - m.x + m.y == 3
    m.cap = 4 * m.x - m.x <= 9
    m.floor = m.x >= 0
    assert m.B == [9, 9, 3, 3, 0, 0]
    assert len(m._native_export().rows) == 4
    with monkeypatch.context() as guard:
        guard.setattr(NativeConstraint, "__iter__", _forbid)
        guard.setattr(type(m.variables), "__iter__", _forbid)
        g = [[3, 0, 0], [0, 3, 0]]
        nn = [[-1, 0, 0], [0, -1, 0]]
        h = [[0, 0, 1], [0, 0, 1]]
        assert m.G == g
        assert m.H == h
        assert m.NN == nn
        assert m.B_with_NN == [9, 9, 3, 3, 0, 0, 0, 0]
        assert m.A_with_NN == g + h + nn + nn
        m.G[0][0] = -9
        assert m.A == g + h + nn
    assert m.eq[0].matrix[2] == 1
    assert m.G == g and m.H == h


def test_wide_derived_rows_reuse_exact_axes_until_an_edit(monkeypatch):
    n = 2**150
    m = Prg()
    m.x, m.y = V(), V()
    m.a = integer(n + 3) * m.x - integer(n) * m.x <= 7
    m.b = integer(n + 1) * m.y == 5
    assert m.A == [[3, 0], [0, n + 1]]
    with monkeypatch.context() as guard:
        guard.setattr(Prg, "cons", _forbid)
        assert m.G == [[3, 0]]
        assert m.H == [[0, n + 1]]
        assert m.B == [7, 5]
        m.A_sparse.data[:] = 0
        assert m.A[1][1] == n + 1
    old = roundtrip(m, "pickle")
    m.a |= integer(n + 5) * m.x <= 11
    assert m.G == [[n + 5, 0]] and m.B == [11, 5]
    assert old.G == [[3, 0]]


def test_detached_export_reorders_every_row_and_intersects_binary_bounds():
    m = Prg()
    m.x, m.y, m.z = V(itg=True, nn=False), V(bnr=True), V()
    m.a = 2 * m.x + m.z <= 5
    m.b = m.y == 1
    m.goal = minimize(m.z - 2 * m.x + 9)
    original = m._native_export()
    bounds = Bounds([-3.0, -2.0, -4.0], [6.0, 4.0, 5.0])
    custom = replace(
        original, compiled=None, rows=[1, 0], senses="=<", bounds=bounds
    )
    data = arrays(custom)
    assert list(data["columns"]) == [1, 2, 0]
    assert list(data["row_upper"]) == [1, 5]
    assert list(data["row_lower"]) == [1, -inf]
    assert list(data["lower"]) == [0, 0, -3]
    assert list(data["upper"]) == [1, 5, 6]
    assert list(data["integer"]) == [1, 0, 1]
    assert list(data["start"]) == [0, 1, 3]
    assert list(data["index"]) == [0, 2, 1]
    assert list(data["value"]) == [1, 2, 1]
    assert list(data["cost"]) == [0, 1, -2]
    assert data["offset"] == 9
    data["value"][:] = 0
    assert list(arrays(original)["value"]) == [2, 1, 1]


def test_recovery_rejects_an_edited_inverse_even_with_matching_dimensions():
    m = Prg()
    m.x, m.y = V(nn=False), V(nn=False)
    m.link = m.x + m.y == 8
    m.goal = minimize(m.y)
    child = m.crumple()
    assert child.n_variables == 1
    intact = deepcopy(child)
    reloaded = roundtrip(child, "pickle")
    assert sum(reloaded.crumple_report.restore([3])) == 8
    rules = child.crumple_report.substitutions
    key = next(iter(rules))
    offset, terms = rules[key]
    rules[key] = offset + 1, terms
    with pytest.raises(ValueError, match="changed"):
        child.recover([3])
    assert sum(intact.crumple_report.restore([3])) == 8


def test_callback_edit_cannot_publish_a_mixed_reduction(monkeypatch):

    m = Prg()
    m.x, m.y, m.z = V(nn=False), V(nn=False), V(nn=False)
    m.a = m.x + m.z <= 1
    m.b = m.y - m.z <= 2
    m.c = m.x + m.y <= 3

    def proposal(*_args, **_kwargs):
        m.c |= m.x + m.y <= 4
        return SimpleNamespace(success=False, message="no certificate")

    monkeypatch.setattr(exact, "linprog", proposal)
    with pytest.raises(ValueError, match="changed during reduction"):
        m.crumple()
    assert m.B == [1, 2, 4]


def test_detached_mps_keeps_exact_values_and_validates_csr_offsets():
    m = Prg()
    m.x, m.y = V(), V()
    m.a = m.x + m.y <= 1
    m.b = m.x <= 5
    wide = 2**160 + 1
    custom = replace(m._native_export(), data=[wide, 3, -wide], rows=[1, 0])
    assert custom._columns() == [[(1, -wide), (0, wide)], [(0, 3)]]
    for malformed in ([0, 4, 3], [1, 2, 3], [0, 3]):
        with pytest.raises(ValueError):
            arrays(replace(custom, indptr=malformed))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_transfer_rejects_both_cutoffs_and_preserves_infinite_bounds(sign):
    options = (1e-8, 1e12, 1e15, 1e16)
    small, large, cost, bound = options
    valid = [sign * nextafter(small, inf), 0, sign * nextafter(large, 0)]
    assert check_transfer(options, [[-inf, inf]], [0], valid) == 2
    for value in (small, nextafter(small, 0), large, nextafter(large, inf)):
        with pytest.raises(ValueError, match="matrix"):
            check_transfer(options, [], [], [sign * value])
    with pytest.raises(ValueError, match="cost"):
        check_transfer(options, [], [sign * cost], [])
    with pytest.raises(ValueError, match="bound"):
        check_transfer(options, [[sign * bound]], [], [])


@pytest.mark.parametrize("aggressive", [False, True])
def test_exact_rebuild_keeps_wide_decisions_costs_and_theta(
    aggressive, monkeypatch
):
    n = 2**150
    p = Prg()
    p.x = V()
    p.theta = T(_=(-1, 1))
    p.cap = integer(n + 3) * p.x <= 2 * p.theta + 7
    p.cost = minimize(integer(n + 5) * p.x + 9)
    assert p.A == [[n + 3]]
    with monkeypatch.context() as guard:
        guard.setattr(Prg, "cons", _forbid)
        assert p.F == [[2]]
    child = p.crumple(aggressive=aggressive)
    assert child.A == [[n + 3]] and child.B == [7]
    assert child.F == [[2]] and child.C == [n + 5]
    assert child.active_objective.constant == 9
    assert child.crumple_report.restore([0]) == [0]
    assert child.cap[0].matrix == {0: n + 3}
