"""Projection, padding and sparse membership share the native selectors."""

from copy import deepcopy

import numpy as np
import pytest

from gana import I, P, Prg, T, V, _native, sigma
from gana.indexing.coordinates import Positions
from gana.storage.parameters import ParameterValues


def test_short_shift_reads_do_not_expand_the_source():
    """A scalar and a slice need only their own input and output labels."""
    p = Prg()
    p.hour = I(size=100_000)
    h = p.hour.step(np.int64(-1)).step(np.int32(1))
    assert h[-1] is None
    assert h[3] is p.hour[3]
    assert list(h[5:2:-1]) == [p.hour[5], p.hour[4], p.hour[3]]
    assert set(p.hour._.family.cache) == {3, 4, 5}
    with pytest.raises(IndexError):
        _ = h[len(h)]
    assert (p.hour - 10**100)[0] is None


def test_sparse_index_reads_do_not_rebuild_coordinate_tuples(monkeypatch):
    """Only the interior hole removes a row. Padding contributes zero."""
    p = Prg()
    p.hour = I(size=4)
    p.x = V(p.hour)
    subset = p.x(p.hour[::2])
    shifted = subset(p.hour - 1)
    expected = [None, p.x[0], None, p.x[2]]

    def forbidden(*args):
        message = "Scalar lookup rebuilt an explicit coordinate"
        raise AssertionError(message)

    with monkeypatch.context() as guard:
        guard.setattr(Positions, "__getitem__", forbidden)
        assert list(shifted._) == expected
        assert shifted[-1] is expected[-1]
    window = shifted._.selection.member_window
    assert not window.is_missing(0)
    assert window.is_missing(2)
    for view in (shifted, deepcopy(shifted)):
        carry = 2 * view
        assert carry[0].matrix == {}
        assert carry[2] is None
        assert sigma(carry)[0].matrix == {0: 2, 2: 2}


def test_named_sets_retain_members_in_declaration_order(monkeypatch):
    """Every ordered set operation uses the core and preserves identity."""
    p = Prg()
    p.left, p.right = I("b", "a", "c"), I("c", "d", "b")
    calls = []
    native = _native.set_members

    def record(a, b, op):
        calls.append(op)
        return native(a, b, op)

    monkeypatch.setattr(_native, "set_members", record)
    p.common = p.left & p.right
    p.both = p.left | p.right
    p.unique = p.left ^ p.right
    p.only = p.left - p.right
    assert list(p.common) == [p.b, p.c]
    assert list(p.both) == [p.b, p.a, p.c, p.d]
    assert list(p.unique) == [p.a, p.d]
    assert list(p.only) == [p.a]
    assert calls == ["&", "|", "^", "-"]


def test_captured_theta_keeps_coordinates_on_a_parameter_edit(monkeypatch):
    """No parameter list is needed for a registered scale or reciprocal."""
    p = Prg()
    p.i, p.j = I(size=2), I(size=3)
    p.x = V(p.i, p.j)
    p.t = T(p.i, p.j, _=(1, 2))
    p.d = P(p.j, p.i, _=[1, 2, 3, 4, 5, 6], mutable=True)

    def forbidden(*args):
        message = "Native parameters escaped to a Python value list"
        raise AssertionError(message)

    with monkeypatch.context() as guard:
        guard.setattr(ParameterValues, "__iter__", forbidden)
        weighted = p.d * p.t
        divided = p.t / p.d
    p.d._[:] = [7] * 6
    p.a = p.x >= weighted
    p.b = p.x >= divided
    d = np.array([1, 3, 5, 2, 4, 6])
    np.testing.assert_array_equal(
        p.F, -np.vstack((np.diag(d), np.diag(1 / d)))
    )


def test_ambiguous_roles_fail_before_registration():
    """A matching size cannot disambiguate two occurrences of one axis."""
    p = Prg()
    p.i, p.j = I(size=2), I(size=2)
    p.t = T(p.i, p.i, _=(0, 1))
    p.d = P(p.i, p.j, _=[1, 2, 3, 4])
    before = p._numerical_model.generation
    with pytest.raises(ValueError, match="Ambiguous"):
        p.need = p.t * p.d <= 2
    assert p._numerical_model.generation == before
    assert not p.constraint_sets
