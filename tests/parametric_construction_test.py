"""Compile decision and interval columns together, in constraint order."""

from types import SimpleNamespace

import numpy as np
import pytest

from gana import I, Prg, T, V, inf, sigma
from gana.backends.native import constraints


def model():
    """Both spaces start at zero. The anonymous parameter registers last."""
    p = Prg()
    p.hour = I(size=3)
    p.x = V(p.hour)
    p.t = T(p.hour, _=[(-2, 2), (1, 1), (2, 5)])
    extra = T(p.hour, _=(-3, 4))
    p.balance = sigma(p.x - p.t) == 5
    p.cap = 2 * (p.x - extra) + p.t - p.x <= 7
    p.cost = inf(sigma(p.x) + 9)
    return p


def test_paired_matrices_preserve_late_columns_and_equality_order():
    p = model()
    A, b, F, equality = constraints.parametric_rows(p)
    np.testing.assert_array_equal(A, np.vstack((np.eye(3), [1, 1, 1])))
    np.testing.assert_array_equal(b, [7, 7, 7, 5])
    expected = np.hstack((-np.eye(3), 2 * np.eye(3)))
    expected = np.vstack((expected, [1, 1, 1, 0, 0, 0]))
    np.testing.assert_array_equal(F, expected)
    assert equality == [False, False, False, True]
    assert not p.x._symbol_storage.states
    assert not p.t._symbol_storage.states
    assert p.CrB[:6] == [2, 2, 1, -1, 5, -2]
    A[0][0] = F[0][0] = b[0] = 42
    assert constraints.parametric_rows(p) == (p.A, p.B, p.F, equality)


def test_solver_receives_one_projection_without_scalar_replay(monkeypatch):
    p = model()

    def unexpected(*_args, **_kwargs):
        pytest.fail("The solver rebuilt an individual matrix or row")

    monkeypatch.setattr(Prg, "cons", unexpected)
    for name in ("A", "B", "F"):
        monkeypatch.setattr(Prg, name, property(unexpected))
    # PPOPT normalizes and reorders these rows after the adapter call.
    monkeypatch.setattr("gana.block.program.MPLP_Program", SimpleNamespace)
    result = p.ppopt()
    np.testing.assert_array_equal(result.A[-3:], -np.eye(3))
    np.testing.assert_array_equal(result.F[-3:], np.zeros((3, 6)))
    np.testing.assert_array_equal(result.b.ravel(), [7, 7, 7, 5, 0, 0, 0])
    assert result.equality_indices == [3]
    assert result.c_c.item() == 9


def test_edits_take_precedence_after_projection():
    p = model()
    baseline = constraints.parametric_rows(p)
    h = p.hour[0]
    p.cap |= 13 * p.x(h) - 2 * p.theta_sets[1](h) + p.t(h) - p.x(h) <= 7
    updated = constraints.parametric_rows(p)
    assert baseline[0][0][0] == 1
    assert updated[0][0][0] == 12
    assert updated == (p.A, p.B, p.F, baseline[3])
