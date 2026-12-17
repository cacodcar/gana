"""Numerical coefficient alignment must follow shared index coordinates.

The expected rows are written independently of Gana's expression metadata;
they include the Aayam representative-day counterexample.
"""

import numpy as np
import pytest

from gana import I, P, Prg, V, sigma


def test_representative_day_weights_follow_days_not_arcs():
    """A weight indexed by day applies to each arc's corresponding days."""
    p = Prg()
    p.arc = I("a", "b")
    p.day = I("d1", "d2")
    p.hour = I("h1", "h2")
    p.x = V(p.arc, p.day, p.hour)
    p.w = P(p.day, _=[3.0, 1.0])
    weighted = sigma(p.w * sigma(p.x, p.hour), p.day)
    p.weighted = weighted >= 1
    p.w_full = P(
        p.arc,
        p.day,
        p.hour,
        _=[3.0, 3.0, 1.0, 1.0] * 2,
    )
    p.expanded = sigma(sigma(p.w_full * p.x, p.hour), p.day) >= 1

    expected = np.zeros((2, 8))
    expected[0, :4] = [-3, -3, -1, -1]
    expected[1, 4:] = [-3, -3, -1, -1]
    np.testing.assert_array_equal(p.A[:2], expected)
    np.testing.assert_array_equal(p.A[2:], expected)
    np.testing.assert_array_equal(
        p.A_sparse.toarray(), np.vstack((expected, expected))
    )
    assert p.B == [-1, -1, -1, -1]


def test_reordered_shared_axes_are_matched_by_identity():
    """Equal-length vectors may not share the same flattened coordinate order."""
    p = Prg()
    p.arc = I("a", "b")
    p.day = I("d1", "d2")
    p.x = V(p.arc, p.day)
    p.w = P(p.day, p.arc, _=[3, 5, 7, 11])
    p.bound = p.w * p.x <= 100

    np.testing.assert_array_equal(p.A, np.diag([3, 7, 5, 11]))
    assert p.B == [100] * 4
    # Materialized compatibility rows must reflect the same coefficients.
    assert [row.A[0] for row in p.bound] == [3, 7, 5, 11]


def test_distinct_index_families_preserve_explicit_legacy_expansion():
    """No shared index remains a positional multiscale relationship for now."""
    p = Prg()
    p.fine, p.coarse = I(size=4), I(size=2)
    p.x = V(p.fine)
    p.rate = P(p.coarse, _=[2, 3])
    p.bound = p.rate * p.x <= 10
    np.testing.assert_array_equal(p.A, np.diag([2, 2, 3, 3]))


def test_partially_overlapping_axes_reject_undefined_projection():
    """Sharing day does not justify discarding an unmatched plant axis."""
    p = Prg()
    p.arc = I("a", "b")
    p.day = I("d1", "d2")
    p.plant = I("p1", "p2")
    p.x = V(p.arc, p.day)
    p.rate = P(p.day, p.plant, _=[2, 3, 5, 7])
    with pytest.raises(ValueError, match="Ambiguous parameter index alignment"):
        _ = p.rate * p.x


def test_selected_axis_uses_parent_coordinate_identity():
    """A selection of day retains the weights from the full day family."""
    p = Prg()
    p.day = I("d1", "d2", "d3")
    p.x = V(p.day)
    p.w = P(p.day, _=[3, 5, 7])
    p.bound = p.w * p.x(p.day[1:]) <= 10
    np.testing.assert_array_equal(p.A, [[0, 5, 0], [0, 0, 7]])
    assert [row.A[0] for row in p.bound] == [5, 7]


def test_missing_selected_parameter_coordinate_is_an_error():
    """An omitted day must not acquire an unrelated numeric coefficient."""
    p = Prg()
    p.day = I("d1", "d2", "d3")
    p.x = V(p.day)
    p.w = P(p.day[:2], _=[3, 5])
    with pytest.raises(ValueError, match="required expression index"):
        _ = p.w * p.x
