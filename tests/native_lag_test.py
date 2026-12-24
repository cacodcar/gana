"""Stock uses the source hour. Data uses the output hour."""

from copy import deepcopy

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.backends.native.algebra import NativeRows


@pytest.mark.parametrize("step", [-5, -2, -1, 1, 2, 5])
def test_shifted_inventory_preserves_output_hours_and_rows(step):
    """Every site keeps its own boundary even when two hours are padded."""
    p = Prg()
    p.site, p.hour = I("a", "b"), I(size=4)
    p.stock = V(p.site, p.hour)
    p.rate = P(p.hour, _=[2, 3, 5, 7])
    previous = p.stock(p.site, p.hour + step)
    change = p.stock - p.rate * previous
    totals = sigma(change, p.site)
    assert isinstance(change, NativeRows)
    assert isinstance(totals, NativeRows)
    assert not p.stock._symbol_storage.states
    p.balance = change == list(range(8))
    p.limit = totals <= 12
    reference = np.eye(4) - np.diag([2, 3, 5, 7]) @ np.eye(4, k=step)
    rows = np.kron(np.eye(2), reference)
    expected = np.vstack((rows[:4] + rows[4:], rows))
    np.testing.assert_array_equal(p.A_sparse.toarray(), expected)
    assert p.B == [12, 12, 12, 12, *range(8)]
    assert p.eqcons(n=True) == list(range(8))
    for position, row in enumerate(change):
        assert row.matrix == {
            i: value for i, value in enumerate(rows[position]) if value
        }


def test_two_padded_axes_have_independent_boundaries():
    """A lookup can fall outside either axis or both at once."""
    p = Prg()
    p.day, p.hour = I(size=2), I(size=3)
    p.x = V(p.day, p.hour)
    change = p.x - p.x(p.day - 1, p.hour + 1)
    assert isinstance(change, NativeRows)
    p.balance = change == 0
    rows = np.eye(6)
    rows[3, 1] = rows[4, 2] = -1
    np.testing.assert_array_equal(p.A_sparse.toarray(), rows)


def test_copied_lag_uses_frozen_membership_after_local_changes():
    """Local edits leave earlier expressions unchanged."""
    p = Prg()
    p.hour = I(size=4)
    p.stock = V(p.hour)
    previous = p.stock(p.hour - 2)
    carry = 2 * previous
    assert isinstance(carry, NativeRows)
    previous._[2] = p.stock[3]
    assert previous[2] is p.stock[3]
    assert carry[1].matrix == {}
    assert carry[2].matrix == {0: 2}
    saved = deepcopy(carry)
    with pytest.raises(TypeError):
        carry[2].A[0] = 7
    p.carry = carry
    p.carry |= 7 * p.stock(p.hour - 2)
    carry = p.carry
    assert saved[2].matrix == {0: 2}
    assert carry[2].A == [7]


def test_double_negation_can_be_summed_after_padding():
    """Repeated boundary keys must not collapse the first two output slots."""
    p = Prg()
    p.site, p.hour = I(size=2), I(size=4)
    p.stock = V(p.site, p.hour)
    negative = -p.stock(p.site, p.hour - 2)
    restored = -negative
    daily = sigma(restored, p.site)
    assert isinstance(daily, NativeRows)
    assert daily.P == [[], [], [0, 4], [1, 5]]
    p.cost = inf(sigma(restored))
    assert p.C == [1, 1, 0, 0, 1, 1, 0, 0]
    assert p.cost.constant == 0


def test_lag_of_appended_site_uses_global_columns():
    """Another owner occupies columns three to five before stock grows."""
    p = Prg()
    p.site, p.hour = I("old"), I(size=3)
    p.stock = V(p.site, p.hour, mutable=True)
    p.flow = V(p.hour)
    p.more = I("new")
    p.stock |= V(p.more, p.hour)
    carry = 2 * p.stock(p.more, p.hour - 1)
    assert isinstance(carry, NativeRows)
    assert carry.P == [[], [6], [7]]


def test_missing_interior_hour_is_not_a_boundary_zero():
    """A sparse hole stays absent even when its neighbor is padded."""
    p = Prg()
    p.hour = I(size=4)
    p.stock = V(p.hour)
    selected = p.stock(p.hour[::2])
    carry = 2 * selected(p.hour - 1)
    assert carry[0].matrix == {}
    assert carry[2] is None
    assert sigma(carry)[0].matrix == {0: 2, 2: 2}
