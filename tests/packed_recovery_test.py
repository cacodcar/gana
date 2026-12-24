"""Check when packed reductions must preserve the original decisions."""

from unittest.mock import patch

import pytest

from gana import I, Prg, V, inf, sigma


def test_reconstruction_keeps_gaps_and_resolves_a_later_source():
    """Keep both independent decisions around a copy and a fixed block."""
    m = Prg()
    m.i = I(size=2100)
    m.a, m.b, m.c, m.d = (V(m.i) for _ in range(4))
    m.link = m.b == m.d
    m.fixed = m.c == 7
    m.limit = m.a <= 4
    m.bound = m.d <= 3
    m.cost = inf(sigma(m.a) + sigma(m.d))
    r = m.crumple(aggressive=True)
    report = r.crumple_report
    removed = report.substitutions
    assert list(removed) == list(range(2100, 6300))
    assert removed[4199] == (0, {8399: 1})
    assert removed[4200] == (7, {})
    for retained in (2099, 6300):
        with pytest.raises(KeyError):
            _ = removed[retained]
    values = [1] * 2100 + [3] * 2100
    expected = [1] * 2100 + [3] * 2100 + [7] * 2100 + [3] * 2100
    assert report.restore(values) == expected
    with pytest.raises(ValueError, match="length mismatch"):
        removed.restore(values[:-1], report.columns_before)


def test_copy_requires_matching_coordinates_domains_and_usage():
    """Keep an offset, a tighter copy and a link with two active endpoints."""
    m = Prg()
    m.i = I(size=2100)
    m.x, m.tight, m.shifted, m.used = (V(m.i) for _ in range(4))
    m.link = m.tight == m.x
    m.cap = m.tight <= 2
    m.shift = m.shifted == m.x + 1
    m.equality = m.used == m.x
    m.cost = inf(sigma(m.x) + sigma(m.used))
    r = m.crumple(aggressive=True)
    assert not r.crumple_report.substitutions
    assert r.n_constraints == 6300
    assert r.effective_bounds.upper[2100] == 2
    assert r.link[0].P == [2100, 0]
    assert r.shift[0].B == 1
    assert r.equality[0].P == [6300, 0]


def test_fixed_source_does_not_become_a_dangling_copy():
    m = Prg()
    m.i = I(size=4100)
    m.x, m.y = V(m.i), V(m.i)
    m.fixed = m.x == 0
    m.link = m.y == m.x
    r = m.crumple(aggressive=True)
    assert r.n_variables == r.n_constraints == 4100
    assert r.link[0].matrix == {0: 1}
    assert r.crumple_report.restore([0] * 4100) == [0] * 8200


def test_interleaved_growth_keeps_original_column_numbers():
    m = Prg()
    m.i, m.j = I("east", "west"), I("north", "south")
    m.x, m.y = V(m.i, mutable=True), V(m.i)
    m.x |= V(m.j)
    m.k = I(size=8193)
    m.fixed = V(m.k)
    m.lock = m.fixed == 0
    r = m.crumple(aggressive=True)
    assert not r.crumple_report.substitutions
    assert [v.n for v in r.x] == [0, 1, 4, 5]
    assert [v.n for v in r.y] == [2, 3]
    assert r.effective_bounds.upper[6] == 0


def test_scan_overflow_falls_back_to_authoritative_sparse_rows():
    """If direct scanning cannot represent an operand, retry compilation."""
    m = Prg()
    m.i = I(size=4100)
    m.x = V(m.i, itg=True)
    m.low = m.x >= 1.2
    m.high = m.x <= 3.5
    with patch("gana.reduction.analysis.numerical_model") as model:
        model.return_value.scan.side_effect = OverflowError
        r = m.crumple(aggressive=True)
    model.assert_called_once_with(m)
    model.return_value.scan.assert_called_once_with()
    assert r.n_constraints == 0
    assert list(r.effective_bounds.lower) == [2] * 4100
    assert list(r.effective_bounds.upper) == [3] * 4100


def test_scalar_objective_keeps_its_column_after_a_fixed_family():
    """A scalar objective may lack the owner map needed for renumbering."""
    m = Prg()
    m.i = I(size=8193)
    m.fixed, m.cost = V(m.i), V()
    m.lock = m.fixed == 0
    m.total = inf(m.cost)
    r = m.crumple(aggressive=True)
    assert r.n_constraints == 0
    assert r.n_variables == 8194
    assert r.active_objective.matrix == {8193: 1}
    assert r.effective_bounds.upper[8192] == 0
    assert r.crumple_report.restore([0] * 8193 + [6])[-1] == 6
