"""Summation preserves occurrence order, data types and column ownership."""

import numpy as np
import pytest

from gana import I, P, Prg, T, V, inf, sigma
from gana.backends.native import algebra
from gana.symbolic.errors import SymbolicProgramError


def grid():
    m = Prg()
    m.site = I("north", "south")
    m.h = I(size=3)
    return m


@pytest.mark.parametrize("transpose", [True, False])
def test_parameter_totals_are_detached_and_ordered(transpose):
    m = grid()
    axes = (m.h, m.site) if transpose else (m.site, m.h)
    m.price = P(*axes, _=[2, 3, 5, 7, 11, 13], mutable=True)
    total = sigma(m.price, m.h)
    m.price._[0] = 999
    assert list(total.map) == [(m.north,), (m.south,)]
    assert list(total) == ([18, 23] if transpose else [10, 31])
    assert float(sigma(total)) == 41
    assert m.price[0] == 999
    limit = m.price(*[axis[::-1] for axis in axes])
    assert list(sigma(limit, limit.index[axes.index(m.h)]).map) == [
        (m.south,),
        (m.north,),
    ]


def test_symbolic_totals_replay_selections_and_nested_sums():
    m = grid()
    m.rate = P(m.site, m.h, sym=True)
    m.fee = P(sym=True)
    m.x = V(m.site)
    m.bill = sigma(m.rate + 1, m.h)
    m.cap = m.x <= m.bill
    m.cost = inf(sigma(m.bill * m.x) + sigma(m.bill) + m.fee)
    assert m.bill.sym and list(m.bill) == [None, None]
    assert r"\sum" in m.bill.latex() and m.south.ltx in m.bill[1].latex()
    with pytest.raises(SymbolicProgramError):
        m.opt()
    copy = m.instantiate(rate=[1, 2, 3, 4, 5, 6])
    assert copy.is_symbolic and list(copy.bill) == [9, 18]
    copy.fee.instantiate(_=2)
    assert copy.B == [9, 18] and copy.C == [9, 18]
    assert copy.cost.constant == 29
    assert m.rate.sym and m.bill.sym and not m.n_solutions


@pytest.mark.parametrize("position", [0, 1])
def test_symbolic_repeated_axis_and_sliced_total(position):
    m = grid()
    m.flow = P(m.site, m.site, sym=True)
    with pytest.raises(ValueError, match="exactly one"):
        sigma(m.flow, m.site)
    total = sigma(m.flow, m.site, position=position)
    m.cost = inf(total[0])
    assert r"\sum" in total[0].latex()
    m.flow.instantiate(_=[0, 8, 3, 0])
    assert m.cost.constant == (3 if position == 0 else 8)


@pytest.mark.parametrize("position", [0, 1])
def test_theta_axis_reuses_each_registered_column(position):
    m = grid()
    m.t = T(m.site, m.site, _=(0, 10))
    m.x = V(m.site)
    subtotal = sigma(m.t, m.site, position=position)
    assert not m.t._symbol_storage.states
    m.need = m.x >= subtotal
    expected = (
        [[-1, 0, -1, 0], [0, -1, 0, -1]]
        if position == 0
        else [[-1, -1, 0, 0], [0, 0, -1, -1]]
    )
    np.testing.assert_array_equal(m.F, expected)
    assert m.n_thetas == 4 and m.n_theta_sets == 1
    assert subtotal.rhs_thetas[0] is m.t


@pytest.mark.parametrize("symbolic", [True, False])
def test_empty_parameter_selection_retains_no_groups(symbolic):
    m = grid()
    m.p = P(m.site, m.h, sym=symbolic, _=None if symbolic else 2)
    empty = m.p(m.site, m.h[:0])
    groups = sigma(empty, empty.index[1])
    assert groups.index == (m.site,) and not len(groups)
    total = sigma(empty)
    if symbolic:
        m.cost = inf(total)
        m.p.instantiate(_=2)
        assert m.cost.constant == 0
    else:
        assert float(total) == 0


def test_duplicate_parameter_selection_counts_every_occurrence():
    m = grid()
    m.price = P(m.site, m.h, _=[2, 3, 5, 7, 11, 13])
    h = m.h[:]
    h._ = [m.h[2], m.h[0], m.h[2]]
    selected = m.price(m.site, h)
    assert list(sigma(selected, h)) == [12, 33]
    assert float(sigma(selected)) == 45


def test_numeric_accumulation_preserves_small_terms_and_rejects_overflow():
    values = [1e16, 1.0, -1e16]
    assert float(sigma(P(_=values))) == 1.0
    with pytest.raises((OverflowError, ValueError)):
        sigma(P(_=[1e308, 1e308]))


@pytest.mark.parametrize("legacy", [True, False])
def test_bad_axis_fails_before_registration(legacy):
    m = grid()
    m.other = I(size=3)
    m.p = P(m.site, m.h, _=1)
    m.t = T(m.site, m.h, _=(0, 3))
    m.x = V(m.site, m.h)
    m.k = P(m.h, sym=True)
    token = algebra._LEGACY.set(legacy)
    try:
        for value in (m.p, m.x, m.t, m.x + 1, m.k * m.x):
            with pytest.raises(ValueError):
                sigma(value, position=0)
            with pytest.raises(ValueError):
                sigma(value, m.other)
            with pytest.raises(ValueError):
                sigma(value, m.h, position=0)
    finally:
        algebra._LEGACY.reset(token)
    assert m.n_constraints == m.n_objectives == 0


@pytest.mark.parametrize("value", [1, "price", [1, 2], None])
def test_unsupported_sums_have_one_diagnostic(value):
    with pytest.raises(TypeError, match="sigma"):
        sigma(value)


@pytest.mark.parametrize("legacy", [True, False])
def test_theta_totals_and_boundary_groups(legacy):
    m = grid()
    m.t = T(m.site, m.h, _=(0, 10))
    m.x = V(m.h)
    token = algebra._LEGACY.set(legacy)
    try:
        total = sigma(m.t)
        assert r"\sum" in total.latex()
        assert total.inputs == () and total.mp_inputs == ("t",)
        assert total.eval(mp_values=[1, 2, 3, 4, 5, 6]) == 21
        assert total[0]._theta_terms == [(m.t, k, -1) for k in m.t.map]
        subtotal = sigma(m.t(m.site, m.h + 1), m.site)
        m.need = m.x >= subtotal
        np.testing.assert_array_equal(
            m.F,
            [[0, -1, 0, 0, -1, 0], [0, 0, -1, 0, 0, -1], [0] * 6],
        )
        empty = m.t(m.site, m.h[:0])
        assert len(sigma(empty, m.site)) == 0
        assert sigma(empty).eval() == 0
    finally:
        algebra._LEGACY.reset(token)


def test_symbolic_shift_keeps_the_padded_group_after_binding():
    m = grid()
    m.rate = P(m.site, m.h, sym=True)
    m.totals = sigma(m.rate(m.site, m.h + 1), m.site)
    m.rate.instantiate(_=[1, 2, 3, 4, 5, 6])
    assert list(m.totals) == [7, 9, 0]


@pytest.mark.parametrize("legacy", [False, True])
def test_anonymous_theta_counts_duplicate_slots(legacy):
    m = grid()
    t = T(m.site, m.h, _=(0, 10))
    hours = m.h[:]
    hours._ = [m.h[2], m.h[0], m.h[2]]
    selected = t(m.site, hours)
    token = algebra._LEGACY.set(legacy)
    try:
        total = sigma(selected)
        subtotal = sigma(selected, hours)
        assert total[0]._theta_terms == [
            (t, (s, h), -1) for s in m.site for h in hours
        ]
        for site, row in zip(m.site, subtotal, strict=True):
            assert row._theta_terms == [(t, (site, h), -1) for h in hours]
    finally:
        algebra._LEGACY.reset(token)


def test_empty_compatibility_decisions_have_no_partial_groups():
    m = grid()
    m.x = V(m.site, m.h)
    empty = m.x(m.site, m.h[:0])
    token = algebra._LEGACY.set(True)
    try:
        for n, axis in enumerate(empty.index):
            subtotal = sigma(empty, axis)
            assert len(subtotal) == 0
            assert subtotal._row_layout == ((empty.index[1 - n],), ())
        m.need = sigma(empty) >= 1
        assert m.A == [[0] * 6] and m.B == [-1]
    finally:
        algebra._LEGACY.reset(token)


@pytest.mark.parametrize("legacy", [False, True])
def test_sparse_variable_skips_absent_group_in_retained_order(legacy):
    m = grid()
    x = V(m.site, m.h)
    for pair in [(0, 0), (0, 1), (1, 1), (1, 2)]:
        del x.map[m.site[pair[0]], m.h[pair[1]]]
    m.x = x
    token = algebra._LEGACY.set(legacy)
    try:
        m.limits = sigma(m.x, m.site) <= 1
        np.testing.assert_array_equal(m.A, [[0, 1], [1, 0]])
    finally:
        algebra._LEGACY.reset(token)


@pytest.mark.parametrize("legacy", [False, True])
def test_site_terms_align_before_hourly_reduction(legacy):
    m = grid()
    m.x = V(m.h, m.site)
    m.rate = P(m.site, _=[2, 5])
    m.t = T(m.site, _=(0, 10))
    token = algebra._LEGACY.set(legacy)
    try:
        terms = m.x - m.rate
        assert list(terms.B) == [2, 5, 2, 5, 2, 5]
        m.inside = sigma(terms, m.h) <= 0
        m.outside = sigma(m.x, m.h) - m.rate <= 0
        m.limit = sigma(m.x + m.t, m.h) <= 1
        assert m.B == [6, 15, 2, 5, 1, 1]
        np.testing.assert_array_equal(m.F[-2:], [[-3, 0], [0, -3]])
    finally:
        algebra._LEGACY.reset(token)
