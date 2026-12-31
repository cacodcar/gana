"""A periodic selection changes source positions, never output labels."""

from copy import deepcopy

import numpy as np
import pytest
from highspy import HighsModelStatus
from scipy.sparse import diags

from gana import I, P, Prg, T, V, inf, sigma
from gana.backends.highs import prepare_solve

from .contracts.lag_alignment_test import carry, inventory, transferred
from .objective_copy_test import roundtrip


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("inspect", [False, True])
def test_balance_keeps_shared_production_at_the_current_hour(named, inspect):
    """Check individual rows before aggregation can hide a site swap."""
    p = inventory(None, [1, 0, 0, 0, 0, 1], named=named)
    axis = p.hour.step(-1, cyclic=True)
    if inspect:
        assert list(axis) == [p.hour[2], p.hour[0], p.hour[1]]
    previous = p.stock(p.site, axis)
    available = previous + p.made
    p.balance = p.stock == available - p.demand
    p.cost = inf(sigma(p.stock))
    expected = [
        {0: 1, 2: -1, 6: -1},
        {1: 1, 0: -1, 7: -1},
        {2: 1, 1: -1, 8: -1},
        {3: 1, 5: -1, 6: -1},
        {4: 1, 3: -1, 7: -1},
        {5: 1, 4: -1, 8: -1},
    ]
    rhs = [-1, 0, 0, 0, 0, -1]
    dense = [[row.get(j, 0) for j in range(9)] for row in expected]
    assert p.A[-6:] == dense
    assert p.B[-6:] == rhs
    np.testing.assert_array_equal(p.A_sparse.toarray()[-6:], dense)
    assert list(transferred(p)) == list(zip(expected, rhs, strict=True))
    manual = carry(p, True) + p.made
    for expr in (available, p.made + previous, manual):
        assert [r.matrix for r in sigma(expr, p.site)] == [
            {2: 1, 5: 1, 6: 2},
            {0: 1, 3: 1, 7: 2},
            {1: 1, 4: 1, 8: 2},
        ]


@pytest.mark.parametrize(
    ("made", "demand", "stock"),
    [
        ([0, 0, 1], [1, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 1]),
        ([0, 1, 0], [1, 0, 0, 0, 0, 1], [0, 1, 1, 0, 1, 0]),
        ([0, 1, 0], [0, 0, 0, 2, 0, 0], None),
    ],
)
@pytest.mark.parametrize("cyclic", [True, False])
def test_periodic_stock_never_crosses_sites(made, demand, stock, cyclic):
    """One incorrect global cycle would give objectives 2, 6 and 7."""
    p = inventory(made, demand)
    previous = p.stock(p.site, p.hour.step(-1, cyclic=cyclic))
    p.balance = p.stock == previous + p.made - p.demand
    p.cost = inf(sigma(p.stock))
    if not cyclic or stock is None:
        model, _, _ = prepare_solve(p, mps=False)
        model.run()
        assert model.getModelStatus() == HighsModelStatus.kInfeasible
        return
    p.opt(using="highs")
    assert p.obj() == sum(stock)
    assert p.stock.output(aslist=True) == stock
    assert p.diagnostics().max_row_violation == 0


@pytest.mark.parametrize(
    "step", [-(10**100), 10**100, -6, 3, np.int64(-1), np.uint64(2**64 - 1)]
)
def test_signed_displacement_and_lazy_reads(step):
    p = Prg()
    p.h = I(size=3)
    p.x = V(p.h)
    shifted = p.h.step(step, cyclic=True)
    view = 2 * p.x(shifted)
    assert not p.h._.family.cache
    first = int(step) % 3
    assert shifted[0] is p.h[first]
    assert set(p.h._.family.cache) == {first}
    order = [(i + int(step)) % 3 for i in range(3)]
    assert [r.matrix for r in view] == [{j: 2} for j in order]
    assert list(view.one.map) == [(p.h[j],) for j in order]
    assert list(shifted) == [p.h[j] for j in order]


def test_slices_and_composition_preserve_intermediate_gaps():
    p = Prg()
    p.h = I(size=3)
    p.x = V(p.h)
    lag = p.h.step(-1, cyclic=True)
    assert list(p.h.step(-1)) == [None, p.h[0], p.h[1]]
    assert list(lag[:2]) == [p.h[2], p.h[0]]
    assert list(p.h[:2].step(-1, cyclic=True)) == [p.h[1], p.h[0]]
    assert list(p.h[::-1].step(1, cyclic=True)) == [p.h[1], p.h[0], p.h[2]]
    assert list(p.h[:0].step(-1, cyclic=True)) == []
    assert list(p.h[:1].step(77, cyclic=True)) == [p.h[0]]
    for axis, expected in [
        ((p.h - 1).step(1, cyclic=True), [0, 1, None]),
        (p.h.step(1, cyclic=True) - 1, [None, 1, 2]),
    ]:
        expr = p.x(axis) * 3
        assert [r.matrix for r in expr] == [
            {} if i is None else {i: 3} for i in expected
        ]
        assert list(axis) == [None if i is None else p.h[i] for i in expected]
    with pytest.raises(ValueError, match="not ordered"):
        I("one", "two").step(-1, cyclic=True)


def test_shifted_weights_survive_copy_and_inspection():
    p = Prg()
    p.h = I(size=3)
    p.x = V(p.h)
    p.weight = P(p.h, _=[2, 3, 5])
    p.t = T(p.h, _=(1, 2))
    axis = p.h.step(-1, cyclic=True)
    for model, shifted in (
        (p, axis),
        deepcopy((p, axis)),
        roundtrip((p, axis), "pickle"),
    ):
        assert list(model.weight(shifted)) == [5, 2, 3]
        assert list(model.t(shifted)) == [model.t[i] for i in (2, 0, 1)]
        previous = model.x(shifted)
        assert [r.matrix for r in model.weight * previous] == [
            {2: 2},
            {0: 3},
            {1: 5},
        ]


def test_100000_hour_cycle_keeps_the_corner_without_member_expansion():
    size = 100_000
    p = Prg()
    p.hour = I(size=size)
    p.stock = V(p.hour)
    previous = p.stock(p.hour.step(-1, cyclic=True))
    p.balance = p.stock - 0.9 * previous == 0
    expected = diags([1, -0.9, -0.9], [0, -1, size - 1], shape=(size, size))
    assert (p.A_sparse != expected).nnz == 0
    np.testing.assert_array_equal(p.B, np.zeros(size))
    assert not p.hour._.family.cache
    assert not p.stock._symbol_storage.states


@pytest.mark.parametrize("simplify", [False, True])
def test_expression_selection_separates_input_and_output_hours(simplify):
    p = Prg()
    p.site, p.h = I(size=2), I(size=3)
    p.x = V(p.site, p.h)
    p.w = P(p.h, _=[2, 3, 5])
    lag = p.h.step(-1, cyclic=True)
    expression = 2 * p.x
    if simplify:
        expression = expression.simplify()
    previous = expression(p.site, lag)
    for weighted in (p.w * previous, previous * p.w):
        assert [r.matrix for r in weighted] == [
            {2: 4},
            {0: 6},
            {1: 10},
            {5: 4},
            {3: 6},
            {4: 10},
        ]
    assert [r.matrix for r in previous(p.site, p.h[:1])] == [{2: 2}, {5: 2}]
    assert [r.matrix for r in sigma(previous, p.site)] == [
        {2: 2, 5: 2},
        {0: 2, 3: 2},
        {1: 2, 4: 2},
    ]


def test_shifted_parameters_broadcast_by_output_coordinates():
    p = Prg()
    p.site, p.h = I(size=2), I(size=3)
    p.x = V(p.site, p.h)
    p.w = P(p.h, _=[2, 3, 5])
    previous = p.w(p.h.step(-1, cyclic=True))
    for weighted in (previous * p.x, p.x * previous):
        assert [r.matrix for r in weighted] == [
            {0: 5},
            {1: 2},
            {2: 3},
            {3: 5},
            {4: 2},
            {5: 3},
        ]
    assert [r.matrix for r in sigma(previous * p.x, p.site)] == [
        {0: 5, 3: 5},
        {1: 2, 4: 2},
        {2: 3, 5: 3},
    ]


def test_missing_coordinate_is_not_a_new_period():
    p = Prg()
    p.h = I(size=3)
    p.x = V(p.h)
    sparse = p.x(p.h[::2])
    view = sparse(p.h.step(-1, cyclic=True))
    assert [r.matrix if r is not None else None for r in 2 * view] == [
        {2: 2},
        {0: 2},
        None,
    ]


def test_two_cycles_preserve_interleaved_columns_and_repeated_slots():
    p = Prg()
    p.site, p.h = I(size=2), I(size=3)
    p.x = V(p.site, p.h, mutable=True)
    lag = p.h.step(-1, cyclic=True)
    other = p.site.step(1, cyclic=True)
    saved = 3 * p.x(other, lag)
    p.y = V(p.h)
    p.extra = I("new")
    p.x |= V(p.extra, p.h)
    p.limit = saved <= 7
    np.testing.assert_array_equal(
        p.A_sparse.toarray(), 3 * np.eye(12)[[5, 3, 4, 2, 0, 1]]
    )
    assert [r.matrix for r in 2 * p.x(p.extra, lag)] == [
        {11: 2},
        {9: 2},
        {10: 2},
    ]
    repeated = p.h[:]
    repeated._ = [p.h[1], p.h[1], p.h[2]]
    shifted = repeated.step(1, cyclic=True)
    assert list(shifted) == [p.h[1], p.h[2], p.h[1]]
    assert [r.matrix for r in 2 * p.y(shifted)] == [{7: 2}, {8: 2}, {7: 2}]


def test_displacement_beyond_the_decimal_display_limit():
    p = Prg()
    p.h = I(size=3)
    assert list(p.h.step(10**5000, cyclic=True)) == [p.h[1], p.h[2], p.h[0]]
    assert list(p.h.step(-(10**5000))) == [None, None, None]
