"""Independent row and solution checks for padded, shifted selections."""

from copy import deepcopy

import pytest

from gana import I, P, Prg, V, sigma, sup
from gana.backends.native.algebra import _LEGACY, NativeRows, _make, _reduce


@pytest.mark.parametrize("size", [1, 2, 4])
def test_shift_length_and_direction(size):
    """A shift changes source members without resizing its output domain."""
    p = Prg()
    p.day = I(size=size)
    for step in (0, 1, -1, size, -size, size + 1, -size - 1):
        expected = [
            p.day[t + step] if 0 <= t + step < size else None
            for t in range(size)
        ]
        assert list(p.day + step) == expected
        assert list(p.day - (-step)) == expected


def test_scalar_member_and_singleton_slice_are_distinct():
    """Scalar subtraction keeps its sentinel. A slice retains its axis."""
    p = Prg()
    p.day = I(size=4)
    p.stock = V(p.day)
    assert p.day[1] - 1 is None
    assert p.stock(p.day[1])[0] is p.stock[1]
    assert list(p.day[1:2] - 1) == [None]
    assert list(p.day[1:2] - 0) == [p.day[1]]


def stock_model():
    """Column 4*s + t represents site s on day t."""
    p = Prg()
    p.site, p.day = I("east", "west"), I(size=4)
    p.stock = V(p.site, p.day)
    return p


def daily_columns(step):
    """Read the neighboring day independently within each four-day block."""
    return [
        [t + step, 4 + t + step] if 0 <= t + step < 4 else [] for t in range(4)
    ]


def check_sparse(program, columns, weight, bounds):
    """Check column membership and every nonzero in the registered rows."""
    matrix = program.A_sparse.tocsr()
    assert matrix.shape == (len(columns), 8)
    assert program.B == pytest.approx(bounds, rel=0, abs=1e-10)
    for n, expected in enumerate(columns):
        start, stop = matrix.indptr[n], matrix.indptr[n + 1]
        assert matrix.indices[start:stop].tolist() == expected
        assert matrix.data[start:stop] == pytest.approx(
            [weight] * len(expected), rel=0, abs=1e-10
        )


@pytest.mark.parametrize("step", [0, -1, 1, -2, 2, -4, 4, -5, 5])
def test_shifted_sparse_rows_and_both_reduction_orders(step):
    """A day survives the site sum even when both sites are padded."""
    p = stock_model()
    shifted = p.day + step
    carry = 0.9 * p.stock(p.site, shifted)
    daily = sigma(carry, p.site)
    p.limit = daily <= 9
    columns = daily_columns(step)
    check_sparse(p, columns, 0.9, [9] * 4)
    assert daily.P == columns
    totals = sigma(carry, shifted)
    by_site = [[row[s] for row in columns if row] for s in range(2)]
    assert totals.P == by_site
    expected = {n: 0.9 for row in columns for n in row}
    assert sigma(daily, p.day)[0].matrix == expected
    assert sigma(totals, p.site)[0].matrix == expected


@pytest.mark.parametrize("step", [-2, 2])
def test_sum_before_scaling(step):
    """Bringing a scalar factor outside a shifted sum preserves the rows."""
    p = stock_model()
    p.limit = 0.9 * sigma(p.stock(p.site, p.day + step), p.site) <= 9
    check_sparse(p, daily_columns(step), 0.9, [9] * 4)


@pytest.mark.parametrize("receipts_first", [False, True])
@pytest.mark.parametrize("step", [-2, -1, 1, 2])
def test_receipts_follow_the_output_day(step, receipts_first):
    """Receipts contribute even on days whose neighbors are out of range."""
    p = stock_model()
    p.receipts = P(p.site, p.day, _=list(range(1, 9)))
    neighbor = p.stock(p.site, p.day + step)
    if receipts_first:
        supply, weight = p.receipts - 0.5 * neighbor, -0.5
    else:
        supply, weight = neighbor + p.receipts, 1
    daily = sigma(supply, p.site)
    p.limit = daily <= 20
    check_sparse(p, daily_columns(step), weight, [14, 12, 10, 8])
    assert sigma(daily, p.day)[0].B == -36
    assert sigma(sigma(supply, p.day), p.site)[0].B == -36


def test_gaps_with_repeated_sites_and_partial_membership():
    """Padded zeros, missing interior rows and repeated terms stay distinct."""
    p = stock_model()
    selected = p.stock(p.site, p.day[::2])
    sites = p.site[:]
    sites._ = [p.east, p.east, p.west]
    carry = 0.5 * selected(sites, p.day - 1)
    assert carry[0].variables == []
    assert carry[2] is None
    assert carry[3].variables[0] is p.stock[2]
    assert sigma(carry, p.day).P == [[0, 2, 0, 2], [4, 6]]
    assert sigma(carry)[0].matrix == {0: 1, 2: 1, 4: 0.5, 6: 0.5}


@pytest.mark.parametrize("difference", [-1, 1])
def test_mismatched_row_and_coordinate_counts(difference):
    """Neither sparse nor compatibility grouping may truncate a layout."""
    p = stock_model()
    source = 2 * p.stock
    count = len(source) + difference
    layout = (p.site, p.day), ((p.east, p.day[0]),) * count
    holder = _make(source._native_batch, (), (), layout)
    with pytest.raises(ValueError, match="coordinate"):
        _reduce(holder, p.site, None)
    legacy = source._materialize()
    legacy._row_layout = layout
    with pytest.raises(ValueError, match="coordinate"):
        sigma(legacy, p.site)


@pytest.mark.parametrize("solver", ["highs", "gurobi"])
@pytest.mark.parametrize(
    "step, maximum", [(-2, 100), (-1, 70), (1, 70), (2, 100)]
)
def test_stock_solution_satisfies_original_limits(
    tmp_path, monkeypatch, solver, step, maximum
):
    """Check the true objective and each original constraint after a solve."""
    monkeypatch.chdir(tmp_path)
    p = stock_model()
    p.cap = p.stock <= 20
    p.limit = sigma(0.9 * p.stock(p.site, p.day + step), p.site) <= 9
    p.total = sup(sigma(p.stock))
    p.opt(using=solver)
    stock = [v.X[0] for v in p.stock]
    assert all(0 <= value <= 20 for value in stock)
    assert sum(stock) == pytest.approx(maximum, rel=0, abs=1e-10)
    assert -p.obj() == pytest.approx(maximum, rel=0, abs=1e-10)
    for columns in daily_columns(step):
        assert 0.9 * sum(stock[n] for n in columns) <= 9 + 1e-10


@pytest.mark.parametrize("step", [-2, 2])
def test_literal_receipts_and_repeated_neighbors(step):
    """A unit receipt at each site survives every empty source position."""
    p = stock_model()
    x = p.stock(p.site, p.day + step)
    p.limit = sigma(x + 1, p.site) <= 9
    check_sparse(p, daily_columns(step), 1, [7] * 4)
    doubled = sigma(x + x, p.site)
    for row, columns in zip(doubled, daily_columns(step), strict=True):
        assert row.matrix == dict.fromkeys(columns, 2)


def test_price_uses_output_position_after_shifting():
    """The price at t weights stock at t-2, including reversed selections."""
    p = stock_model()
    p.price = P(p.day, _=[2, 3, 5, 7])
    lag = p.stock(p.site, p.day - 2)
    daily = sigma(p.price * lag, p.site)
    assert daily.P == [[], [], [0, 4], [1, 5]]
    assert daily.A == [[], [], [5, 5], [7, 7]]
    assert daily(p.day[::-1]).P == [[1, 5], [0, 4], [], []]


def test_chained_and_sliced_shifts_retain_output_positions():
    """Composing source lookups must preserve distinct padded output days."""
    p = stock_model()
    lag = p.day - 2
    chained = sigma(0.9 * p.stock(p.site, lag - 1), p.site)
    assert chained.P == [[], [], [], [0, 4]]
    sliced = sigma(0.9 * p.stock(p.site, lag[:3]), p.site)
    assert sliced.P == [[], [], [0, 4]]
    assert sliced(p.day[2]).P == [[0, 4]]


@pytest.mark.parametrize("scaled", [False, True])
def test_receipts_with_missing_interior_day(scaled):
    """Receipts fill padded rows while omitted interior members stay absent."""
    p = stock_model()
    p.receipts = P(p.site, p.day, _=list(range(1, 9)))
    selected = p.stock(p.site, p.day[::2])
    lag = selected(p.site, p.day - 2)
    value = p.receipts - 0.5 * lag if scaled else lag + p.receipts
    assert value[3] is None
    assert value[7] is None
    daily = sigma(value, p.site)
    assert daily.P == [[], [], [0, 4]]
    assert daily.B == [-6, -8, -10]


@pytest.mark.parametrize("legacy", [False, True], ids=["native", "legacy"])
@pytest.mark.parametrize(
    "step, window, columns, rates",
    [
        (-2, slice(2, None), [[0, 4], [1, 5]], [5, 7]),
        (2, slice(None, 2), [[2, 6], [3, 7]], [2, 3]),
        (-2, slice(None, 1, -1), [[1, 5], [0, 4]], [7, 5]),
    ],
)
def test_prices_for_shifted_windows_without_padding(
    legacy, step, window, columns, rates
):
    """Trimming all padding keeps the original output days and prices."""
    p = stock_model()
    p.price = P(p.day, _=[2, 3, 5, 7])
    selected = p.stock(p.site, (p.day + step)[window])
    token = _LEGACY.set(legacy)
    try:
        weighted = sigma(p.price * selected, p.site)
        daily = p.price * sigma(selected, p.site)
        if not legacy:
            assert isinstance(weighted, NativeRows)
            assert isinstance(daily, NativeRows)
            assert p.stock._symbol_storage.states == {}
        for expression in (weighted, daily):
            assert [row.A for row in expression] == [[r, r] for r in rates]
            assert expression.P == columns
            assert expression.A == [[r, r] for r in rates]
        assert sigma(selected, p.day).P == [
            list(site) for site in zip(*columns)
        ]
    finally:
        _LEGACY.reset(token)


def test_saved_selection_without_position_metadata():
    """Models saved before positional layouts still expose shifted rows."""
    p = stock_model()
    lag = p.day - 2
    selected = p.stock(p.site, lag)
    # Reproduce the previous serialized state, including the old shift.
    del lag._output_members
    del selected._.selection.positions
    del selected._.selection.output
    p, selected = deepcopy((p, selected))
    assert selected[2] is p.stock[0]
    daily = sigma(0.9 * selected, p.site)
    assert daily.P == daily_columns(-2)
    assert daily(p.day[3]).P == [[1, 5]]
