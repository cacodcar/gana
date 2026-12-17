"""Independent column and constant oracles for weighted reductions."""

from itertools import product

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.backends.native.algebra import _LEGACY, NativeRows


@pytest.fixture(params=[False, True], ids=["native", "legacy"], autouse=True)
def legacy(request):
    """Exercise both construction paths against the same numerical oracle."""
    token = _LEGACY.set(request.param)
    try:
        yield request.param
    finally:
        _LEGACY.reset(token)


def check_rows(p, weighted, matrix, offsets):
    """Check exports, scalar projection, then explicit compatibility replay."""
    p.limit = weighted <= 100
    p.cost = inf(sigma(weighted))
    np.testing.assert_array_equal(p.A_sparse.toarray(), matrix)
    np.testing.assert_array_equal(p.B, 100 - np.array(offsets))
    np.testing.assert_array_equal(p.C, matrix.sum(axis=0))
    assert p.cost.constant == sum(offsets)
    assert len(weighted) == len(matrix)
    for row, expected, shift in zip(weighted, matrix, offsets, strict=True):
        assert row.matrix == {i: a for i, a in enumerate(expected) if a}
        assert row.B == -shift
    # Reading a whole collection's A triggers replay after scalar projection.
    assert weighted.A == [[a for a in row if a] for row in matrix]
    np.testing.assert_array_equal(weighted.B, -np.array(offsets))
    np.testing.assert_array_equal(p.A, matrix)


@pytest.mark.parametrize(
    "order, arcs",
    [
        ("day arc", 3),
        ("arc day", 3),
        ("arc day", 2),
        ("arc day", 1),
        ("arc day site", 2),
        ("arc site day", 2),
    ],
)
def test_weight_by_surviving_day(legacy, order, arcs):
    """A day weights all its hours even if other axes have the same size."""
    p = Prg()
    p.arc, p.day, p.site, p.hour = (
        I(size=arcs),
        I(size=2),
        I(size=2),
        I(size=3),
    )
    axes = order.split()
    p.x = V(*(getattr(p, axis) for axis in axes), p.hour)
    p.price = P(p.day, _=[2, -7])
    weighted = p.price * sigma(p.x, p.hour)
    if not legacy:
        assert isinstance(weighted, NativeRows)
        assert "_legacy_cache" not in weighted.__dict__
        assert p.x._symbol_storage.states == {}
    sizes = {"arc": arcs, "day": 2, "site": 2}
    keys = product(*(range(sizes[axis]) for axis in axes))
    rates = [(2, -7)[key[axes.index("day")]] for key in keys]
    expected = np.repeat(np.diag(rates), 3, axis=1)
    check_rows(p, weighted, expected, [0] * len(rates))
    for col, member in enumerate(p.x):
        member.X[0] = col + 1
    np.testing.assert_array_equal(
        weighted.solution(), expected @ np.arange(1, expected.shape[1] + 1)
    )


def test_transposed_price_and_reversed_axes():
    """Map (day, arc) prices onto (arc, day) even at equal row counts."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=2)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, p.arc, _=[2, 3, 5, 7, 11, 13])
    reduced = sigma(2 * p.x + 3, p.hour)
    weighted = reduced(p.arc[::-1], p.day) * p.price(p.day[::-1], p.arc)
    rates = np.array([3, 7, 13, 2, 5, 11])
    columns = np.arange(12).reshape(2, 3, 2)[::-1].reshape(6, 2)
    expected = np.zeros((6, 12))
    expected[np.arange(6)[:, None], columns] = 2 * rates[:, None]
    check_rows(p, weighted, expected, 6 * rates)


def test_nested_selected_sum_and_price_capture():
    """Only retained days contribute, including their affine constants."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=3), I(size=4, start=8), I(size=2)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 3, 5, 7], mutable=True)
    days = p.day[::-2]
    selected = sigma(p.x + 4, p.hour)(p.arc, days)
    weighted = sigma(p.price * (selected + 1), p.arc)
    p.price._[:] = [99] * 4
    expected = np.zeros((2, 24))
    for arc in range(3):
        last_day, second_day = 8 * arc + 6, 8 * arc + 2
        expected[0, [last_day, last_day + 1]] = 7
        expected[1, [second_day, second_day + 1]] = 3
    check_rows(p, weighted, expected, [189, 81])


def test_sparse_survivors_keep_their_actual_coordinates():
    """Five retained rows cannot be aligned by dividing their count by 3."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=2)
    x = V(p.arc, p.day, p.hour)
    for hour in p.hour:
        del x.map[p.arc[0], p.day[1], hour]
    del x.map[p.arc[1], p.day[2], p.hour[0]]
    p.x = x
    p.price = P(p.day, _=[2, 3, 7])
    weighted = p.price * sigma(p.x + P(_=1), p.hour)
    expected = np.zeros((5, 9))
    for n, rate in enumerate([2, 7, 2, 3, 7]):
        start, stop = 2 * n, 2 * n + 2
        expected[n, start:stop] = rate
    check_rows(p, weighted, expected, [4, 14, 4, 6, 7])


def test_shifted_hour_difference_has_one_surviving_column_per_day():
    """The missing first predecessor leaves a telescoping sum per day."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=3)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 3, 7])
    difference = p.x - p.x(p.arc, p.day, p.hour - 1)
    weighted = p.price * sigma(difference, p.hour)
    p.cost = inf(sigma(weighted))
    np.testing.assert_array_equal(p.C, [0, 0, 2, 0, 0, 3, 0, 0, 7] * 2)


@pytest.mark.parametrize("position", [0, 1])
def test_explicit_repeat_reduction_disambiguates_price(position):
    """After removing one day axis, price refers to the remaining one."""
    p = Prg()
    p.arc, p.day = I(size=2), I(size=3)
    p.x = V(p.day, p.day, p.arc)
    p.price = P(p.day, _=[2, 3, 7])
    weighted = p.price * sigma(p.x, p.day, position=position)
    p.cost = inf(sigma(weighted))
    np.testing.assert_array_equal(
        p.C,
        [
            (2, 3, 7)[j if position == 0 else i]
            for i, j, _ in product(range(3), range(3), range(2))
        ],
    )


@pytest.mark.parametrize("problem", ["ambiguous", "missing"])
def test_incomplete_or_ambiguous_day_lookup_fails_before_registration(problem):
    """A divisible row count cannot justify an arbitrary shared-axis choice."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=2)
    first = p.day if problem == "ambiguous" else p.arc
    p.x = V(first, p.day, p.hour)
    p.price = P(p.day, _=[2, 3, 7])
    price = p.price if problem == "ambiguous" else p.price(p.day[:2])
    reduced = sigma(p.x, p.hour)
    with pytest.raises(ValueError):
        p.limit = price * reduced <= 100
    assert p.n_constraints == 0


@pytest.mark.parametrize(
    "kind, rates",
    [
        ("unrelated", [2, 2, 7, 7]),
        ("singleton", [7, 7, 7, 7]),
        ("partial", [2, 7, 11, 13]),
    ],
)
def test_positional_compatibility(kind, rates):
    """Keep unrelated, singleton and partial equal-size uses positional."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=2)
    p.other = I(size=2)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 7, 11])
    p.coarse = P(p.other, _=[2, 7])
    days = p.day[1:]
    p.partial = P(p.other, days, _=[2, 7, 11, 13])
    reduced = sigma(p.x, p.hour)
    price = {
        "unrelated": p.coarse,
        "singleton": p.price(p.day[1]),
        "partial": p.partial,
    }[kind]
    weighted = price * reduced(p.arc, days)
    p.cost = inf(sigma(weighted))
    expected = np.zeros((2, 3, 2))
    expected[:, 1:, :] = np.array(rates).reshape((2, 2, 1))
    np.testing.assert_array_equal(p.C, expected.ravel())
    assert [row.A for row in weighted] == [[rate, rate] for rate in rates]


def test_identical_repeated_axes_have_a_positional_pairing():
    """Both day slots remain identifiable when parameter axes match them."""
    p = Prg()
    p.day, p.hour = I(size=2), I(size=3)
    p.x = V(p.day, p.day, p.hour)
    p.price = P(p.day, p.day, _=[2, 3, 5, 7])
    weighted = p.price * sigma(p.x, p.hour)
    expected = np.repeat(np.diag([2, 3, 5, 7]), 3, axis=1)
    check_rows(p, weighted, expected, [0] * 4)


def test_repeated_day_selection_preserves_each_occurrence():
    """A duplicate retained day contributes twice to its original columns."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=3)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 3, 7])
    days = p.day[:]
    days._ = [p.day[2], p.day[2], p.day[0]]
    weighted = sigma(p.x, p.hour)(p.arc, days) * p.price
    p.cost = inf(sigma(weighted))
    np.testing.assert_array_equal(p.C, [2, 2, 2, 0, 0, 0, 14, 14, 14] * 2)
    assert [row.A for row in weighted] == [[7] * 3, [7] * 3, [2] * 3] * 2


def test_singleton_price_slice_remains_a_scalar_scale():
    """A one-row price selection scales all of the surviving rows."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=3), I(size=3)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 3, 7])
    weighted = p.price(p.day[1:2]) * sigma(p.x, p.hour)
    expected = np.repeat(3 * np.eye(6), 3, axis=1)
    check_rows(p, weighted, expected, [0] * 6)


def test_fewer_selected_rows_than_prices():
    """A two-row view of four days keeps two distinct variable groups."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=4), I(size=3)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 3, 5, 7])
    selected = sigma(p.x, p.hour)(p.arc[:1], p.day[::-2])
    weighted = p.price * selected
    expected = np.zeros((2, 24))
    expected[0, 9:12] = 7
    expected[1, 3:6] = 3
    check_rows(p, weighted, expected, [0, 0])


@pytest.mark.parametrize("operation", ["scale", "offset", "constant"])
def test_outer_price_scales_an_already_weighted_day(operation):
    """Only the outer price is reversed. Both prices belong to each day."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=2), I(size=4), I(size=3)
    p.x = V(p.arc, p.day, p.hour)
    p.price = P(p.day, _=[2, 3, 5, 7])
    daily = sigma(sigma(p.x, p.hour), p.arc)
    rates = np.array([2, 3, 5, 7])
    if operation == "scale":
        source, factors, offsets = p.price * daily, rates**2, [0] * 4
    elif operation == "offset":
        source, factors, offsets = daily + p.price, rates, rates**2
    else:
        source, factors, offsets = daily + 5, rates, 5 * rates
    weighted = p.price(p.day[::-1]) * source
    day_columns = np.repeat(np.diag(factors), 3, axis=1)
    check_rows(p, weighted, np.tile(day_columns, (1, 2)), offsets)
