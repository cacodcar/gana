"""Numerical intermediates keep the declared coordinates and native values."""

import operator
from copy import deepcopy
from unittest.mock import Mock

import pytest

from gana import I, P, Prg, V, _native, inf, sigma
from gana.storage import parameters


def prices():
    """Use distinct prices to reveal any sorting or label realignment."""
    p = Prg()
    p.site = I("north", "east", "south", "west")
    p.price = P(p.site, _=[1.125, 2.125, 3.125, 4.125])
    return p


def test_chain_keeps_values_and_labels_in_rust(monkeypatch):
    """Disable coordinate hashing, staged validation and Python arithmetic."""
    p = prices()
    q = p.price(p.site[::-1])
    expected = [(x * 1.1 + y) / 2 for x, y in zip(q, p.price, strict=True)]

    def forbid(*args):
        pytest.fail("A native calculation revisited labels or Python values")

    with monkeypatch.context() as guard:
        guard.setattr(I, "__hash__", forbid)
        record = Mock(wraps=_native.parameter_values)
        guard.setattr(_native, "parameter_values", record)
        guard.setattr(parameters, "numerical_data", forbid)
        guard.setattr(parameters.ParameterValues, "__iter__", forbid)
        guard.setattr(parameters.ParameterValues, "__getitem__", forbid)
        scaled = q * 1.1
        added = scaled + p.price
        result = added / 2
        for value in (scaled, added, result, abs(-result)):
            assert isinstance(
                value._native_storage.handle, _native.NumericPayload
            )
            assert value.index is q.index
            assert value.is_all_pos()
    assert record.call_count >= 3
    assert list(result) == expected
    assert list(result.map) == list(q.map)


@pytest.mark.parametrize("positions", [(3, 0, 2), (2, 1, 2), (1,), ()])
def test_derived_order_and_selection_capture(positions):
    """Preserve repeated occurrences and empty or singleton domains."""
    p = prices()
    axis = p.site[:]
    axis._ = [p.site[i] for i in positions]
    selected = p.price(axis)
    expected = [p.price[i] * 2 - 1 for i in positions]
    result = 2 * selected - 1
    p.price._[2] = 99
    assert result.index == (axis,)
    assert list(result) == expected
    assert list(deepcopy(result)) == expected
    assert len(result) == len(set(positions))
    if len(positions) == 1:
        with pytest.raises(ValueError, match="lengths"):
            operator.add(result, p.price)


def test_result_is_an_independent_declaration():
    """Validate independent raw edits on assignment."""
    p = prices()
    data = p.price + 2
    later = data * 2
    key = next(iter(data.map))
    data._[0] = 42
    with pytest.raises(ValueError, match="disagree"):
        p.bad = data
    data.map[key] = 42
    p.edited = data
    p.price._[1] = -5
    assert list(p.edited) == [42, 4.125, 5.125, 6.125]
    assert list(later) == [6.25, 8.25, 10.25, 12.25]
    assert list(p.price) == [1.125, -5, 3.125, 4.125]


def test_native_expression_captures_before_mutation():
    """Use the same calculated prices in a registered root and an objective."""
    p = prices()
    p.x = V(p.site)
    data = (p.price(p.site[::-1]) + p.price) / 2
    p.total = inf(sigma(data * p.x))
    p.average = data
    p.average._[0] = 10
    assert p.C == [2.625] * 4
    assert list(p.average) == [10, 2.625, 2.625, 2.625]


def test_registration_and_grouped_sums_retain_native_results(monkeypatch):
    """An unexposed sum can enter a program without decoding data or keys."""
    p = prices()
    p.day = I(size=2)
    p.data = P(p.site, p.day, _=[2, 4, 5, 9, 1, 3, -2, -4])

    def reject(*args):
        pytest.fail("An intermediate arithmetic result escaped into Python")

    with monkeypatch.context() as guard:
        guard.setattr(parameters.ParameterStorage, "expose", reject)
        guard.setattr(parameters.ParameterValues, "__iter__", reject)
        subtotal = sigma(p.data * 2, p.day)
        assert isinstance(
            subtotal._native_storage.handle, _native.NumericPayload
        )
        derived = subtotal / 2
        handle = derived._native_storage.handle
        p.daily = derived
        assert p.daily._native_storage.handle is handle
        assert list(subtotal) == [12, 28, 8, -12]
    p.daily._[1] = 99
    assert list(p.daily) == [6, 99, 4, -6]
    assert list(subtotal) == [12, 28, 8, -12]


def test_local_error_positions_do_not_publish_a_partial_result(monkeypatch):
    """An error follows the selection rather than the source ordering."""
    p = prices()
    p.price._[0] = -0.0
    reversed_prices = p.price(p.site[::-1])
    with monkeypatch.context() as guard:
        record = Mock(wraps=_native.parameter_values)
        guard.setattr(_native, "parameter_values", record)
        with pytest.raises(ZeroDivisionError, match="/ at position 3"):
            operator.truediv(2, reversed_prices)
        with pytest.raises(ValueError, match=r"position 0 for \*"):
            operator.mul(reversed_prices, 1e308)
    assert record.call_count == 2
    assert list(p.price) == [-0.0, 2.125, 3.125, 4.125]


def test_repeated_positions_align_by_occurrence_and_respect_local_edits():
    """Repeated prices pair positionally even if the map only has two keys."""
    p = prices()
    axis = p.site[:]
    axis._ = [p.site[2], p.site[1], p.site[2]]
    selected = p.price(axis)
    adjusted = operator.add(selected, [1, 2, 3])
    assert list(adjusted) == [4.125, 4.125, 6.125]
    assert float(sigma(adjusted)) == 14.375
    with pytest.raises(ValueError, match="length"):
        p.invalid = adjusted
    assert not hasattr(p, "invalid")
    doubled = adjusted * 2
    assert list(adjusted.map) == [(p.south,), (p.east,)]
    assert list(adjusted * 2) == list(doubled) == [8.25, 8.25, 12.25]
    selected._[0] = 99
    assert list(selected * 2) == [198, 4.25, 6.25]
    assert selected[0] == 99
    assert selected.map[(p.south,)] == 3.125
    assert list(adjusted) == [4.125, 4.125, 6.125]


def test_lag_of_calculated_prices_retains_missing_members():
    """A missing lag position remains absent and contributes zero to a sum."""
    p = Prg()
    p.day = I(size=4)
    p.price = P(p.day, _=[2, 4, 6, 8])
    scaled = p.price * 2
    lag = scaled(p.day - 1)
    p.price._[0] = 37
    assert list(lag) == [None, 4, 8, 12]
    assert float(sigma(lag)) == 24
    assert list(scaled) == [4, 8, 12, 16]


def test_constant_folding_and_raw_replacement():
    """Only unregistered declarations may replace their raw buffers."""
    p = prices()
    p.flat = P(p.site, _=-3)
    result = abs(-(p.flat * 2))
    assert float(result) == 6
    assert list(result) == [6] * 4
    result._ = [1, 2, 3, 4]
    with pytest.raises(ValueError, match="disagree"):
        p.changed = result
    with pytest.raises(TypeError, match="fixed coordinates"):
        del p.price.map
    assert list(p.price) == [1.125, 2.125, 3.125, 4.125]
