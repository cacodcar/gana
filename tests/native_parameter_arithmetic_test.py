"""Parameter arithmetic on retained memberships and bound coefficients."""

import operator
from math import copysign

import pytest

from gana import I, P, Prg, V, _native, inf, sigma
from gana.storage.parameters import ParameterValues


def inputs():
    p = Prg()
    p.hour = I(size=4)
    p.rate = P(p.hour, _=[-7.5, 0.0, -0.0, 9.25])
    p.step = P(p.hour, _=[-2, 3, -4, 2])
    return p


def test_selected_values_do_not_cross_into_python_before_arithmetic(
    monkeypatch,
):
    p = inputs()
    rate = p.rate(p.hour[::-1])
    p.rate._[0] = 80
    step = p.step(p.hour[::-1])

    def reject_export(*args):
        pytest.fail("A native operand was exported as Python scalars")

    monkeypatch.setattr(ParameterValues, "__iter__", reject_export)
    assert list(rate + 2) == [11.25, 2, 2, -5.5]
    assert list(abs(-rate)) == [9.25, 0, 0, 7.5]
    assert list(rate * step) == [18.5, -0.0, 0, 15]
    assert list(12 / step) == [6, -3, 4, -6]
    assert list(P(_=2) - step) == [0, 6, -1, 4]
    assert rate.is_any_neg() and rate.is_any_lt(-7)
    assert rate.is_all_le([10, 0, 0, -7])


@pytest.mark.parametrize("op", [operator.mod, operator.floordiv, operator.pow])
def test_signs_roundoff_and_negative_bases(op):
    p = inputs()
    a = [0.0, -0.0, 1.0, -7.5]
    b = [3.0, 3.0, 0.1, -3.0]
    actual = op(P(p.hour, _=a), P(p.hour, _=b))
    expected = [op(x, y) for x, y in zip(a, b, strict=True)]
    assert [x.hex() for x in actual] == [x.hex() for x in expected]
    assert copysign(1, actual[0]) == copysign(1, expected[0])


def test_symbolic_and_numerical_prices_produce_the_same_model():
    p = inputs()
    p.x = V(p.hour)
    p.tax = P(p.hour, sym=True)
    p.price = abs(-(p.tax // 2)) ** 2 + p.tax % 3
    p.bill = inf(sigma(p.price * p.x))
    q = p.instantiate(tax=[-3.5, 0, 8.5, 1])
    assert list(q.price) == q.C == [6.5, 0, 18.5, 1]
    assert p.tax.sym and p.price.sym


def test_failure_preserves_the_original_values_and_normal_errors():
    p = inputs()
    with pytest.raises(ZeroDivisionError, match="Parameter division by zero"):
        _ = p.step % p.rate
    with pytest.raises(ValueError, match="lengths must match"):
        _ = p.step + P(_=[1])
    with pytest.raises(ZeroDivisionError):
        _ = p.rate**-1
    assert list(p.step) == [-2, 3, -4, 2]


def test_compensated_offsets_follow_the_interpreter():
    from_values = [1e16, 1, -1e16]
    rows = _native.AffineRows.constants(from_values)
    expected = -sum(-n for n in from_values)
    assert rows.sum_python(None).offset(0).hex() == expected.hex()
    assert rows.sum_axis_python([3], 0).offset(0).hex() == expected.hex()


def test_input_list_stays_independent_and_converts_custom_values_once():
    calls = []

    class Price:
        def __float__(self):
            calls.append(self)
            return 0.75

    data = [1, 2.5, Price()]
    price = P(_=data)
    assert calls == [data[-1]]
    assert list(price) == [1, 2.5, 0.75]
    numbers = [1.25, 3.0]
    amounts = P(_=numbers)
    numbers[0] = 10
    assert list(amounts) == [1.25, 3.0]
    with pytest.raises(ValueError, match="position 1"):
        P(_=[1, float("nan")])
