"""Coordinate, snapshot and rollback checks for numerical parameters."""

import operator
from math import copysign
from math import inf as infinity

import numpy as np
import pytest

from gana import I, P, Prg, V, inf, sigma, sup
from gana.symbolic.errors import SymbolicProgramError
from gana.syms import theta

from .objective_copy_test import roundtrip


def test_scalars_collections_and_empty_domains():
    """An indexed constant retains its domain through every operation."""
    m = Prg()
    m.h = I("first", "last")
    m.empty = I(size=0)
    m.fixed = P(m.h, _=2)
    m.none = P(m.empty, _=2)
    original = P(_=2)
    scalar = abs(-original) + 1
    assert tuple(scalar.map) == tuple(original.map)
    assert list(operator.add(scalar, [2, 3])) == [5, 6]
    for value in (scalar + m.fixed, m.fixed + scalar):
        assert list(value) == [5, 5]
        assert list(value.map) == [(m.first,), (m.last,)]
    assert scalar > m.fixed
    for value in (P(_=[2]), P(m.h[:1], _=2)):
        with pytest.raises(ValueError):
            operator.add(value, m.fixed)
        with pytest.raises(ValueError):
            value.is_any_ne(m.fixed)
    for value in (-m.none, abs(m.none), m.none**0, scalar * m.none):
        assert list(value) == []
        assert value.index == (m.empty,)
        assert not value.is_all_zero()
        assert not value.is_any_zero()
    assert m.none == P(_=[])
    assert not m.none.is_all_eq(m.none)


@pytest.mark.parametrize(
    "bad,error",
    [
        (infinity, ValueError),
        ("2", TypeError),
        (None, TypeError),
        (np.complex64(1j), TypeError),
        (10**500, OverflowError),
    ],
)
def test_failed_writes_preserve_signs_and_selections(bad, error):
    m = Prg()
    m.h = I(size=3)
    m.cost = P(m.h, _=[-1, -0.0, 2])
    prior = m.cost(m.h[::-1])
    assert m.cost.is_any_neg() and m.cost.is_any_pos()
    keys = tuple(m.cost.map)
    with pytest.raises(error):
        m.cost.map.update({keys[0]: 3, keys[1]: bad})
    assert list(m.cost) == [-1, 0, 2]
    assert copysign(1, m.cost[1]) == -1
    assert m.cost.is_any_neg() and m.cost.is_any_zero()
    m.cost._[:] = [1, 2, 3]
    assert m.cost.is_all_pos()
    assert list(prior) == [2, 0, -1]
    assert prior.is_any_neg() and prior.is_any_zero()
    assert prior.is_any_gt(m.cost) and prior.is_any_lt(m.cost)


def test_invalid_inputs_cannot_hide_behind_shortcuts():
    p = P(_=[1, 2])
    with pytest.raises(ValueError):
        p.is_any_eq([1, infinity])
    with pytest.raises(ValueError):
        operator.pow(p, [0, infinity])
    with pytest.raises(ValueError):
        operator.mul(p, 1e308)
    with pytest.raises(TypeError):
        operator.pow(P(_=-1), 0.5)
    assert list(p) == [1, 2]


def test_partial_binding_freezes_earlier_terms():
    m = Prg()
    m.i = I(size=2)
    m.cost = P(m.i, sym=True, mutable=True)
    m.alias = m.cost
    m.fee = P(sym=True)
    m.x = V()
    m.pre = (m.cost[0] + m.fee) * m.x
    m.bill = inf(m.fee * m.x + m.cost[0])
    m.cost.instantiate(_=[2, 3])
    assert m.alias is m.cost and m.is_symbolic
    m.alias._[0] = 30
    m.post = (m.cost[0] + m.fee) * m.x
    with pytest.raises(SymbolicProgramError):
        m.opt()
    bound = m.instantiate(fee=4)
    assert bound.pre.A == [[6]]
    assert bound.post.A == [[34]]
    assert bound.bill.constant == 2 and bound.C == [4]
    assert bound.alias is bound.cost and bound.cost is not m.cost
    assert m.fee.sym and not m.n_solutions


def test_failed_divisor_preserves_all_rows_and_allows_retry():
    m = Prg()
    m.i = I(size=2)
    m.price = P(m.i, sym=True)
    m.x = V(m.i)
    m.cap = m.x <= m.price
    m.bill = inf(sigma((1 / m.price) * m.x))
    first, bill = m.cap, m.bill
    with pytest.raises(ZeroDivisionError):
        m.price.instantiate(_=[2, 0])
    assert m.cap is first and m.bill is bill and m.price.sym
    assert list(m.price) == [None, None]
    m.price.instantiate(_=[2, 4])
    assert m.B == [2, 4]
    assert m.C == [0.5, 0.25]
    assert m.n_objectives == 1 and not m.n_solutions


@pytest.mark.parametrize("operation", ["deepcopy", "pickle"])
def test_local_symbol_survives_copy_and_rejects_alias_conflicts(operation):
    m = Prg()
    m.rate = theta
    m.alias = m.rate
    with pytest.raises(TypeError):
        bool(m.rate)
    with pytest.raises(ValueError):
        m.instantiate(rate=2, alias=3)
    with pytest.raises(ValueError):
        m.instantiate(missing=3)
    other = roundtrip(m, operation)
    other.alias.instantiate(_=3)
    assert float(other.rate) == 3
    assert other.rate is other.alias and m.rate.sym and theta.sym


@pytest.mark.parametrize("objective,expected", [(inf, 7), (sup, -7)])
def test_constant_objective_resolves_selected_price(objective, expected):
    """The stored affine objective uses the minimization convention."""
    m = Prg()
    m.i = I(size=2)
    m.rate = P(m.i, sym=True)
    m.x = V()
    m.low = m.x >= 1
    m.cost = objective(m.rate[1])
    with pytest.raises(SymbolicProgramError):
        m.opt()
    bound = m.instantiate(rate=[2, 7])
    assert bound.cost.constant == expected
    assert bound.C == [0]
    assert not bound.n_formulations and not m.n_formulations
