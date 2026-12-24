"""C01-C05. Canonical rows for comparisons and residual arithmetic."""

import operator
from itertools import product

import pytest
from hypothesis import strategies as st

from gana import P, Prg, T, V, inf, sup

from .cases import cases, factor, number, positive, rows

relations = [operator.le, operator.ge, operator.eq]


@pytest.mark.parametrize("sense", relations)
@cases(a=factor, b=factor, c=number, d=number)
def test_c01_normalized_residual(sense, a, b, c, d):
    m = Prg()
    m.x, m.y, m.t = V(), V(), T(_=(-2, 3))
    m.limit = sense(a * m.x + m.t + c, b * m.y + d)
    sign = -1 if sense is operator.ge else 1
    rows(m, [[sign * a, -sign * b]], [sign * (d - c)], [[-sign]])
    assert bool(m.limit.eq) == (sense is operator.eq)


@cases(bound=positive)
def test_c02_cancelled_columns_can_be_infeasible(bound):
    m = Prg()
    m.x = V()
    m.no = m.x - m.x >= bound
    m.cost = inf(m.x)
    rows(m, [[0]], [-bound])
    m.opt()
    assert m.n_solutions == 0


@cases(a=positive, b=positive)
def test_c03_derived_relations_are_separate_restrictions(a, b):
    m = Prg()
    m.x, m.y = V(), V()
    m.first, m.second = m.x <= a, m.y <= b
    total = m.first + m.second
    difference = m.first - m.second
    assert m.n_constraints == 2
    m.total = total
    rows(m, [[1, 0], [0, 1], [1, 1]], [a, b, a + b])
    m.profit = sup(m.x - m.y)
    m.opt()
    assert m.x[0].X[0] - m.y[0].X[0] == a
    m.difference = difference
    rows(m, [[1, 0], [0, 1], [1, 1], [1, -1]], [a, b, a + b, a - b])
    m.opt()
    assert m.x[0].X[1] - m.y[0].X[1] == a - b


@pytest.mark.parametrize("sense", relations)
@cases(bound=positive, shift=number)
def test_c03_shift_changes_residual(sense, bound, shift):
    m = Prg()
    m.x = V()
    original = sense(m.x, bound)
    m.left = shift + original
    m.right = original + shift
    m.original = original
    sign = -1 if sense is operator.ge else 1
    rows(m, [[sign]] * 3, [sign * bound - shift] * 2 + [sign * bound])


scalings = ["left", "right", "divide"]
scale_grid = list(
    product(relations, [-2, -1, 0, 1, 2], [False, True], scalings)
)


def scale_relation(c, multiplier, mode):
    if mode == "divide":
        return c / multiplier
    if mode == "left":
        return multiplier * c
    return c * multiplier


def check_scaling(sense, k, parameter, mode, bound):
    m = Prg()
    m.x, m.t = V(), T(_=(-1, 1))
    c = sense(2 * m.x + m.t + 1, bound)
    multiplier = P(_=k) if parameter else k
    if k == 0:
        expected = (
            ZeroDivisionError if mode == "divide" else (ValueError, TypeError)
        )
        with pytest.raises(expected):
            scale_relation(c, multiplier, mode)
        assert m.n_constraints == 0
        return
    m.scaled = scale_relation(c, multiplier, mode)
    scale = 1 / k if mode == "divide" else k
    if sense is not operator.eq:
        scale = abs(scale) * (-1 if sense is operator.ge else 1)
    rows(m, [[2 * scale]], [(bound - 1) * scale], [[-scale]])
    assert bool(m.scaled.eq) == (sense is operator.eq)


@pytest.mark.parametrize(
    "sense,k,parameter,mode", [p for p in scale_grid if p[1] > 0]
)
def test_c04_positive_scaling(sense, k, parameter, mode):
    check_scaling(sense, k, parameter, mode, 3)


@cases(n=positive, amount=positive, factor=st.sampled_from([2, 4]))
def test_c05_rejected_foreign_constraint_keeps_model(n, amount, factor):
    m, foreign = Prg(), Prg()
    m.x, foreign.x = V(), V()
    m.limit = factor * m.x <= n
    with pytest.raises((TypeError, ValueError)):
        m.other = foreign.x <= amount
    rows(m, [[factor]], [n])
    assert len(m.x[0].cons_by) == 1 and not foreign.n_constraints
    m.profit = sup(m.x)
    m.opt()
    assert m.x[0].X[0] == n / factor
