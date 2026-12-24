"""M02. Reorder both sets of columns without changing the mathematics."""

import operator
from itertools import product

import pytest
from hypothesis import strategies as st

from gana import Prg, T, V, inf, sup

from .cases import cases, number, rows
from .constraint_test import relations


def check_formulation(reverse_x, reverse_t, sense, maximize, k):
    m = Prg()
    for name in ["y", "x"] if reverse_x else ["x", "y"]:
        setattr(m, name, V(nn=name == "x"))
    for name in ["t", "s"] if reverse_t else ["s", "t"]:
        setattr(m, name, T(_=(1, 4) if name == "s" else (-2, 3)))
    m.first = sense(2 * m.x - m.y + m.x + k, m.t + 7 - m.s)
    m.second = m.y - m.x == m.s + 2
    m.goal = (sup if maximize else inf)(4 * m.y - m.x + k)
    sign = -1 if sense is operator.ge else 1
    cost = -1 if maximize else 1
    dx = -1 if reverse_x else 1
    dt = -1 if reverse_t else 1
    a = [[3 * sign, -sign][::dx], [-1, 1][::dx]]
    b = [sign * (7 - k), 2]
    f = [[-sign, sign][::dt], [1, 0][::dt]]
    rows(m, a, b, f)
    assert m.C == [-cost, 4 * cost][::dx]
    assert (m.goal.constant or 0) == cost * k
    assert m.NN == [[-1, 0][::dx]]
    assert m.A_with_NN == a + m.NN and m.B_with_NN == [*b, 0]
    assert m.CrA == [[1, 0], [-1, 0], [0, 1], [0, -1]]
    assert m.CrB == ([3, 2, 4, -1] if reverse_t else [4, -1, 3, 2])
    x, s = int(reverse_x), int(reverse_t)
    assert m.P == [[x, 1 - x, x], [1 - x, x]]
    assert m.Z == [[1 - s, s], [s]]
    assert m.G == ([] if sense is operator.eq else a[:1])
    assert m.H == (a if sense is operator.eq else a[1:])


flags = (False, True)
fixed_offsets = (-5, 0, 7)


@pytest.mark.parametrize(
    "reverse_x,reverse_t,sense,maximize,k",
    list(product(flags, flags, relations, flags, fixed_offsets)),
)
def test_m02_all_column_orders(reverse_x, reverse_t, sense, maximize, k):
    check_formulation(reverse_x, reverse_t, sense, maximize, k)


@cases(
    reverse_x=st.booleans(),
    reverse_t=st.booleans(),
    sense=st.sampled_from(relations),
    maximize=st.booleans(),
    k=number.filter(lambda offset: offset not in fixed_offsets),
)
def test_m02_generated_offsets(reverse_x, reverse_t, sense, maximize, k):
    check_formulation(reverse_x, reverse_t, sense, maximize, k)
