"""F01-F05 and T01-T04. Independent signed coefficient arithmetic."""

import operator
from copy import deepcopy
from itertools import product

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, T, V
from gana.sets.function import F

from .cases import (
    basis,
    cases,
    columns,
    factor,
    number,
    rows,
    size,
    step,
)

operations = (operator.add, operator.sub, operator.mul, operator.truediv)
pairs = list(product("PVTF", "PVTF", operations))
theta_scales = [
    ("T", "P", operator.mul),
    ("P", "T", operator.mul),
    ("T", "P", operator.truediv),
]


def check_pair(left, right, op, a, b):
    """A scalar affine expression is a vector in the basis (x,y,t,u,1)."""
    m = Prg()
    m.x, m.y = V(nn=False), V(nn=False)
    m.t, m.u = T(_=(-2, 5)), T(_=(-1, 2))
    lhs, left_terms = {
        "P": (P(_=a), (0, 0, 0, 0, a)),
        "V": (m.x, (1, 0, 0, 0, 0)),
        "T": (m.t, (0, 0, 1, 0, 0)),
        "F": (2 * m.x + m.t + 3, (2, 0, 1, 0, 3)),
    }[left]
    rhs, right_terms = {
        "P": (P(_=b), (0, 0, 0, 0, b)),
        "V": (m.y, (0, 1, 0, 0, 0)),
        "T": (m.u, (0, 0, 0, 1, 0)),
        "F": (3 * m.y - m.u - 1, (0, 3, 0, -1, -1)),
    }[right]
    if (op is operator.truediv and right != "P") or (
        op is operator.mul and "P" not in (left, right)
    ):
        with pytest.raises((TypeError, ValueError, NotImplementedError)):
            op(lhs, rhs)
        assert (m.n_variables, m.n_thetas, m.n_constraints) == (2, 2, 0)
        return
    result = op(lhs, rhs)
    if left == right == "P":
        assert isinstance(result, P)
        assert list(result) == [op(a, b)]
        return
    assert isinstance(result, F)
    if op in (operator.add, operator.sub):
        coeffs = [op(v, w) for v, w in zip(left_terms, right_terms)]
    elif left == "P":
        coeffs = [a * v for v in right_terms]
    else:
        coeffs = [op(v, b) for v in left_terms]
    x, y, t, u, offset = coeffs
    m.cap = result <= 11
    rows(m, [[x, y]], [11 - offset], [[-t, -u]])
    assert m.n_thetas == 2


nonunit = st.sampled_from([-4, -2, 2, 4])


@pytest.mark.parametrize(
    "left,right,op", [p for p in pairs if p not in theta_scales]
)
@cases(data=st.data())
def test_f01_ordered_pair_closure(left, right, op, data):
    """Only parameters use a drawn value in this operand grid."""
    a = data.draw(st.sampled_from([-2, 2]), label="left") if left == "P" else 2
    b = (
        data.draw(st.sampled_from([-4, 4]), label="right")
        if right == "P"
        else 4
    )
    check_pair(left, right, op, a, b)


term = st.tuples(st.sampled_from(["x", "y", "theta", "one"]), factor)


@example(terms=[("x", 1), ("x", -2), ("x", -3), ("x", 4)], bound=1)
@cases(terms=st.lists(term, min_size=1, max_size=16), bound=number)
def test_f02_f03_f04_grouping_and_occurrences(terms, bound):
    m = Prg()
    m.x, m.y, m.t = V(), V(), T(_=(-1, 3))
    # A leading decision keeps constant-only tails in the affine language.
    names = {"x": m.x, "y": m.y, "theta": m.t + 0, "one": 1}
    weights = {"x": 1, "y": 0, "theta": 0, "one": 0}
    left = m.x.make_function()
    for name, scale in terms:
        left = left + scale * names[name]
        weights[name] += scale
    right = 0
    for name, scale in reversed(terms):
        right = scale * names[name] + right
    m.first = left <= bound
    m.second = m.x + right <= bound
    expected = [[weights["x"], weights["y"]]] * 2
    rows(m, expected, [bound - weights["one"]] * 2, [[-weights["theta"]]] * 2)
    indices = {"x": 0, "y": 1}
    assert m.P[0] == [0] + [indices[k] for k, _ in terms if k in indices]
    _ = m.first[0].matrix
    rows(m, expected, [bound - weights["one"]] * 2, [[-weights["theta"]]] * 2)


@cases(v=number, scale=factor, offset=number)
def test_f05_scalar_evaluation_needs_no_solution(v, scale, offset):
    m = Prg()
    m.x = V()
    f = (scale * m.x + offset) / 2
    assert f[0].eval(v) == (scale * v + offset) / 2
    assert m.n_solutions == m.n_formulations == 0


@cases(lo=number, width=st.integers(0, 6), n=size, stride=step)
def test_t01_t02_intervals_registration_selection_and_copy(
    lo, width, n, stride
):
    m = Prg()
    m.h = I(size=n)
    pairs = [(lo + j, lo + j + width) for j in range(n)]
    m.t, m.u = T(m.h, _=pairs), T(m.h, _=pairs)
    assert m.CrB == [v for a, b in pairs for v in (b, -a)] * 2
    assert columns(m.u) == list(range(n, 2 * n))
    view = m.t(m.h[::stride])
    assert [(t.lb, t.ub) for t in view] == pairs[::stride]
    assert all(t is m.t[j] for t, j in zip(view, range(n)[::stride]))
    clone = deepcopy(m)
    assert clone.t[0] is not m.t[0] and clone.CrB == m.CrB


@pytest.mark.parametrize(
    "bad,error",
    [
        ((2, 1), ValueError),
        ((0, float("nan")), ValueError),
        ((0, "1"), TypeError),
        ((0,), ValueError),
    ],
)
@cases(n=size)
def test_t01_invalid_tail_consumes_no_columns(n, bad, error):
    m = Prg()
    m.h = I(size=n)
    m.base = T(_=(1, 1))
    with pytest.raises(error):
        m.invalid = T(m.h, _=[(0, 1)] * (n - 1) + [bad])
    m.next = T(_=(-1, 2))
    assert columns(m.thetas) == [0, 1]
    assert m.CrB == [1, -1, 2, 1]
    assert not hasattr(m, "invalid")


@cases(n=size, a=factor, b=factor, c=number)
def test_t03_t04_shared_theta_and_independent_intervals(n, a, b, c):
    m = Prg()
    m.i = I(size=n)
    m.x = V(m.i)
    m.t, m.u = T(m.i, _=(-2, 5)), T(m.i, _=(-2, 5))
    m.limit = m.x <= a * (m.t + 0) + m.t - b * (m.u + 0) + c
    theta = [basis(n, i, a + 1) + basis(n, i, -b) for i in range(n)]
    rows(m, [basis(n, i) for i in range(n)], [c] * n, theta)
    assert m.n_thetas == 2 * n
