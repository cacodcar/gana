"""F01-F05 and T03. Retain identity, editability and binding shape."""

import operator

import pytest
from hypothesis import example

from gana import I, Prg, T, V, inf, sigma

from .affine_test import check_pair, nonunit, theta_scales
from .cases import cases, factor, number, positive, rows, size, vector


@pytest.mark.parametrize("left,right,op", theta_scales)
@cases(scale=nonunit)
def test_f01_t03_theta_scaling_is_affine(left, right, op, scale):
    check_pair(left, right, op, scale, scale)


@pytest.mark.parametrize("op", [operator.add, operator.sub])
@cases(a=nonunit)
def test_f01_p03_cancellation_remains_data(op, a):
    check_pair("P", "P", op, a, -a if op is operator.add else a)


@pytest.mark.parametrize("k", [-1, 0, 1, 2])
def test_t03_reuse_does_not_add_a_parameter(k):
    m = Prg()
    m.x, m.t = V(), T(_=(1, 3))
    scaled = -m.t if k == -1 else k * m.t
    m.cap = m.x <= scaled - m.t
    rows(m, [[1]], [0], [[k - 1]])
    assert m.n_thetas == 1 and m.CrB == [3, -1]


@pytest.mark.parametrize("bad", [None, True, "2", float("nan"), float("inf")])
@cases(a=factor)
def test_f01_reject_invalid_affine_scale(bad, a):
    m = Prg()
    m.x = V()
    f = a * m.x + 3
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        _ = f * bad
    m.cap = f <= 7
    rows(m, [[a]], [4])


@pytest.mark.parametrize("inspect", [True, False])
@example(a=2, b=7, rhs=7)
@example(a=7, b=2, rhs=7)
@cases(a=positive, b=positive, rhs=positive)
def test_f03_m03_inspection_cannot_change_the_solve(inspect, a, b, rhs):
    m = Prg()
    m.x = V()
    m.need = a * m.x >= rhs
    m.cost = inf(m.x)
    row = m.need[0].function
    if inspect:
        assert row.matrix == {0: -a}
    with pytest.raises(TypeError):
        row.A[0] = -b
    rows(m, [[-a]], [-rhs])
    m.need |= b * m.x >= rhs
    rows(m, [[-b]], [-rhs])
    m.opt()
    assert m.obj() == pytest.approx(rhs / b)
    assert m.need[0].matrix == {0: -b}


@cases(a=positive)
def test_f03_coefficient_projection_is_read_only(a):
    m = Prg()
    m.x = V()
    f = a * m.x + m.x
    row = f[0]
    with pytest.raises(TypeError):
        row.matrix[0] = 99
    assert row.matrix == {0: a + 1}


@pytest.mark.parametrize(
    "derive",
    [lambda f: f * 1, lambda f: f / 1, lambda f: f + 0, lambda f: f + 2],
    ids=["mul", "div", "add", "shift"],
)
@cases(n=size, a=positive)
def test_f03_selection_follows_source_but_derivation_captures(derive, n, a):
    m = Prg()
    m.i = I(size=n)
    m.x = V(m.i)
    m.f = 2 * m.x + 1
    view = m.f(m.i[::-1])
    derived = derive(m.f)
    with pytest.raises(TypeError):
        m.f[0].A[0] = a + 2
    m.f |= (a + 2) * m.x(m.i[:1]) + 1
    assert view[n - 1].matrix == {0: a + 2}
    assert derived[0].matrix == {0: 2}
    with pytest.raises(TypeError):
        derived[0].A[0] = a + 3
    assert m.f[0].matrix == {0: a + 2}


@pytest.mark.parametrize("depth", [32, 256, 1024])
def test_f04_deep_chain_preserves_all_occurrences(depth):
    m = Prg()
    m.x = V()
    f = m.x + m.x
    for _ in range(depth - 2):
        f = f + m.x
    m.cap = f <= 3
    rows(m, [[depth]], [3])
    assert m.P[0] == [0] * depth
    assert f[0].eval(2) == 2 * depth
    assert f.latex()


@cases(a=positive, x=number)
def test_f04_explicit_simplification_preserves_source(a, x):
    m = Prg()
    m.x = V()
    f = a * m.x + m.x - m.x + 3
    simplified = f.simplify()
    assert simplified[0].eval(x) == a * x + 3
    assert simplified[0].matrix == {0: a}
    assert f[0].P == [0, 0, 0]


@cases(x=number, y=number)
def test_f05_bind_cancelled_and_repeated_members_once(x, y):
    m = Prg()
    m.x, m.y = V(), V()
    f = m.x - m.x + 3 * m.y
    assert f[0].eval(x, y) == 3 * y
    assert f[0].eval(at={"y": y, "x": x}) == 3 * y
    assert len(f[0].inputs) == 2
    with pytest.raises((TypeError, ValueError)):
        f[0].eval(x, x, y)


@example(values=[3, 5], x=2)
@cases(values=vector, x=number)
def test_f05_grouped_and_named_values(values, x):
    m = Prg()
    m.i = I(size=len(values))
    m.x, m.y, m.demand = V(), V(m.i), T(m.i, _=(0, 10))
    f = m.x + m.y - m.demand
    demand = list(range(1, len(values) + 1))
    expected = [x + v - d for v, d in zip(values, demand)]
    assert f.eval(x, values, mp_values=demand) == expected
    assert (
        f.eval(at={"y": values, "x": x}, mp_values={"demand": demand})
        == expected
    )
    assert len(f.inputs) == 2 and len(f.mp_inputs) == 1
    for invalid in [demand[:-1], None, [float("nan")] * len(values)]:
        with pytest.raises((TypeError, ValueError)):
            f.eval(x, values, mp_values=invalid)
    assert not m.n_solutions


@example(point=3)
@cases(point=number)
def test_f05_finite_formula_extrapolation(point):
    m = Prg()
    m.t = T(_=(0, 2))
    f = 2 * m.t + 3
    assert f.eval(mp_values=point) == 2 * point + 3
    assert not m.n_solutions


@cases(point=number)
def test_f05_fixed_input_cannot_be_reassigned(point):
    m = Prg()
    m.t = T(_=(point, point))
    f = m.t + 2
    assert f.eval() == point + 2
    with pytest.raises(ValueError):
        f.eval(mp_values=point + 1)


@cases(values=vector, point=number)
def test_s01_f05_shared_theta_is_bound_once(values, point):
    m = Prg()
    m.h = I(size=len(values))
    m.x, m.t = V(m.h), T(_=(-2, 5))
    f = sigma(m.x + m.t, m.h)
    assert f.eval(values, mp_values=point) == sum(values) + len(values) * point
    assert len(f.mp_inputs) == 1
