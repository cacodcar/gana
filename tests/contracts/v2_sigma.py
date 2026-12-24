"""S01-S04 and P05. Complete sparse grids and reductions under Gana 2."""

from itertools import product

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, T, V, inf, sigma
from gana.sets.function import F
from gana.symbolic.errors import SymbolicProgramError

from .cases import cases, number, positive, rows, size, vector
from .sigma_test import check_subset, sparse_grid


@pytest.mark.parametrize("mask", range(1, 64))
@pytest.mark.parametrize("scale,offset", [(2, 0), (1, 1), (2, 1)])
def test_s03_literal_sparse_terms(mask, scale, offset):
    check_subset(mask, scale, offset, True)


@pytest.mark.parametrize("literal", [True, False])
@example(scale=2, offset=1)
@cases(scale=positive, offset=st.integers(0, 3))
def test_s03_sparse_optimum(literal, scale, offset):
    m, _ = sparse_grid([3, 0, 2], 2)
    a, b = (scale, offset) if literal else (P(_=scale), P(_=offset))
    m.limit = sigma(a * m.x + b, m.h) <= 7
    m.cost = inf(-m.x[0])
    m.opt()
    assert m.n_solutions == 1
    assert m.x[0].X[0] == pytest.approx((7 - 2 * offset) / scale)
    rows(m, [[scale, scale, 0], [0, 0, scale]], [7 - 2 * offset, 7 - offset])


def check_site_limits(north, south, transpose, form, hours):
    m, pairs = sparse_grid([north, south], hours, transpose, True)
    weights = [2, 3, 5, 7, 11, 13][:hours]
    m.weight = P(m.h, _=weights)
    if form == "weighted":
        m.limit = sigma(m.weight * m.x, m.h) <= m.cap
        a = [
            [-int(i == s) for i in range(2)]
            + [weights[h] * int(i == s) for i, h in pairs]
            for s in range(2)
        ]
        rows(m, a, [0, 0])
        return
    rhs = {"capacity": m.cap, "literal": 10, "parameter": P(_=10)}[form]
    m.limit = m.x <= rhs
    a = []
    for j, (i, _) in enumerate(pairs):
        row = [0] * (2 + len(pairs))
        row[2 + j] = 1
        if form == "capacity":
            row[i] = -1
        a.append(row)
    rows(m, a, [0 if form == "capacity" else 10] * len(a))


forms = ["capacity", "weighted", "literal", "parameter"]


@pytest.mark.parametrize("north,south", list(product(range(1, 8), repeat=2)))
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("form", forms)
def test_p05_s03_shared_sites(north, south, transpose, form):
    check_site_limits(north, south, transpose, form, 3)


@example(hours=2, north=2, south=1, transpose=True, form="weighted")
@cases(
    hours=size,
    north=st.integers(1, 63),
    south=st.integers(1, 63),
    transpose=st.booleans(),
    form=st.sampled_from(forms),
)
def test_p05_s03_generated_sites(hours, north, south, transpose, form):
    limit = 2**hours - 1
    check_site_limits(
        1 + (north - 1) % limit,
        1 + (south - 1) % limit,
        transpose,
        form,
        hours,
    )


@cases(values=vector)
def test_s01_parameter_reduction_returns_data(values):
    m = Prg()
    m.h, m.site = I(size=len(values)), I("north", "south")
    m.p = P(m.site, m.h, _=values + [x + 1 for x in values])
    total = sigma(m.p, m.h)
    assert isinstance(total, P) and list(total.map) == [(i,) for i in m.site]
    assert list(total) == [sum(values), sum(values) + len(values)]
    assert float(sigma(m.p)) == 2 * sum(values) + len(values)


@cases(n=size)
def test_s01_symbolic_sum_requires_instantiation(n):
    m = Prg()
    m.h = I(size=n)
    m.p = P(m.h, sym=True)
    total = sigma(m.p)
    assert isinstance(total, P) and total.sym
    m.cost = inf(total)
    with pytest.raises(SymbolicProgramError):
        m.opt()


@cases(n=size)
def test_s01_sum_of_theta_uses_original_columns(n):
    m = Prg()
    m.h = I(size=n)
    m.t, m.x = T(m.h, _=(0, 3)), V()
    total = sigma(m.t)
    assert isinstance(total, F)
    m.need = m.x >= total
    rows(m, [[-1]], [0], [[-1] * n])


@cases(n=size)
def test_s02_ambiguous_axis_requires_position(n):
    m = Prg()
    m.i = I(size=n)
    m.x = V(m.i, m.i)
    with pytest.raises(ValueError):
        sigma(m.x, m.i)
    assert m.n_constraints == 0


@pytest.mark.parametrize("partial", [True, False])
@cases(n=size)
def test_s03_empty_sum_differs_from_absent_groups(n, partial):
    m = Prg()
    m.i, m.j = I(size=n), I(size=2)
    m.x = V(m.i, m.j)
    empty = m.x(m.i[:0], m.j)
    if partial:
        result = sigma(empty, m.j)
        assert len(result) == 0 and len(result.index) == 1
    else:
        result = sigma(empty)
        assert isinstance(result, F)
        m.need = result >= 1
        rows(m, [[0] * (2 * n)], [-1])


@cases(value=number)
def test_s01_singleton_is_a_derived_expression(value):
    m = Prg()
    m.x = V()
    m.f = 2 * m.x + value
    total = sigma(m.f)
    with pytest.raises(TypeError):
        m.f[0].A[0] = 3
    m.f |= 3 * m.x + value
    m.cap = total <= 5
    rows(m, [[2]], [5 - value])
