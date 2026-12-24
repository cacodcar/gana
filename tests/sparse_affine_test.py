"""Numerical checks across the native and exposed sparse expression paths."""

import pytest

from gana import I, P, Prg, T, V, sigma, sup


@pytest.mark.parametrize("literal", [False, True])
def test_sparse_rows_before_and_after_inspection(literal):
    """The absent site never contributes a term, row or constant."""
    m = Prg()
    m.s, m.h = I("north", "middle", "south"), I(size=2)
    x = V(m.s, m.h)
    for key in [(m.middle, m.h[0]), (m.middle, m.h[1]), (m.south, m.h[0])]:
        del x.map[key]
    m.x = x
    a, b = (2, 1) if literal else (P(_=2), P(_=1))
    costs = sigma(a * m.x + b, m.h)
    assert "_legacy_cache" not in vars(costs)
    assert [r.matrix for r in costs] == [{0: 2, 1: 2}, {2: 2}]
    m.limit = costs <= 7
    assert m.A_sparse.toarray().tolist() == m.A == [[2, 2, 0], [0, 0, 2]]
    assert m.B == [5, 6]
    m.goal = sup(m.x[0])
    m.opt()
    assert m.x[0].X[0] == pytest.approx(2.5)


def test_transposed_sparse_projection_reuses_capacity():
    """South occurs first in the sparse input but second in the site index."""
    m = Prg()
    m.h, m.s = I(size=2), I("north", "south")
    m.cap = V(m.s)
    x = V(m.h, m.s)
    del x.map[m.h[0], m.north]
    m.x = x
    m.limit = m.x <= m.cap
    m.cost = sigma(P(m.h, _=[5, 2]) * m.x, m.h) <= m.cap
    assert m.A == [
        [0, -1, 1, 0, 0],
        [-1, 0, 0, 1, 0],
        [0, -1, 0, 0, 1],
        [-1, 0, 0, 2, 0],
        [0, -1, 5, 0, 2],
    ]
    assert m.A_sparse.toarray().tolist() == m.A


def test_shared_bound_snapshot_and_generated_names():
    """A named bound is inspectable and a colliding name consumes no IDs."""
    m = Prg()
    m.h, m.d = I(size=2), I(size=2)
    m.cap = P(m.h, _=[2, 3])
    m.x = V(m.d, m.h, ub=m.cap)
    m.cap._[0] = 12
    assert m.names_constraint_sets == ["x_ub"]
    assert m.B == [2, 3, 2, 3]
    m.y_lb = V()
    with pytest.raises(ValueError):
        m.y = V(lb=1)
    assert m.n_variables == 5 and not hasattr(m, "y")
    m.goal = sup(sigma(m.x))
    m.opt()
    assert m.x.output(aslist=True) == [2, 3, 2, 3]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lb": [2, 3], "ub": 2},
        {"lb": 1.2, "ub": 1.9, "itg": True},
        {"lb": 2, "bnr": True},
        {"ub": [3]},
        {"ub": [1, float("nan")]},
    ],
)
def test_bad_bound_never_installs_part_of_a_family(kwargs):
    m = Prg()
    m.h = I(size=2)
    with pytest.raises(ValueError):
        m.x = V(m.h, **kwargs)
    assert m.n_variables == m.n_constraints == 0


def test_theta_binding_and_read_only_projection():
    """Scaling keeps one theta owner even in a reduced expression."""
    m = Prg()
    m.h = I(size=2)
    m.x, m.t = V(m.h), T(_=(1, 4))
    f = sigma(m.x + m.x - 2 * m.t)
    assert f.eval(at={"x": [3, 5]}, mp_values={"t": 2}) == 8
    assert m.n_thetas == 1
    with pytest.raises(TypeError):
        f[0].matrix[1] = 7
    assert f[0].matrix == {0: 2, 1: 2}


def test_edit_before_shared_projection():
    """Once a coefficient is exposed the broadcast still follows site IDs."""
    m = Prg()
    m.h, m.s = I(size=2), I("north", "south")
    m.cap = V(m.s)
    staged = V(m.h, m.s)
    del staged.map[m.h[0], m.north]
    m.x = staged
    f = 2 * m.x + 3
    with pytest.raises(TypeError):
        f[0].A[0] = 7
    m.f = f
    m.f |= 7 * m.x(m.h[0], m.s[1]) + 3
    f = m.f
    m.limits = f <= m.cap
    assert m.A == [[0, -1, 7, 0, 0], [-1, 0, 0, 2, 0], [0, -1, 0, 0, 2]]
    assert m.B == [-3, -3, -3]
