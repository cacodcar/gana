"""Cross-check whole-family replacement and edits of live program rows."""

import warnings

import pytest

from gana import I, P, Prg, T, V, inf, sigma, sup


def test_merged_limits_retain_aliases_and_two_native_owners():
    """An incoming row uses a different variable in the same coordinate."""
    m = Prg()
    m.site = I("north", "south", "west")
    m.x, m.y = V(m.site), V(m.site)
    m.cap = m.x(m.site[:2]) <= 4
    m.original = m.cap
    incoming = 2 * m.y(m.site[1:]) <= [6, 8]
    with pytest.warns(UserWarning, match="1 row"):
        m.cap |= incoming
    assert "_legacy_cache" not in vars(m.cap.function)
    assert "_native_rows" not in vars(m.original.function)
    assert m.B == [4, 6, 8, 4, 4]
    assert m.A == m.A_sparse.toarray().tolist()
    assert m.A[1] == [0, 0, 0, 0, 2, 0]
    assert m.A[2] == [0, 0, 0, 0, 0, 2]
    assert m.A[4] == [0, 1, 0, 0, 0, 0]
    m.goal = sup(m.x[0] + m.x[1] + m.y[1] + m.y[2])
    m.opt()
    assert m.obj() == 15


def test_replace_variable_requires_refresh_and_preserves_history():
    """An earlier optimum cannot migrate to a new key with the same ID."""
    m = Prg(overwrite=True)
    m.site = I("north", "south")
    m.x = V(m.north)
    m.alias = m.x
    m.cap = m.x <= 2
    m.cost = inf(-m.x)
    m.opt()
    north, first = m.x[0], m.solution
    with pytest.warns(UserWarning, match="Omitted"):
        m.x = V(m.south, itg=True)
    assert m.x is m.alias and m.x[0].n == 0
    assert m.x[0].itg and not m.x[0].X
    assert first(north)["values"] == 2
    with pytest.raises(KeyError):
        first(m.x[0])
    with pytest.raises(ValueError):
        m.opt()
    with pytest.warns(UserWarning):
        m.cap = m.x <= 5.5
    with pytest.raises(ValueError):
        _ = m.C
    m.cost = inf(-m.x)
    m.opt()
    assert list(m.X[0]) == [2] and list(m.X[1]) == [5]
    assert north.X == {0: 2} and m.x[0].X == {1: 5}
    assert m.solution(m.x[0])["values"] == 5
    with pytest.raises(KeyError):
        m.solution(north)


@pytest.mark.parametrize("kind", ["index", "parameter", "variable", "theta"])
def test_owner_warnings_abort_before_replacement(kind):
    m = Prg(overwrite=True)
    m.site = I("north", "south")
    factories = {
        "index": lambda: I("west"),
        "parameter": lambda: P(m.site, _=[1, 2]),
        "variable": lambda: V(m.site),
        "theta": lambda: T(m.site, _=(1, 4)),
    }
    make = factories[kind]
    m.target = make()
    original = m.target
    before = list(m.names), m.n_variables, m.n_thetas
    with warnings.catch_warnings(), pytest.raises(UserWarning):
        warnings.simplefilter("error")
        m.target = make()
    assert m.target is original
    assert before == (m.names, m.n_variables, m.n_thetas)


def test_swap_parameter_domain_and_keep_prior_cost():
    m = Prg(overwrite=True)
    m.site = I("north", "south")
    m.price = P(m.site, _=[2, 5])
    m.alias = m.price
    m.x = V(m.site)
    m.bill = inf(sigma(m.price * m.x))
    old = m.price
    with pytest.warns(UserWarning):
        m.price = P(m.south, _=8)
    assert m.C == [2, 5] and list(old) == [2, 5]
    assert m.alias is m.price and list(m.price) == [8]
    assert m.n_parameter_sets == 1
    m.bill = inf(m.price * m.x(m.south))
    assert m.C == [0, 8]


def test_interleaved_replacement_preserves_unrelated_columns():
    m = Prg(overwrite=True)
    m.site = I("north", "south", "west")
    m.x, m.y = V(m.north), V()
    m.x |= V(m.south)
    m.fixed = m.y == 3
    with pytest.warns(UserWarning):
        m.x = V(m.site, bnr=True)
    assert [v.n for v in m.x] == [0, 2, 3]
    assert [v.n for v in m.variables] == list(range(4))
    assert m.y[0] is m.variables[1]
    assert m.A == [[0, 1, 0, 0]]
    with pytest.warns(UserWarning):
        m.x = V(m.west)
    assert [v.n for v in m.variables] == [0, 1]
    assert m.A == [[0, 1]]


def test_replacing_axis_retains_shared_members():
    m = Prg(overwrite=True)
    m.a, m.b = I("north", "south"), I("south", "east")
    old = m.a
    with pytest.warns(UserWarning):
        m.a = I("south", "west")
    assert old not in m.south.parent
    assert m.south.parent == [m.b, m.a]
    assert m.south.pos == [0, 0]
    assert m.a[0] is m.b[0] and m.a[1] is m.west


def test_replacing_theta_requires_rebinding_the_relation():
    m = Prg(overwrite=True)
    m.x, m.t = V(), T(_=(1, 4))
    m.limit = m.x <= m.t
    with pytest.warns(UserWarning):
        m.t = T(_=(2, 6))
    with pytest.raises(ValueError):
        _ = m.F
    with pytest.warns(UserWarning):
        m.limit = m.x <= m.t
    assert m.F == [[1]] and m.CrB == [6, -2]


def test_symbolic_replay_keeps_shared_formula_and_source():
    m = Prg()
    m.i = I(size=2)
    m.x, m.p = V(m.i), P(m.i, sym=True)
    m.net = m.x * m.p + 2
    m.duplicate = m.net
    m.total = sigma(m.net) <= 15
    m.cost = inf(-sigma(m.duplicate))
    bound = m.instantiate(p=[2, 5])
    assert bound.net is bound.duplicate and m.is_symbolic
    assert bound.A == [[2, 5]] and bound.B == [11]
    assert bound.C == [-2, -5] and bound.cost.constant == -4


def test_explicit_singleton_can_join_a_growing_index():
    """An Energia component and its collection share one coordinate."""
    m = Prg()
    m.fuel = I("fuel")
    m.resources = I()
    m.resources |= m.fuel
    m.resources |= I("power", "fuel")
    assert m.resources[0] is m.fuel and m.resources[1] is m.power
    assert m.fuel.parent == [m.resources] and m.fuel.pos == [0]
    m.x = V(m.resources)
    m.consume = m.x(m.fuel) <= 10
    assert m.A == [[1, 0]]


def test_editing_a_merged_row_after_projection_refreshes_both_matrices():
    m = Prg()
    m.h = I(size=2)
    m.x = V(m.h)
    m.cap = m.x <= 5
    with pytest.warns(UserWarning):
        m.cap |= 2 * m.x(m.h[0]) <= 4
    row = m.cap[0].function
    assert row.matrix == {0: 2}
    with pytest.raises(TypeError):
        row.A[0] = 4
    with pytest.warns(UserWarning):
        m.cap |= 4 * m.x(m.h[0]) <= 4
    assert m.cap[0].matrix == {0: 4}
    assert m.A == m.A_sparse.toarray().tolist() == [[4, 0], [0, 1]]
    m.cost = sup(sigma(m.x))
    m.opt()
    assert list(m.X[0]) == [1, 5]


def test_parameter_batch_warns_once_and_keeps_existing_coefficients():
    m = Prg()
    m.h = I(size=4)
    m.x = V(m.h)
    m.rate = P(m.h, _=[2, 3, 4, 5])
    m.cost = inf(sigma(m.rate * m.x))
    with pytest.warns(UserWarning, match="rate") as notices:
        m.rate |= P(m.h, _=[1, 2, 3, 4])
    assert len(notices) == 1
    assert list(m.rate) == [1, 2, 3, 4]
    assert m.C == [2, 3, 4, 5]


def test_unsafe_shrink_is_rejected_before_retiring_columns():
    m = Prg(overwrite=True)
    m.h = I(size=2)
    m.x, m.y = V(m.h), V()
    m.goal = inf(sigma(m.x) + 4 * m.y)
    before = m.x
    with pytest.raises(ValueError, match="moving unrelated columns"):
        m.x = V(m.h[0])
    assert m.x is before and m.y[0].n == 2
    assert m.C == [1, 1, 4]


def test_reverse_merge_keeps_native_rows_and_distinct_owner_slots():
    m = Prg()
    m.h = I(size=128)
    m.x, m.y = V(m.h), V(m.h)
    m.cap = 3 * m.x <= 7
    previous = m.cap
    incoming = 5 * m.y(m.h[::-2]) <= 11
    with pytest.warns(UserWarning, match="64 row"):
        m.cap |= incoming
    matrix = m.A_sparse
    assert matrix.shape == (128, 256) and matrix.nnz == 128
    assert list(matrix.indices) == [n + 128 * (n % 2) for n in range(128)]
    assert list(matrix.data) == [3, 5] * 64
    assert m.B == [7, 11] * 64
    for root in (previous, incoming, m.cap):
        state = vars(root.function)
        assert "_native_batch" in state
        assert "_legacy_cache" not in state and not state.get("_native_rows")
