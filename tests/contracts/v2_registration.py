"""I05, P07, V03, T02, C05 and M01-M03. Transactional declarations."""

import warnings
from itertools import product

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, T, V, inf, sigma, sup

from .cases import cases, columns, labels, number, positive, rows, size

batch = st.lists(labels, max_size=4)


def check_extensions(initial, batches):
    m = Prg()
    m.site = I(*initial)
    m.other = I("north", "west")
    owner = m.site
    m.x = V(m.site)
    expected = list(initial)
    for incoming in batches:
        expected = list(dict.fromkeys([*expected, *incoming]))
        m.site |= I(*incoming)
        assert m.site is owner
        assert list(m.site.members) == expected
        assert len(m.site) == len(expected)
        assert columns(m.x) == list(range(len(initial)))
        for j, name in enumerate(expected):
            member = getattr(m, name)
            assert m.site[j] is member
            assert [
                p
                for parent, p in zip(member.parent, member.pos)
                if parent is m.site
            ] == [j]
    assert m.other[0] is m.north and m.other[1] is m.west


@example(initial=["north"], first=["west", "west"], second=["west"])
@cases(initial=st.lists(labels, unique=True), first=batch, second=batch)
def test_i05_merge_is_ordered_idempotent_and_local(initial, first, second):
    check_extensions(initial, [first, second, first, second])


@pytest.mark.parametrize("n", [0, 1, 2])
def test_i05_all_two_batch_extensions(n):
    names = ["north", "south", "west"]
    batches = [b for k in range(3) for b in product(names, repeat=k)]
    for first, second in product(batches, repeat=2):
        check_extensions(names[:n], [first, second, first, second])


@pytest.mark.parametrize("left,right", list(product(range(3), repeat=2)))
def test_i03_registered_name_is_the_set_key(left, right):
    m = Prg()
    m.source = I("2")
    choices = [2, "2", m.source[0]]
    m.left, m.right = I(choices[left]), I(choices[right])
    m.common, m.either = m.left & m.right, m.left | m.right
    m.diff, m.exclusive = m.left - m.right, m.left ^ m.right
    assert len(m.common) == len(m.either) == 1
    assert m.common[0] is m.either[0] is m.source[0]
    assert len(m.diff) == len(m.exclusive) == 0


@cases(n=size, k=size)
def test_v03_interleaved_growth_keeps_earlier_columns(n, k):
    m = Prg()
    m.first = I(*(f"a{j}" for j in range(n)))
    m.second = I(*(f"b{j}" for j in range(k)))
    m.x = V(m.first, itg=True)
    m.alias = m.x
    prior = m.x(m.first[::-1])
    total = sigma(m.x)
    m.y = V(m.second)
    for _ in range(2):
        m.x |= V(m.second, itg=True)
        assert m.alias is m.x
        assert columns(m.x) == [*range(n), *range(n + k, n + 2 * k)]
        assert all(x.itg for x in m.x)
        assert columns(prior) == list(reversed(range(n)))
        assert columns(m.y) == list(range(n, n + k))
    m.before = total <= 10
    m.after = sigma(m.x) <= 10
    rows(m, [[1] * n + [0] * (2 * k), [1] * n + [0] * k + [1] * k], [10, 10])


@cases(value=number)
def test_t02_overlap_preserves_interval_and_identity(value):
    m = Prg()
    m.site = I("north", "south", "east")
    m.t = T(m.site[:2], _=(value, value + 2))
    first, second = m.t
    m.x = V()
    m.need = m.x >= m.t[1]
    m.t |= T(m.site[1:], _=[(value, value + 2), (4, 6)])
    assert m.t[0] is first and m.t[1] is second
    assert m.CrB == [value + 2, -value] * 2 + [6, -4]
    rows(m, [[-1]], [0], [[0, -1, 0]])


@example(new=7, east=11)
@cases(new=number, east=positive)
def test_p07_merge_by_key_preserves_old_selection_and_cost(new, east):
    m = Prg()
    m.site = I("north", "south", "east")
    m.price = P(m.site[:2], _=[2, 3])
    m.alias = m.price
    old = m.price(m.south)
    m.x = V(m.site[:2])
    m.cost = inf(sigma(m.price * m.x))
    with pytest.warns(Warning):
        m.price |= P(m.site[1:], _=[new, east])
    assert m.alias is m.price
    assert list(m.price) == [2, new, east]
    assert list(m.price.map) == [(s,) for s in m.site]
    assert list(old) == [3] and list(m.price(m.south)) == [new]
    assert m.C == [2, 3]
    m.revised = inf(sigma(m.price(m.site[:2]) * m.x))
    assert m.C == [2, new]


@pytest.mark.parametrize("name", ["C", "obj", "opt", "output", "n_variables"])
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("symbolic", [False, True])
def test_m01_protected_names_are_atomic(name, overwrite, symbolic):
    m = Prg(overwrite=True) if overwrite else Prg()
    if symbolic:
        m.p = P(sym=True)
    m.x = V()
    before = list(m.names)
    with pytest.raises((AttributeError, TypeError, ValueError)):
        setattr(m, name, V())
    assert list(m.names) == before
    m.y = V()
    assert columns(m.variables) == [0, 1]
    assert m.y[0].n == 1 and callable(m.opt)


@pytest.mark.parametrize("name", ["output", "obj", "C", "x"])
def test_m01_generated_name_collision_rolls_back(name):
    m = Prg()
    m.x = V()
    before = list(m.names)
    with pytest.raises((AttributeError, TypeError, ValueError)):
        m.sites = I("north", name)
    assert not hasattr(m, "north") and not hasattr(m, "sites")
    assert list(m.names) == before and m.n_variables == 1


def capped(overwrite=False):
    m = Prg(overwrite=True) if overwrite else Prg()
    m.site = I("north", "south")
    m.x = V(m.site)
    m.limit = m.x <= 10
    m.goal = sup(sigma(m.x))
    return m


@pytest.mark.parametrize("overwrite", [False, True])
@cases(value=positive)
def test_m01_reassignment_cannot_change_kind(overwrite, value):
    m = capped(overwrite)
    before = m.limit
    with pytest.raises(TypeError):
        m.limit = m.x + value
    assert m.limit is before
    rows(m, [[1, 0], [0, 1]], [10, 10])
    m.opt()
    assert list(m.X[0]) == [10, 10]


@cases(value=positive)
def test_m01_default_rejects_redeclaration(value):
    m = capped()
    with pytest.raises((TypeError, ValueError, AttributeError)):
        m.limit = m.x(m.north) <= value
    rows(m, [[1, 0], [0, 1]], [10, 10])


@pytest.mark.parametrize("merge", [True, False])
@example(value=5)
@cases(value=positive)
def test_c05_m03_merge_vs_full_overwrite(merge, value):
    m = capped(not merge)
    with pytest.warns(Warning) as caught:
        if merge:
            m.limit |= m.x(m.north) <= value
        else:
            m.limit = m.x(m.north) <= value
    assert len(caught) == 1
    if not merge:
        rows(m, [[1, 0]], [value])
        assert not m.x[1].cons_by
        return
    rows(m, [[1, 0], [0, 1]], [value, 10])
    m.site |= I("east")
    assert m.n_variables == m.n_constraints == 2
    m.x |= V(m.east)
    assert m.n_variables == 3 and m.n_constraints == 2
    m.limit |= m.x(m.east) <= 20
    rows(m, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [value, 10, 20])


@pytest.mark.parametrize("merge", [True, False])
@cases(value=positive)
def test_m03_warning_as_error_preserves_every_view(merge, value):
    m = capped(not merge)
    m.opt()
    prior = m.limit
    solution, formulation = m.solution, m.formulation
    links = [tuple(map(id, v.cons_by)) for v in m.x]
    names = list(m.names)
    rows(m, [[1, 0], [0, 1]], [10, 10])
    with warnings.catch_warnings(), pytest.raises(Warning):
        warnings.simplefilter("error")
        if merge:
            m.limit |= m.x(m.north) <= value
        else:
            m.limit = m.x(m.north) <= value
    assert m.limit is prior and list(m.names) == names
    assert [tuple(map(id, v.cons_by)) for v in m.x] == links
    assert m.solution is solution and m.formulation is formulation
    assert m.n_solutions == 1 and list(m.X[0]) == [10, 10]
    rows(m, [[1, 0], [0, 1]], [10, 10])
    m.opt()
    assert list(m.X[1]) == [10, 10]


@pytest.mark.parametrize("reverse", [False, True])
@example(cap=3)
@cases(cap=positive)
def test_m01_c05_alias_replacement_is_independent(cap, reverse):
    m = Prg(overwrite=True)
    m.x = V()
    m.cap = m.x <= cap
    m.alt = m.cap
    m.goal = sup(m.x)
    first, second = ("cap", "alt") if reverse else ("alt", "cap")
    for key, new, want in [(first, cap + 5, cap), (second, cap + 1, cap + 1)]:
        with pytest.warns(Warning):
            setattr(m, key, m.x <= new)
        m.opt()
        assert m.x[0].X[m.n_solutions - 1] == want


@pytest.mark.parametrize(
    "size,reverse,read",
    list(
        product(
            range(1, 5),
            [False, True],
            ["none", "dense", "sparse", "row", "matrix", "solve"],
        )
    ),
)
def test_m03_recompile_after_replacement(size, reverse, read):
    m = Prg(overwrite=True)
    m.h = I(size=4)
    m.x = V(m.h)
    original = [3, 5, 7, 9]
    m.limits = 2 * m.x <= original
    m.fix = m.x[2] == 1
    m.cost = inf(sigma(m.x) + 5)
    if read == "solve":
        m.opt()
    elif read != "none":
        _ = {
            "dense": lambda: m.A,
            "sparse": lambda: m.A_sparse,
            "row": lambda: m.limits[0],
            "matrix": lambda: m.limits[0].matrix,
        }[read]()
    order = list(range(size))
    if reverse:
        order.reverse()
    selected = m.h[:size]
    window = selected[::-1] if reverse else selected
    for ids, a, b in [(order, 3, [8] * size), (list(range(4)), 2, original)]:
        with pytest.warns(Warning):
            if a == 3:
                m.limits = a * m.x(window) <= 8
            else:
                m.limits = a * m.x <= original
        expected = [[a * int(i == j) for j in range(4)] for i in ids]
        rows(m, [*expected, [0, 0, 1, 0]], [*b, 1])
        assert m.eqcons(n=True) == [len(ids)]
        m.opt()
        assert list(m.X[m.n_solutions - 1]) == [0, 0, 1, 0]
