"""P07, T02, V03, F03, C05 and M01-M03. Edits that share dependencies."""

import warnings

import pytest
from hypothesis import example
from hypothesis import strategies as st

from gana import I, P, Prg, T, V, inf, sigma

from .cases import cases, columns, positive, rows


@pytest.mark.parametrize(
    "kind", ["index", "price", "x", "theta", "formula", "limit"]
)
def test_m01_whole_family_redeclaration_requires_opt_in(kind):
    m = Prg()
    m.site = I("north", "south")
    m.base = V(m.site)
    make = {
        "index": lambda: I("west"),
        "price": lambda: P(m.site, _=[3, 7]),
        "x": lambda: V(m.site),
        "theta": lambda: T(m.site, _=(0, 1)),
        "formula": lambda: 2 * m.base + 3,
        "limit": lambda: m.base <= 4,
    }
    setattr(m, kind, make[kind]())
    before = getattr(m, kind)
    names = list(m.names)
    counts = (m.n_variables, m.n_thetas, m.n_constraints)
    with pytest.raises((ValueError, TypeError, AttributeError)):
        setattr(m, kind, make[kind]())
    assert getattr(m, kind) is before
    assert list(m.names) == names
    assert (m.n_variables, m.n_thetas, m.n_constraints) == counts


@pytest.mark.parametrize("symbolic", [True, False])
@cases(k=positive)
def test_f03_m01_function_aliases_have_independent_names(symbolic, k):
    m = Prg(overwrite=True)
    m.x = V()
    m.p = P(sym=True) if symbolic else P(_=3)
    m.original = m.p * m.x + 1
    m.alt = m.original
    with pytest.warns(Warning):
        m.alt = k * m.x + 2
    m.first = m.original <= 8
    m.second = m.alt <= 8
    instance = m.instantiate(p=3) if symbolic else m
    rows(instance, [[3], [k]], [7, 6])


@pytest.mark.parametrize("merge", [True, False])
@cases(new=positive)
def test_p07_warning_aborts_data_changes_and_growth(merge, new):
    m = Prg() if merge else Prg(overwrite=True)
    m.site = I("north", "south", "east")
    m.price = P(m.site[:2], _=[2, 3])
    m.alias = m.price
    m.x = V(m.site[:2])
    m.need = sigma(m.x) == 1
    m.cost = inf(sigma(m.x * m.price))
    m.opt()
    before = m.price
    with warnings.catch_warnings(), pytest.raises(Warning):
        warnings.simplefilter("error")
        incoming = P(m.site[1:], _=[new + 3, new])
        if merge:
            m.price |= incoming
        else:
            m.price = incoming
    assert before is m.alias is m.price
    assert list(m.price) == [2, 3] and list(m.price.map) == [
        (m.north,),
        (m.south,),
    ]
    assert m.C == [2, 3] and m.obj() == 2 and m.n_solutions == 1


@cases(k=positive)
def test_v03_incompatible_growth_does_not_allocate_columns(k):
    m = Prg()
    m.site = I("north", "south", "east")
    m.x = V(m.site[:2], itg=True)
    m.cap = m.x <= k
    m.x |= V(m.north, itg=True)
    with pytest.raises((ValueError, TypeError)):
        m.x |= V(m.east, bnr=True)
    m.y = V()
    assert columns(m.x) == [0, 1] and m.y[0].n == 2
    rows(m, [[1, 0, 0], [0, 1, 0]], [k, k])


# The reference table is indexed by site and updated once per operation.
edit = st.tuples(st.sampled_from(["north", "south"]), positive, st.booleans())


@example(edits=[("north", 5, True), ("south", 4, False), ("north", 3, True)])
@cases(edits=st.lists(edit, min_size=1, max_size=7))
def test_c05_m03_generated_merge_and_rollback_sequences(edits):
    m = Prg()
    m.site = I("north", "south")
    m.x = V(m.site)
    m.cap = m.x <= 10
    m.bill = inf(-sigma(m.x))
    reference = {"north": 10, "south": 10}
    history = []
    for name, value, commit in edits:
        incoming = m.x(getattr(m, name)) <= value
        if commit:
            with pytest.warns(Warning):
                m.cap |= incoming
            reference[name] = value
        else:
            with warnings.catch_warnings(), pytest.raises(Warning):
                warnings.simplefilter("error")
                m.cap |= incoming
        expected = list(reference.values())
        rows(m, [[1, 0], [0, 1]], expected)
        m.opt()
        history.append(expected)
        assert m.n_solutions == len(history)
        assert [list(m.X[j]) for j in range(len(history))] == history
        assert m.obj() == -sum(expected)
