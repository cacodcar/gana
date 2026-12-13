"""Prove exact family recovery on deterministic models above the row budget."""

from copy import deepcopy
from itertools import product

from gana import I, Prg, V, inf, sigma


def test_forced_zero_and_fixed_families_recover_after_column_shift(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.i = I(size=2100)
    m.a, m.b, m.x, m.y = V(m.i), V(m.i), V(m.i), V(m.i)
    m.zeros = m.a + m.b == 0
    m.fixed = m.y == 7
    m.cap = m.x <= 4
    m.use = m.x + 2 * m.b <= 3
    m.cost = inf(sigma(m.a) - sigma(m.x) + 2)
    r = m.crumple(aggressive=True)
    assert r.n_variables == 2100 and r.n_constraints == 2100
    assert r.crumple_report.nonzeros_after == 2100
    assert r.use[7].P == [7]
    assert r.use[7].variables[0] is r.x[7]
    assert r.x[7].n == 7 and m.x[7].n == 4207
    assert r.crumple_report.substitutions[6301] == (7, {})
    r.opt()
    assert r.obj() == -6298
    original = r.recover()
    for name, value in zip(("a", "b", "x", "y"), (0, 0, 3, 7), strict=True):
        assert list(original[name].values()) == [value] * 2100
    assert not m.solutions


def test_copy_elimination_preserves_free_choices_and_bounds():
    m = Prg()
    m.i = I(size=2800)
    m.x, m.copy_x, m.free = V(m.i), V(m.i), V(m.i, nn=False)
    m.alias = m.copy_x == m.x
    m.cap = m.x <= 2
    m.limit = m.copy_x <= 3
    m.cost = inf(sigma(m.x))
    r = m.crumple(aggressive=True)
    assert r.n_variables == 5600 and not r.n_constraints
    assert r.crumple_report.counts["substitution"] == 2800
    v = [1.5] * 2800 + [-3] * 2800
    assert deepcopy(r).crumple_report.restore(v) == [1.5] * 5600 + [-3] * 2800
    assert r.crumple_report.substitutions[2801] == (0, {1: 1})


def test_unsupported_or_impossible_definitions_stay_authoritative():
    m = Prg()
    m.i = I(size=2800)
    m.x, m.y = V(m.i, itg=True), V(m.i, nn=False)
    m.invalid = m.x == 1.5
    m.balance = m.y + m.x == 0
    m.cap = m.x <= 1
    r = m.crumple(aggressive=True)
    assert r.n_constraints == 5600
    assert r.n_variables == m.n_variables
    assert not r.crumple_report.substitutions


def test_zero_literal_constraints_remain_compact_and_recover_all(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.i = I(size=4100)
    m.x, m.y = V(m.i), V(m.i, bnr=True)
    m.zero = m.x == 0
    m.upper = m.y <= 0
    m.cost = inf(sigma(m.x) + 5)
    assert m.zero.function._native_batch.is_run()
    assert m.upper.function._native_batch.is_run()
    r = m.crumple(aggressive=True)
    assert r.n_variables == r.n_constraints == 0
    r.opt()
    assert r.obj() == 5
    assert r.crumple_report.restore([]) == [0] * 8200
    assert list(r.recover()["x"].values()) == [0] * 4100


def test_packed_recovery_is_bijective_on_feasible_binary_assignments():
    m = Prg()
    m.i, m.j = I(size=2), I(size=8193)
    m.pad = V(m.j)
    m.x, m.y, m.z = (V(m.i, bnr=True) for _ in range(3))
    m.fixed = m.pad == 0
    m.link = m.y == m.x
    m.limit = m.x + m.z <= 1
    r = m.crumple(aggressive=True)
    assert r.n_variables == 4
    source = {
        values
        for values in product(range(2), repeat=6)
        if values[:2] == values[2:4]
        and all(values[i] + values[i + 4] <= 1 for i in range(2))
    }
    projected = set()
    for values in product(range(2), repeat=4):
        if all(
            sum(a * values[j] for j, a in row.matrix.items()) <= row.B
            for row in r.cons()
        ):
            recovered = r.crumple_report.restore(values)
            assert recovered[:8193] == [0] * 8193
            projected.add(tuple(recovered[8193:]))
    assert source == projected
