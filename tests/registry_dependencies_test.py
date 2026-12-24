"""An expression keeps its owners even when new columns reuse old numbers."""

import pytest

from gana import I, Prg, T, V, inf, sigma


def test_equal_width_replacement_invalidates_reuse_only_after_commit():
    p = Prg(overwrite=True)
    p.h = I(size=3)
    p.x = V(p.h)
    p.y = V()
    p.cap = p.y <= 8
    p.cost = inf(p.y)
    with p.reuse():
        source = p._compile_constraints()
        assert p._compile_constraints() is source
        with pytest.warns(UserWarning):
            p.x = V(p.h, itg=True)
        current = p._compile_constraints()
        assert current is not source
        assert current.parts() == source.parts()
        assert p._compile_constraints() is current


def test_replacing_an_interval_rejects_old_references_until_rebound():
    p = Prg(overwrite=True)
    p.hour = I(size=2)
    p.x = V(p.hour)
    p.y = V(p.hour)
    p.t = T(p.hour, _=(1, 3))
    p.limit = p.x - p.t + (2 * p.y + p.t) <= 5
    p.bill = inf(sigma(p.x + p.y))
    old = p.limit.function
    owners = old._native_owners
    assert len(owners) == 3
    assert p.variables.covers(p.thetas, owners)
    assert p.F == [[0, 0], [0, 0]]
    with pytest.warns(UserWarning):
        p.t = T(p.hour, _=(0, 2))
    assert not p.variables.covers(p.thetas, owners)
    with pytest.raises(ValueError, match="replaced"):
        _ = p.A_sparse
    with pytest.warns(UserWarning):
        p.limit = p.x + 2 * p.y <= p.t
    assert p.F == [[1, 0], [0, 1]]
    assert p.C == [1, 1, 1, 1]


def test_price_dependency_guard_does_not_materialize_members():
    p = Prg(overwrite=True)
    p.hour = I(size=8)
    p.x = V(p.hour)
    p.cost = V()
    p.t = T(_=(1, 3))
    p.add_price(p.cost, p.x[-1], p.t)
    owners = p.x._symbol_storage
    before = set(owners.states)
    with pytest.raises(ValueError, match="registered price"):
        p.x = V(p.hour)
    assert set(owners.states) == before
