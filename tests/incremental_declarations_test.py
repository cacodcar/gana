"""Check whole registered revisions across edits to both column spaces."""

from unittest.mock import Mock

import numpy as np
import pytest

from gana import I, P, Prg, T, V, inf, sigma
from gana.backends.native import registration
from gana.storage.parameters import ParameterMap

from .objective_copy_test import roundtrip


def forbid_rebuild(monkeypatch):
    """Reject replay, including a replay deferred until the next read."""
    monkeypatch.setattr(
        registration, "_install", Mock(side_effect=AssertionError("replay"))
    )


def test_only_new_runs_and_rows_after_theta(monkeypatch):
    """Count source visits independently of final matrix agreement."""
    p = Prg()
    p.t = T(_=(0, 1))
    forbid_rebuild(monkeypatch)
    rows = Mock(wraps=registration._source)
    domains = Mock(wraps=registration._domain)
    monkeypatch.setattr(registration, "_source", rows)
    monkeypatch.setattr(registration, "_domain", domains)
    for i in range(64):
        setattr(p, f"x{i}", V())
        setattr(p, f"cap{i}", getattr(p, f"x{i}") <= i + 1)
    p.floor = p.x0 >= p.t
    p.goal = inf(3 * p.x0 + 2)
    assert rows.call_count == 65
    assert domains.call_count == 64
    np.testing.assert_array_equal(p.A, np.vstack((np.eye(64), -np.eye(64)[0])))
    assert p.B == [*range(1, 65), 0]
    assert p.C == [3] + [0] * 63
    assert p.F == [[0]] * 64 + [[-1]]


def test_anonymous_and_explicit_theta_edits(monkeypatch):
    """Insert before an equality and replace a mask in a compiled slot."""
    p = Prg(overwrite=True)
    p.x = V()
    p.t = T(_=(0, 1))
    p.first = p.x == p.t
    p.cap = p.x <= 5
    assert p.F == [[0], [1]]
    before = p._numerical_model.projection()
    forbid_rebuild(monkeypatch)
    p.s = T(_=(1, 4))
    p.low = p.x >= T(_=(2, 3))
    with pytest.warns(UserWarning):
        p.cap = 2 * p.x <= 3 * p.s
    assert p.A == [[2], [-1], [1]]
    assert p.F == [[0, 3, 0], [0, 0, -1], [1, 0, 0]]
    p.goal = inf(4 * p.x)
    assert p.C == [4]
    assert p.F == [[0, 3, 0], [0, 0, -1], [1, 0, 0]]
    assert before[2].dense() == [[0], [1]]


def test_parameter_update_preserves_reentrant_write(monkeypatch):
    """An accepted inner write invalidates a staged outer merge."""
    p = Prg()
    p.i = I(size=3)
    p.d = P(p.i, _=[1, 2, 3], mutable=True)
    snapshot = p.d(p.i[::-1])
    monkeypatch.setattr(
        Prg,
        "_warn_overwrites",
        staticmethod(lambda *_: p.d.map.update({(p.i[1],): 8})),
    )
    with pytest.raises(RuntimeError, match="changed"):
        p.d |= P(p.i, _=[7, 7, 7])
    assert list(p.d) == [1, 8, 3]
    assert list(snapshot) == [3, 2, 1]


def test_native_parameter_merge_keeps_prior_coordinates(monkeypatch):
    """Repeated keys replace in place and a new key receives the next ID."""
    p = Prg()
    p.i, p.j = I("a", "b"), I("b", "c")
    p.d = P(p.i, _=[1, 2], mutable=True)
    p.x = V(p.i)
    p.goal = inf(sigma(p.d * p.x))
    old = p.d._
    monkeypatch.setattr(
        ParameterMap, "copy", Mock(side_effect=AssertionError("full map"))
    )
    with pytest.warns(UserWarning, match="1 value"):
        p.d |= P(p.j, _=[8, 5])
    assert list(old) == [1, 2]
    assert list(p.d._) == [1, 8, 5]
    assert p.C == [1, 2]
    with pytest.raises(ValueError):
        p.d.map.update({(p.a,): 6, (p.b,): float("nan")})
    assert list(p.d._) == [1, 8, 5]


@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_growth_and_owner_replacement(method):
    """A fresh registry with reused columns must invalidate old equations."""
    p = Prg(overwrite=True)
    p.i, p.j = I("a", "b"), I("b", "c")
    p.x, p.t = V(p.i, mutable=True), T(p.i, _=(1, 2), mutable=True)
    p.row = p.x >= p.t
    p.x |= V(p.j)
    p.t |= T(p.j, _=(0, 3))
    q = roundtrip(p, method)
    assert q.F == [[-1, 0, 0], [0, -1, 0]]
    assert q.A == q.F
    with pytest.warns(UserWarning):
        q.t = T(q.i, _=(3, 4))
    with pytest.raises(ValueError, match="replaced"):
        _ = q.A
    with pytest.warns(UserWarning):
        q.row = q.x(q.i) >= 2 * q.t
    assert q.F == [[-2, 0], [0, -2]]
    assert p.F == [[-1, 0, 0], [0, -1, 0]]


def test_partial_binding_merge_detaches_the_frozen_view():
    """A bound expression can grow without expanding old selections."""
    p = Prg()
    p.i, p.j = I("one", "two"), I("two", "three")
    p.a = P(p.i, sym=True)
    p.b = P(p.i, sym=True)
    p.rate = 2 * p.a + p.b
    q = p.instantiate(a=[10, 20]).instantiate(b=[1, 2])
    retained = q.rate(q.i[::-1])
    old = q.rate.map
    with pytest.warns(UserWarning, match="1 value"):
        q.rate |= P(q.j, _=[7, 9])
    assert list(q.rate) == [21, 7, 9]
    assert list(old.values()) == [21, 42]
    assert list(retained) == [42, 21]


def test_repair_tracks_declaration_slots_and_the_active_goal():
    """Reused IDs cannot make stale constraints or objectives valid."""
    p = Prg(overwrite=True)
    p.t = T(_=(0, 1))
    p.x, p.y = V(), V()
    p.a = p.x <= 4
    p.b = p.y >= p.t
    p.goal = inf(p.x)
    owner = p._numerical_model
    assert set(owner.affected(id(p.x))) == {0, None}
    assert owner.affected(id(p.t)) == [1]
    with pytest.warns(UserWarning):
        p.x = V(itg=True)
    with pytest.raises(ValueError, match="replaced"):
        _ = p.A
    with pytest.warns(UserWarning):
        p.a = p.x <= 6
    with pytest.raises(ValueError, match="replaced"):
        _ = p.C
    p.goal = inf(3 * p.y)
    assert p.C == [0, 3]
    assert p.B == [6, 0]
    assert p.F == [[0], [-1]]
    assert owner.affected(id(p.x)) == [0]
    assert set(owner.affected(id(p.y))) == {1, None}


def test_declared_limits_reject_before_allocating_columns():
    """A later empty binary interval cannot publish the valid prefix."""
    p = Prg()
    p.i = I(size=2)
    p.t = T(_=(0, 1))
    p.x = V(p.i, bnr=True, lb=[0, 1], ub=[0, 1], enabled=[False, True])
    p.goal = inf(sigma(p.x))
    initial = p._numerical_model.generation
    with pytest.raises(ValueError, match="position 1"):
        p.y = V(p.i, bnr=True, lb=[0, 0.1], ub=[0, 0.9])
    assert p._numerical_model.generation == initial
    assert p.n_variables == 2
    assert p.x.enabled == (False, True)
    assert p.names_constraint_sets == ["x_lb", "x_ub", "x_disabled"]
    assert p.A == [[-1, 0], [0, -1], [1, 0], [0, 1], [1, 0]]
    assert p.B == [0, -1, 0, 1, 0]
    assert p.F == [[0]] * 5


def test_whole_parameter_overwrite_rejects_reentrant_edit(monkeypatch):
    """A callback can update data without changing matrix generation."""
    p = Prg(overwrite=True)
    p.data = P(_=[2, 3], mutable=True)
    prior = p.data

    def change_data(name):
        assert name == "data"
        p.data._[1] = 7

    monkeypatch.setattr("gana.block.declarations.warn_replace", change_data)
    with pytest.raises(RuntimeError, match="changed"):
        p.data = P(_=[4, 5])
    assert p.data is prior
    assert list(p.data) == [2, 7]
