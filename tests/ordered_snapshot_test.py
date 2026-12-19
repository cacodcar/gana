"""Frozen parameter axes stay lazy through snapshots and affine scaling."""

from gana import I, P, Prg, V, sigma
from gana.sets.cases import ICase


def test_resnapshot_preserves_ordered_family():
    p = Prg()
    p.i = I(size=144)
    root = P(p.i, _=2)
    first = root.map.snapshot()
    second = first.snapshot()
    family = p.i._.family
    assert not family.cache
    for snapshot in (first, second):
        assert snapshot.compact
        assert snapshot.axes[0].family is family
        assert len(snapshot) == 144
    assert second.axes[0][5] is p.i[5]
    assert list(family.cache) == [5]


def test_scaled_sum_keeps_dummy_members_lazy(monkeypatch):
    p = Prg()
    p.a = I("a0", "a1")
    p.i = I(size=144)
    p.x = V(p.a, p.i)
    total = sigma(p.x, p.a)
    created = []
    original = I._ordered_member

    def track(axis, position, **kwargs):
        if axis.case == ICase.DUMMY:
            created.append(position)
        return original(axis, position, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(I, "_ordered_member", track)
        scaled = 2.5 * total
    assert len(created) == 0
    assert len(scaled) == 144
    for position in (0, 143):
        assert scaled._native_batch.coefficients(position) == [2.5, 2.5]


def test_frozen_members_and_values_survive_source_edits():
    p = Prg()
    p.i = I(size=3)
    first = p.i[0]
    family = p.i._.family
    root = P(p.i, _=[1, 2, 3])
    saved = root.map.snapshot()
    assert list(family.cache) == [0]
    p.i._.reverse()
    root._[0] = 10
    root.map.clear()
    later = P(p.i, _=[10, 20, 30]).map.snapshot()
    assert next(iter(saved))[0] is first
    assert saved[first,] == 1
    assert later[first,] == 30
    assert next(iter(later))[0] is p.i[0]
    assert not root.map
