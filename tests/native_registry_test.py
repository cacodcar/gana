"""Global registry order across growth, replacement and serialization."""

import gc
import pickle
import warnings
import weakref
from copy import deepcopy

import pytest

from gana import I, Prg, T, V, inf, sigma
from gana.storage.symbols import SymbolRegistry

from .native_membership_test import clone_fixture


def interleaved(*, intervals=True):
    p = Prg(overwrite=True)
    p.site = I("north", "west", "south", "east")
    p.x = V(p.site[:2])
    p.alias = p.x
    p.y = V()
    p.x |= V(p.south)
    if not intervals:
        return p
    p.t = T(p.site[:2], _=(-1, 2))
    p.u = T(_=(2, 3))
    p.t |= T(p.south, _=(4, 7))
    return p


def test_detached_span_inspection_and_repeated_reads():
    p = interleaved()
    for table, x, y in [(p.variables, p.x, p.y), (p.thetas, p.t, p.u)]:
        assert len(table) == 4
        items = [x[0], x[1], y[0], x[2]]
        assert all(table[i] is item for i, item in enumerate(items))
        assert table[-1] is x[2]
        assert [id(item) for item in table[::-1]] == list(map(id, items[::-1]))
        table.spans.clear()
        table.ends.clear()
        assert len(table) == 4 and table[2] is y[0]
        for n in (-5, 4, 10**60):
            with pytest.raises(IndexError):
                _ = table[n]


@pytest.mark.parametrize("kind", ["variable", "theta"])
def test_retained_columns_and_independent_old_registry(kind):
    p = interleaved()
    variable = kind == "variable"
    old = p.variables if variable else p.thetas
    before = list(old)
    with pytest.warns(UserWarning):
        if variable:
            p.x = V(p.site, itg=True)
        else:
            p.t = T(p.site, _=(0, 5))
    table = p.variables if variable else p.thetas
    owner = p.x if variable else p.t
    assert [v.n for v in owner] == [0, 1, 3, 4]
    assert table[2] is before[2]
    assert [id(v) for v in old] == list(map(id, before))
    assert table[-1] is owner[-1]
    assert p.x is p.alias


@pytest.mark.parametrize("clone", [deepcopy, pickle.loads])
def test_clone_keeps_aliases_local_and_old_columns_detached(clone):
    p = interleaved()
    p.cap = p.x <= 4
    p.bill = inf(sigma(p.x))
    q = clone_fixture(p, clone)
    assert q.variables[3] is q.alias[2] and q.alias is q.x
    assert q.thetas[3] is q.t[2] and q.t is not p.t
    assert q.constraints[0] is q.cap[0]
    q.x |= V(q.east)
    assert q.variables[4] is q.x[3]
    assert len(p.variables) == 4
    assert q.C == [1, 1, 0, 1, 0]
    assert p.C == [1, 1, 0, 1]


def test_rejected_replacement_preserves_current_table_and_matrix():
    p = interleaved(intervals=False)
    p.cap = p.x <= 5
    before = p.variables
    with p.reuse():
        compiled = p._compile_constraints()
        with warnings.catch_warnings(), pytest.raises(UserWarning):
            warnings.simplefilter("error")
            p.x = V(p.site)
        with pytest.raises(ValueError, match="moving unrelated columns"):
            p.x = V(p.north)
        assert p.variables is before
        assert p._compile_constraints() is compiled


def test_restore_legacy_layout_and_release_owner_cycles():
    class Root:
        def __getitem__(self, position):
            return position

    root = Root()
    root.table = SymbolRegistry()
    root.table.__setstate__({"spans": [(root, 3)], "ends": [2]})
    assert list(root.table) == [3, 4]
    ref = weakref.ref(root)
    del root
    gc.collect()
    assert ref() is None
