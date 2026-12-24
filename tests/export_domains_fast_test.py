"""Exercise domain collection in the order variables were registered."""

import numpy as np
import pytest

from gana import I, Prg, V
from gana.backends.native.export import _domains
from gana.storage.symbols import SymbolStorage


def test_uniform_span_reads_template_once(monkeypatch):
    """Uniform spans need at most one metadata lookup each."""
    p = Prg()
    p.i = I(size=4)
    p.x = V(p.i)
    p.y = V(p.i, nn=False)
    p.z = V(p.i, itg=True)
    p.flag = V(p.i, bnr=True)
    template = SymbolStorage.template
    lookups = []

    def record(owner, position):
        lookups.append(owner)
        return template(owner, position)

    monkeypatch.setattr(SymbolStorage, "template", record)
    kinds, nn = _domains(p.variables)
    assert kinds == list("CCCCCCCCIIIIBBBB")
    assert nn == [True] * 4 + [False] * 4 + [True] * 8
    assert len(lookups) == len(set(lookups)) <= 4


def test_growth_and_scalar_edits():
    """Respect owner templates and scalar overrides in interleaved spans."""
    p = Prg()
    p.i, p.j = I("a", "b"), I("c")
    p.x = V(p.i, itg=True, nn=False, mutable=True)
    p.y, p.z = V(p.a), V(p.b, bnr=True)
    p.x |= V(p.j, itg=True, nn=False)
    with pytest.raises(TypeError):
        p.y[0].bnr = True
    p.cap = p.x <= 3
    p.other = p.y <= 1
    p.last = p.z <= 1
    snapshot = p._native_export()
    assert snapshot.kinds == list("IICBI")
    assert snapshot.nonnegative == [False, False, True, True, False]
    assert list(snapshot.selected) == [2, 3, 0, 1, 4]
    lower, upper = snapshot._endpoints(snapshot.selected)
    np.testing.assert_array_equal(lower, [0, 0, -np.inf, -np.inf, -np.inf])
    np.testing.assert_array_equal(upper, [np.inf, 1, np.inf, np.inf, np.inf])
