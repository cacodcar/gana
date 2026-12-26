"""Check bounds and exact inputs without Python scalar projection or replay."""

import pytest

from gana import I, P, Prg, V, sigma, sup
from gana.indexing.broadcast import Projection
from gana.indexing.coordinates import Positions
from gana.indexing.ordered import OrderedFamily

from .domain_alignment_test import forbidden


def test_registered_parameter_limits_without_scalar_projection(monkeypatch):
    p = Prg()
    p.site, p.hour = I(size=2), I(size=3)
    p.cap = P(p.hour, _=[2, 3, 5])
    with monkeypatch.context() as guard:
        guard.setattr(OrderedFamily, "member", forbidden)
        guard.setattr(Positions, "__iter__", forbidden)
        guard.setattr(Projection, "at", forbidden)
        with pytest.raises(AssertionError, match="Python bulk"):
            Projection(((1, (0,)),)).at(0)
        p.stock = V(p.site, p.hour, ub=p.cap, nn=True)
    p.cost = sup(sigma(p.stock))
    p.opt()
    assert p.obj() == 20
    assert p.stock.output(aslist=True) == [2, 3, 5, 2, 3, 5]
