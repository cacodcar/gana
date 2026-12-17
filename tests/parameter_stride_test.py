"""Indexed scaling preserves frozen coordinate order and lazy members."""

from unittest.mock import patch

from gana import I, P, Prg, V
from gana.indexing.coordinates import Positions


def test_untouched_ordered_members_stay_lazy_during_scaling():
    """A projection needs axis positions, without Cartesian scalar rows."""
    p = Prg()
    p.arc, p.day, p.hour = I(size=300), I(size=3), I(size=24)
    p.x = V(p.arc, p.day, p.hour)
    p.weight = P(p.day, _=[2, 3, 7])
    with patch.object(Positions, "__iter__", side_effect=AssertionError):
        expression = p.x * p.weight
    assert expression._native_batch.coefficients(24) == [3]
    assert expression._native_batch.coefficients(72) == [2]
    assert p.x._symbol_storage.states == {}
    assert all(not axis._.family.cache for axis in (p.arc, p.day, p.hour))


def test_equal_product_uses_captured_order_after_index_edits():
    """Identical axes can carry distinct frozen coordinate sequences."""
    p = Prg()
    p.day = I(size=3)
    p.x = V(p.day)
    p.day._.reverse()
    p.weight = P(p.day, _=[7, 3, 2])
    expression = p.x * p.weight
    p.day._.reverse()
    assert expression._native_batch.coefficients(0) == [2]
    assert expression[2].A == [7]
    assert expression.A == [[2], [3], [7]]
