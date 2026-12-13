"""Consecutive variables keep their original names across registration."""

import pytest

from gana import I, Prg, V
from gana._native import MemberTable
from gana.indexing.coordinates import Positions
from gana.indexing.staging import CartesianMap


def test_numbered_product_reversals_and_detached_columns():
    m = Prg()
    m.i, m.j = I(size=3), I(size=2)
    m.head, m.x = V(), V(m.i, m.j)
    assert [v.n for v in m.x(m.i[::-1], m.j)] == [5, 6, 3, 4, 1, 2]
    table = m.x._symbol_storage.positions.handle
    assert table.export() == table.detached().export()
    assert table.all_bounds() == [None] * 6
    assert table.number(0) == 1
    assert m.x[3].index == (m.i[1], m.j[1])


def test_numbered_product_validates_duplicates_and_length():
    with pytest.raises(IndexError):
        MemberTable.numbered([[2, 2]], 4)
    with pytest.raises(ValueError, match="Column count"):
        Positions.create(CartesianMap((I(size=3),)), range(1))
