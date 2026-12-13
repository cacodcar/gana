"""Numerical literals retain coordinate semantics without repeated lists."""

from copy import deepcopy

from gana import I, P, Prg, V
from gana.indexing.staging import Broadcast


def test_indexed_literal_is_compact_and_keeps_selected_values():
    m = Prg()
    m.i, m.j = I(size=3), I(size=4)
    m.x = V(m.i, m.j)
    m.cap = m.x <= 2.5
    literal = m.cap.function._native_recipe[2]
    assert isinstance(literal._, Broadcast)
    assert literal._ is literal.map.staged_values()
    assert literal._[-1] == 2.5
    assert literal._[1:5:2] == [2.5, 2.5]
    assert literal.map[m.i[1], m.j[3]] == 2.5
    assert m.cap[11].B == 2.5
    assert list(deepcopy(m).crumple().effective_bounds.upper) == [2.5] * 12


def test_affine_broadcast_preserves_sign_order_and_parameter_snapshots():
    m = Prg()
    m.i = I(size=3)
    m.x = V(m.i)
    price = P(m.i, _=[1, 2, 3])
    m.c = (4 - 2 * m.x) * -3 <= price
    price._[:] = [0, 0, 0]
    assert m.A == [[6, 0, 0], [0, 6, 0], [0, 0, 6]]
    assert m.B == [13, 14, 15]
