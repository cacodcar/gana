"""Expression depth cannot change the meaning of an indexed parameter."""

import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.symbolic.errors import SymbolicProgramError


def test_long_indexed_chain_keeps_coordinates_and_solver_guard():
    """Project long parameter expressions across independently named axes."""
    m = Prg()
    m.day = I("mon", "tue")
    m.site = I("north", "south")
    m.x = V(m.day)
    price = P(m.site, sym=True, ltx="p", name="price")
    for _ in range(1200):
        price += 1
    assert price[0].latex() == "p_{{north}}" + "+1" * 1200
    adjusted = P(m.day, sym=True, name="fee") + price
    assert adjusted[1].latex() == "fee_{{tue}}+p_{{south}}" + "+1" * 1200
    m.cost = inf(sigma(adjusted * m.x, m.day))
    assert m.cost.latex().count("+1") == 1200
    with pytest.raises(SymbolicProgramError, match=r"fee.*price"):
        m.opt()
