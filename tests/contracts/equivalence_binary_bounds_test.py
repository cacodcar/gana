"""Enumerate the original interval after replacing a reduced domain."""

from itertools import combinations

import pytest

from gana import Prg, V, inf


@pytest.mark.parametrize("aggressive", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "lo,hi", list(combinations([0, 0.25, 0.75, 1, 1.5, 2], 2))
)
def test_v01_binary_replacement(lo, hi, sign, aggressive):
    """Both objective directions must respect each retained endpoint."""
    m = Prg()
    m.x = V()
    m.floor = m.x >= lo
    m.cap = m.x <= hi
    m.cost = inf(sign * m.x)
    reduced = m.crumple(aggressive=aggressive)
    reduced.overwrite = True
    with pytest.warns(UserWarning, match="x is being overwritten"):
        reduced.x = V(bnr=True)
    reduced.cost = inf(sign * reduced.x)
    reduced.opt()
    feasible = [bit for bit in (0, 1) if lo <= bit <= hi]
    if not feasible:
        assert reduced.status == "infeasible"
        assert reduced.n_solutions == 0
    else:
        assert reduced.status == "optimal"
        assert reduced.X[0][0] in feasible
        assert reduced.obj() == min(sign * bit for bit in feasible)


@pytest.mark.parametrize("aggressive", [False, True])
@pytest.mark.parametrize("value", [0, 0.25, 1, 2])
def test_v01_fixed_column_requires_source_rebuild(value, aggressive):
    """Reduction removed the column. Re-adding its name creates a new one."""
    m = Prg()
    m.x = V()
    m.floor = m.x >= value
    m.cap = m.x <= value
    m.cost = inf(m.x)
    reduced = m.crumple(aggressive=aggressive)
    assert reduced.n_variables == 0
    assert reduced.crumple_report.restore([]) == [value]
    reduced.overwrite = True
    reduced.x = V(bnr=True)
    reduced.cost = inf(reduced.x)
    with pytest.raises(ValueError, match="Rebuild from the source"):
        reduced.opt()
    assert reduced.n_solutions == 0
