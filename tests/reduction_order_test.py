"""Preserve decision identities across declaration and recovery order."""

from gana import I, Prg, V, inf
from gana.reduction.families import Families
from gana.reduction.report import REASONS, Report


def test_reordered_declarations_keep_registered_column_numbers():
    """Reordering declarations must keep bounds on their original columns."""
    m = Prg()
    m.i = I(size=8193)
    m.fixed, m.free = V(m.i), V(nn=False)
    m.lock = m.fixed == 0
    m.variable_sets.reverse()
    r = m.crumple(aggressive=True)
    assert r.n_variables == 8194
    assert r.fixed[0].n == 0
    assert r.free[0].n == 8193
    assert r.effective_bounds.upper[0] == 0
    assert r.effective_bounds.upper[8193] == float("inf")
    values = r.recover([0] * 8193 + [-3])
    assert list(values["free"].values()) == [-3]
    assert list(values["fixed"].values()) == [0] * 8193


def test_packed_inverse_restores_inputs_before_affine_reconstruction():
    """Rebuild the fixed input before evaluating the older dependent output."""
    m = Prg()
    m.x, m.y, m.z = V(), V(), V(nn=False)
    m.link = m.z == 2 * m.x + m.y
    m.cost = inf(m.x + m.y)
    first = m.crumple().crumple_report
    # The second report fixes x at 7, leaving only y in the input vector.
    second = Report(
        "fixed input",
        columns_before=first.columns_after,
        reasons=bytearray([REASONS.index("fixed")]),
        substitutions=Families({0: (1, (7,))}),
        previous=first,
    )
    assert second.restore([3]) == [7, 3, 17]
    assert second.restore([5]) == [7, 5, 19]
