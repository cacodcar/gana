"""Compact affine bounds preserve inspection, selections and contradictions."""

from unittest.mock import patch

from gana import I, Prg, V


def test_selected_run_keeps_column_order_and_repeated_operations():
    m = Prg()
    m.i = I(size=5)
    m.head, m.x = V(), V(m.i, nn=False)
    f = (3 - 2 * m.x)(m.i[::-1]) + 2
    assert f._native_batch.is_run()
    assert f._native_batch.columns(1) == [4]
    assert f[1].A == [-2]
    assert f[1].B == -5
    m.low = m.x >= -2
    m.up = m.x <= 3
    assert m.low.function._native_batch.is_run()
    assert m.up.function._native_batch.is_run()
    assert m.up[2].P == [3]
    assert m.up[2].B == 3


def test_direct_reduction_preserves_conflict_without_intermediate_matrix():
    m = Prg()
    m.i = I(size=4100)
    m.x = V(m.i, itg=True)
    m.cap = m.x <= 3.8
    m.lo = m.x >= 1.2
    m.extra = m.x(m.i[0]) >= 5
    with patch(
        "gana.reduction.analysis.compile_program", side_effect=AssertionError
    ):
        r = m.crumple(aggressive=True)
    assert r.n_constraints == 1
    assert r.crumple_report.nonzeros_before == 8201
    assert r.crumple_report.nonzeros_after == 1
    assert r.effective_bounds.upper[100] == 3
    assert r.effective_bounds.lower[100] == 2
    assert r.extra[0].B == -5
