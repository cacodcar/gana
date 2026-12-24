"""Check zero-comparison signs, domains and senses in the solver's input."""

import numpy as np
from highspy import Highs, HighsStatus

from gana import I, Prg, V


def test_zero_comparisons_reach_solver_with_mixed_domains(tmp_path):
    """Omit a redundant lower bound while retaining one on a free variable."""
    p = Prg(name="mixed_zero")
    p.i = I(size=2)
    p.a, p.b, p.c = V(p.i), V(p.i, nn=False), V(p.i, nn=False)
    p.upper = p.a <= 0
    p.equal = p.b == 0
    p.redundant = p.a >= 0
    p.lower = p.c >= 0

    snapshot = p._native_export()
    assert snapshot is not None
    assert snapshot.compiled is not None
    assert list(snapshot.rows) == [0, 1, 2, 3, 6, 7]

    p.mps(str(tmp_path / "mixed_zero"))
    solver = Highs()
    solver.setOptionValue("output_flag", False)
    status = solver.readModel(str(tmp_path / "mixed_zero.mps"))
    assert status == HighsStatus.kOk
    lp = solver.getLp()
    assert lp.row_names_ == ["C0", "C1", "C2", "C3", "C6", "C7"]
    assert lp.col_names_ == [f"V{i}" for i in range(6)]
    infinity = solver.getInfinity()
    np.testing.assert_array_equal(lp.col_lower_, [0, 0] + [-infinity] * 4)
    np.testing.assert_array_equal(lp.row_upper_, [0] * 6)
    np.testing.assert_array_equal(
        lp.row_lower_, [-infinity, -infinity, 0, 0, -infinity, -infinity]
    )
    np.testing.assert_array_equal(lp.a_matrix_.start_, range(7))
    np.testing.assert_array_equal(lp.a_matrix_.index_, range(6))
    np.testing.assert_array_equal(lp.a_matrix_.value_, [1, 1, 1, 1, -1, -1])
    assert all("_legacy_cache" not in vars(c) for c in p.constraint_sets)


def test_indexed_zero_comparisons_preserve_member_ids_and_domains(tmp_path):
    """Scalar bounds from a selection must reference the original columns."""
    p = Prg(name="indexed_zero")
    p.i = I(size=8)
    p.x = V(p.i, mutable=True)
    p.y = V(p.i, nn=False)
    p.cap = p.x <= 3
    p.upper = p.x[6] <= 0
    p.equal = p.y[-1] == 0
    p.lower = p.y[1] >= 0
    p.redundant = p.x[4] >= 0
    p.j = I("late")
    p.x |= V(p.j)
    p.last = p.x[-1] <= 0

    snapshot = p._native_export()
    assert snapshot is not None
    assert snapshot.compiled is not None
    assert list(snapshot.rows) == list(range(12))
    assert list(snapshot.senses) == ["<"] * 10 + ["=", "<"]
    assert list(snapshot.indices) == [*range(8), 6, 16, 15, 9, 4]
    assert list(snapshot.data) == [1] * 11 + [-1, -1]
    assert list(snapshot.rhs) == [3] * 8 + [0] * 5
    assert p.upper[0].variables[0] is p.x[6]
    assert p.x[6].cons_by[-1] is p.upper[0]
    p.mps(str(tmp_path / "indexed"))
    assert all("_legacy_cache" not in vars(c) for c in p.constraint_sets)


def test_numpy_lower_zero_preserves_member_label_and_free_domain():
    """NumPy scalar zero must follow the same path as a Python zero."""
    p = Prg()
    p.i = I("a", "b")
    p.x = V(p.i, nn=False, ltx="q")
    p.lower = p.x[1] >= np.int64(0)
    assert p.lower.function.latex() == "-" + p.x[1].copy().latex()
    snapshot = p._native_export()
    assert snapshot is not None
    assert list(snapshot.indices) == [1]
    assert list(snapshot.data) == [-1]
    assert list(snapshot.rows) == [0]
