"""Exercise matrix reads, optimization and recovery with replay blocked."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gana import I, Prg, T, V, _native, inf, sigma, sup
from gana.backends.native import constraints, export, registration
from gana.block import solution_file
from gana.sets.objective import O


def _unexpected(*_args, **_kwargs):
    pytest.fail("The adapter reconstructed an accepted declaration")


def _block_reconstruction(monkeypatch):
    for owner, name in (
        (registration, "_sources"),
        (constraints, "_ordered_sets"),
        (_native.Model, "prepare"),
        (_native.Model, "resolve"),
        (_native.SparseRows, "formulation"),
    ):
        monkeypatch.setattr(owner, name, _unexpected)
    monkeypatch.setattr(O, "matrix", property(_unexpected))


def test_live_edit_reuses_layout_and_hashes_only_exchanged_rows(
    monkeypatch, tmp_path
):
    """A direct solve borrows immutable rows until a file needs its hash."""
    p = Prg()
    p.i = I("north", "south")
    p.x = V(p.i)
    p.cap = 2 * p.x + 3 <= 11
    p.goal = sup(sigma(p.x) + 7)
    reads = []
    metadata = []
    encode = solution_file._native_rows
    layout = _native.Formulation.metadata

    def count_layout(revision):
        metadata.append(1)
        return layout(revision)

    def count_rows(selection, matrix):
        reads.append(matrix)
        return encode(selection, matrix)

    monkeypatch.setattr(_native.Formulation, "metadata", count_layout)
    monkeypatch.setattr(solution_file, "_native_rows", count_rows)
    _block_reconstruction(monkeypatch)
    with p.reuse(solver=True):
        before = p._native_export()
        p.opt()
        loaded = p.formulation
        p.opt()
        with pytest.warns(UserWarning, match="cap"):
            p.cap |= 4 * p.x(p.north) + 3 <= 11
        assert p.A == [[4, 0], [0, 2]] and p.B == [8, 8]
        assert p.A_sparse.toarray().tolist() == p.A
        p.opt()
        assert p.formulation is loaded
        assert p.X == {0: [4, 4], 1: [4, 4], 2: [2, 4]}
        assert p.obj() == 13 and p.obj(n_sol=0) == 15
        assert metadata == [1] and not reads
        assert before.compiled.dense() == [[2, 0], [0, 2]]
        p.export_solution(tmp_path / "before.json", n_sol=0)
        p.export_solution(tmp_path / "again.json", n_sol=0)
        assert reads == [before.compiled]
        assert (tmp_path / "again.json").read_bytes() == (
            tmp_path / "before.json"
        ).read_bytes()
        with pytest.raises(ValueError, match="fingerprint"):
            p.import_solution(tmp_path / "before.json")
        assert p.n_solutions == 3


def test_parameter_axis_is_part_of_the_revision(monkeypatch):
    p = Prg()
    p.x = V(nn=False)
    p.y = V()
    p.t = T(_=(-2, 4))
    p.link = p.y - 3 * p.x == p.t - 5
    p.cap = p.x <= 2 * p.t + 9
    p.goal = inf(2 * p.y + 7)
    monkeypatch.setattr("gana.block.program.MPLP_Program", SimpleNamespace)
    _block_reconstruction(monkeypatch)
    with p.reuse():
        result = p.ppopt()
        assert p.B == [9, -5]
        assert p.F == [[2], [1]]
        assert p.A == [[1, 0], [-3, 1]]
        assert constraints.parametric_rows(p) == (p.A, p.B, p.F, [False, True])
        np.testing.assert_equal(result.A, [[1, 0], [-3, 1], [0, -1]])
        np.testing.assert_equal(result.F, [[2], [1], [0]])
        np.testing.assert_equal(result.c, [[0], [2]])
        assert result.c_c.item() == 7
        assert result.equality_indices == [1]


def test_detached_costs_do_not_reach_the_live_revision():
    p = Prg()
    p.x, p.y = V(itg=True), V()
    p.cap = p.x + 2 * p.y <= 7
    p.goal = sup(3 * p.x + 2 * p.y + 5)
    with p.reuse():
        before = p._native_export()
        detached = p._native_export()
        detached.objective[0] = 9
        detached.constant = 3
        detached.senses = "="
        changed = export.arrays(detached)
        np.testing.assert_equal(changed["cost"], [-2, 9])
        np.testing.assert_equal(changed["row_lower"], [7])
        assert changed["offset"] == 3
        for accepted in (before, p._native_export()):
            actual = export.arrays(accepted)
            np.testing.assert_equal(actual["cost"], [-2, -3])
            np.testing.assert_equal(actual["row_lower"], [-np.inf])
            assert actual["offset"] == -5


def test_detached_labels_follow_edits_after_first_read():
    p = Prg()
    p.x, p.spare = V(), V()
    p.cap = p.x <= 7
    p.cost = inf(p.x)
    with p.reuse():
        detached = p._native_export()
        assert detached.prefixes == b"V\x00"
        detached.objective[1] = 3
        detached.kinds[1] = "B"
        assert detached.prefixes == b"VX"
        changed = export.arrays(detached)
        np.testing.assert_equal(changed["cost"], [1, 3])
        np.testing.assert_equal(changed["integer"], [0, 1])
        assert p._native_export().prefixes == b"V\x00"
        del detached.objective[1]
        assert detached.prefixes == b"V\x00"
        np.testing.assert_equal(export.arrays(detached)["cost"], [1])


def test_one_edit_and_repeated_solves_do_not_walk_sibling_families():
    """Retired rows keep their own history without visiting other families."""

    class Families(list):
        __iter__ = Mock(
            side_effect=AssertionError(
                "Visited every declaration on a local update"
            )
        )

    p = Prg()
    p.x = V()
    p.income = sup(p.x)
    vars(p)["constraint_sets"] = Families()
    for slot in range(32):
        setattr(p, f"cap_{slot}", p.x <= 10)
    with p.reuse(solver=True):
        p.opt()
        loaded = p.formulation
        p.opt()
        old = p.cap_0
        with pytest.warns(UserWarning, match="cap_0"):
            p.cap_0 |= 2 * p.x <= 10
        p.opt()
        assert p.formulation is loaded
        assert p.obj() == 5 and p.obj(n_sol=0) == 10
    assert set(old.function[0].X) == {0, 1}
    assert set(p.cap_0.function[0].X) == {2}
    assert set(p.cap_1.function[0].X) == {0, 1, 2}
