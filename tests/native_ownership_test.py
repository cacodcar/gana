"""Trace revisions through public declarations and solver adapters."""

from copy import deepcopy
from pickle import dumps
from types import SimpleNamespace

import numpy as np
import pytest

from gana import I, Prg, T, V, inf, isolated, sigma
from gana.backends.native import export
from gana.backends.native.constraints import parametric_pair
from gana.block.priced import PriceProjection
from tests import reference_elimination
from tests.exact_inputs import integer


def _values(revision, field):
    return np.frombuffer(revision.buffers()[field], dtype=float).tolist()


def _program():
    program = Prg()
    program.i, program.j = I("a", "b"), I("c")
    program.x = V(program.i, mutable=True)
    program.on = V(bnr=True)
    program.cap = 2 * program.x <= 8
    program.goal = inf(sigma(program.x) + program.on + 9)
    return program


def test_publication_preserves_prior_edits_and_interleaved_growth():
    p = _program()
    original = p._native_export()
    owner = p._numerical_model
    first = owner.latest()
    p.cap |= 5 * p.x(p.a) <= 8
    changed = p._native_export()
    assert _values(owner.latest(), "value") == [5, 2]
    assert _values(first, "value") == [2, 2]
    p.x |= V(p.j)
    p.overwrite = True
    p.cap = 3 * p.x <= 12
    p.goal = inf(2 * sigma(p.x) - p.on - 7)
    grown = p._native_export()
    assert p._numerical_model is owner
    latest = owner.latest()
    assert _values(latest, "cost") == [2, 2, -1, 2]
    assert _values(latest, "row_upper") == [12] * 3
    assert _values(latest, "upper") == [np.inf, np.inf, 1, np.inf]
    assert latest.buffers()["offset"] == -7
    with pytest.raises(ValueError):
        owner.publish(p.variables._native, grown.compiled, first)
    assert _values(owner.latest(), "cost") == [2, 2, -1, 2]
    assert export.arrays(changed)["value"].tolist() == [5, 2]
    assert export.arrays(original)["offset"] == 9
    grown.objective[0] = 42
    assert export.arrays(grown)["cost"][0] == 42
    assert _values(owner.latest(), "cost")[0] == 2


def test_copy_and_pickle_reconstruct_an_independent_model():
    p = _program()
    p._native_export()
    assert b"_numerical_model" not in dumps(p)
    other = deepcopy(p)
    assert "_numerical_model" not in vars(other)
    other.cap |= 11 * other.x(other.a) <= 8
    other._native_export()
    assert other._numerical_model is not p._numerical_model
    assert _values(other._numerical_model.latest(), "value") == [11, 2]
    assert _values(p._numerical_model.latest(), "value") == [2, 2]


def _unexpected(*_args, **_kwargs):
    pytest.fail("Unexpected compatibility reconstruction")


def test_effective_bounds_and_inverse_are_committed_together(monkeypatch):
    p = Prg()
    p.x, p.y = V(itg=True), V(nn=False)
    p.link = p.y == 3 * p.x + 2
    p.minimum = p.x >= 1
    p.cap = p.x <= 5
    p.goal = inf(p.y + 4)
    monkeypatch.setattr(reference_elimination, "_wide", _unexpected)
    reduced = p.crumple()
    reduced._native_export()
    revision = reduced._numerical_model.latest()
    assert _values(revision, "lower") == [1]
    assert _values(revision, "upper") == [5]
    assert _values(revision, "cost") == [3]
    assert revision.buffers()["offset"] == 6
    assert list(reduced.crumple_report.restore([4])) == [4, 14]


def test_native_projection_keeps_paired_axes_and_exact_fallback(monkeypatch):
    p = Prg()
    p.x = V()
    p.t = T(_=(-2, 4))
    p.link = 2 * p.x == p.t + 3
    p.goal = inf(3 * p.x + 2)
    a, _, labels = parametric_pair(p)
    second, paired, _ = parametric_pair(p)
    assert a.same_matrix(second)
    _, other, _ = parametric_pair(deepcopy(p))
    revision = a.formulation(
        (b"C", b"\1", b"V"), None, labels.encode(), {0: 3}, None, 2
    )
    assert revision.project(paired, [(-2, 4)])["equality_indices"] == [0]
    with pytest.raises(ValueError, match="Incompatible"):
        revision.project(other, [(-2, 4)])
    monkeypatch.setattr("gana.block.program.MPLP_Program", SimpleNamespace)
    with monkeypatch.context() as patch:
        patch.setattr(Prg, "_compatibility_mplp", _unexpected)
        data = p.ppopt()
        assert data.A.tolist() == [[2], [-1]]
        assert data.F.tolist() == [[1], [0]]
        assert data.equality_indices == [0]
        assert data.b_t.ravel().tolist() == [4, 2]
    p.link |= integer(2**62 + 1) * p.x == p.t + 3
    assert p.ppopt().A[0, 0] == 2**62 + 1


def test_repeated_price_terms_project_without_python_matrix_products(
    monkeypatch,
):
    p = Prg()
    p.x, p.left, p.right = V(), V(), V()
    p.t = T(_=(1, 4))
    p.add_price(p.left, p.x, p.t)
    p.add_price(p.right, p.x, p.t)
    p.demand = p.x >= 2
    p.link = p.left - p.right + p.x <= 5
    p.goal = inf(3 * p.left - p.right + 1)
    monkeypatch.setattr(PriceProjection, "split", _unexpected)
    inputs = export.parametric_inputs(p, PriceProjection(p))
    assert inputs["H"].tolist() == [[2]]
    assert inputs["A"].ravel().tolist() == [-1, 1, -1]
    assert inputs["b"].ravel().tolist() == [-2, 5, 0]


def test_gurobi_worker_receives_sparse_columns_and_filtered_ids(
    tmp_path, monkeypatch
):
    p = _program()
    p.floor = p.x >= 0
    p.fixed = p.on == 1
    snap = p._native_export()

    def inspect(factory, path, settings, run, compact):
        assert compact and run is isolated._run_gurobi
        isolated._build(factory, tmp_path, compact)
        assert not (tmp_path / "program.mps").exists()
        with np.load(tmp_path / "program.npz", allow_pickle=False) as saved:
            for key, values in export.arrays(snap).items():
                np.testing.assert_array_equal(saved[key], values)
            assert saved["row_ids"].tolist() == list(snap.rows)

    monkeypatch.setattr(isolated, "_solve", inspect)
    isolated.solve_gurobi(lambda: p, tmp_path / "result.json")
