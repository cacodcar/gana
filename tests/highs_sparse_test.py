"""Compare the isolated solver input against the existing named MPS."""

from weakref import ref

import numpy as np
import pytest
from highspy import Highs, HighsStatus

from gana import Prg, V, inf
from gana.backends import _highs_solver, _highs_sparse
from gana.isolated import _build, solve_highs


def _mixed():
    p = Prg("mixed")
    p.units = V(nn=False, itg=True)
    p.omitted, p.anchor = V(), V()
    p.flag, p.x = V(bnr=True), V(nn=False)
    p.capacity = p.units - p.x <= 2
    p.redundant = p.anchor >= 0
    p.demand = p.x + 3 * p.flag + p.units == 6.25
    p.floor = p.units >= -3.5
    p.cost = inf(1.5 * p.units + p.flag + 2.75)
    return p


def _bounds_only():
    p = Prg("bounds")
    p.units, p.x, p.unused = V(nn=False, itg=True), V(nn=False), V()
    p.floor = p.x >= -1.75
    p.limit = p.units <= -1.25
    p.cost = inf(p.x - p.units + 3)
    return p.crumple()


@pytest.mark.parametrize("factory", [_mixed, _bounds_only])
def test_same_solver_input_without_labels(factory, tmp_path):
    """Check column permutation, omissions, row senses and bound-only IDs."""
    _build(factory, tmp_path, compact=True)
    archive = tmp_path / "program.npz"
    assert not (tmp_path / "program.mps").exists()
    model = Highs()
    model.setOptionValue("output_flag", False)
    assert _highs_sparse.load(model, archive) == HighsStatus.kOk
    actual = model.getLp()
    assert not actual.col_names_ and not actual.row_names_

    factory().mps(str(tmp_path / "named"))
    reference = _highs_solver.read_model(
        str(tmp_path / "named.mps"), {"output_flag": False}
    ).getLp()
    assert list(_highs_sparse.names(archive)) == reference.col_names_
    assert actual.sense_ == reference.sense_
    assert actual.offset_ == reference.offset_
    assert actual.integrality_ == reference.integrality_
    for key in (
        "col_cost_",
        "col_lower_",
        "col_upper_",
        "row_lower_",
        "row_upper_",
    ):
        np.testing.assert_array_equal(
            getattr(actual, key), getattr(reference, key)
        )
    for key in ("start_", "index_", "value_"):
        np.testing.assert_array_equal(
            getattr(actual.a_matrix_, key), getattr(reference.a_matrix_, key)
        )


def test_handoff_arrays_released_before_presolve(tmp_path, monkeypatch):
    """Keep neither the numeric transfer buffers nor names during run."""
    _build(_mixed, tmp_path, compact=True)
    buffers = []
    pass_model, run = Highs.passModel, Highs.run

    def capture(model, *args):
        buffers.extend(ref(a) for a in args if isinstance(a, np.ndarray))
        return pass_model(model, *args)

    def check(model):
        assert buffers and all(buffer() is None for buffer in buffers)
        assert not model.getLp().col_names_
        return run(model)

    monkeypatch.setattr(Highs, "passModel", capture)
    monkeypatch.setattr(Highs, "run", check)
    _highs_solver.run_worker(tmp_path, {"output_flag": False})
    assert (tmp_path / "primal.csv").is_file()


def test_solver_file_keeps_original_names(tmp_path):
    """Options exposing solver labels still get the named formulation."""
    output = tmp_path / "solver.sol"
    settings = {
        "solution_file": str(output),
        "write_solution_to_file": True,
        "output_flag": False,
    }
    path = tmp_path / "result.json"
    assert solve_highs(_mixed, path, options=settings) == "optimal"
    labels = output.read_text(encoding="utf-8").split()
    assert {"V0", "V2", "X3", "V4", "C0"} <= set(labels)
    assert "V1" not in labels


def test_rejected_sparse_matrix_preserves_destination(tmp_path):
    """A solver error must leave the previous solution intact."""
    path = tmp_path / "result.json"
    path.write_bytes(b"previous")
    with pytest.raises(RuntimeError, match="rejected the sparse"):
        solve_highs(_too_large, path, options={"output_flag": False})
    assert path.read_bytes() == b"previous"


def _too_large():
    p = Prg()
    p.x = V()
    p.capacity = 1e16 * p.x <= 15
    p.cost = inf(2 * p.x)
    return p


def test_reduced_bounds_must_match_decision_space(tmp_path):
    """Never pass undersized bound arrays to the native solver."""
    p = _bounds_only()
    p.added = V()
    with pytest.raises(ValueError, match="symbol space"):
        _build(lambda: p, tmp_path, compact=True)
    assert not (tmp_path / "program.npz").exists()
