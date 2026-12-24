"""Check the private, in-memory HiGHS input and result mapping."""

import gc
from weakref import ref

import numpy as np
import pytest
from highspy import Highs, HighsStatus

from gana import Prg, T, V, inf
from gana.backends import highs
from gana.backends._highs_solver import solve
from tests.compatibility_inputs import materialized


def _mixed(reduced=False):
    p = Prg("mixed")
    p.units = V(itg=True)
    p.flag, p.spare = V(bnr=True), V()
    p.floor = p.units >= 2
    p.cap = p.flag <= 1
    p.cost = inf(p.units - 2 * p.flag + 4.25)
    return p.crumple() if reduced else p


@pytest.mark.parametrize("reduced", [False, True])
def test_direct_matches_mps(tmp_path, monkeypatch, reduced):
    """Inspect the exact solver input and undo the integer-last permutation."""
    monkeypatch.chdir(tmp_path)
    p = _mixed(reduced)
    model, saved, columns = highs._prepare_direct(p)
    assert not list(tmp_path.iterdir())
    named, expected = highs.prepare(p)
    assert saved == expected
    actual, reference = model.getLp(), named.getLp()
    assert not actual.col_names_ and not actual.row_names_
    assert actual.offset_ == reference.offset_ == 4.25
    assert actual.sense_ == reference.sense_
    assert actual.integrality_ == reference.integrality_
    for attr in (
        "col_cost_",
        "col_lower_",
        "col_upper_",
        "row_lower_",
        "row_upper_",
    ):
        np.testing.assert_array_equal(
            getattr(actual, attr), getattr(reference, attr)
        )
    for attr in ("start_", "index_", "value_"):
        np.testing.assert_array_equal(
            getattr(actual.a_matrix_, attr), getattr(reference.a_matrix_, attr)
        )
    names = [chr(saved.prefixes[n]) + str(n) for n in columns]
    assert names == reference.col_names_
    pairs, objective, optimal = solve(model, iter(names))
    assert optimal and objective == 4.25
    values = dict(pairs)
    assert saved.normalize(values) == [2, 1, 0 if reduced else None]
    assert highs.optimize(named) == (values, objective, optimal)


def test_direct_releases_buffers(tmp_path, monkeypatch):
    """Only the compact column map and solved model identity should remain."""
    monkeypatch.chdir(tmp_path)
    p = _mixed()
    refs = []
    export, transfer = p._native_export, Highs.passModel

    def capture():
        snapshot = export()
        refs.append(ref(snapshot))
        return snapshot

    def record(model, *args):
        refs.extend(ref(a) for a in args if isinstance(a, np.ndarray))
        return transfer(model, *args)

    monkeypatch.setattr(p, "_native_export", capture)
    monkeypatch.setattr(Highs, "passModel", record)
    prepared = highs._prepare_direct(p)
    gc.collect()
    assert len(refs) > 1 and all(r() is None for r in refs)
    assert prepared[0].run() == HighsStatus.kOk


def test_direct_failure_preserves_history(tmp_path, monkeypatch):
    """A rejected numerical model cannot replace a successful solution."""
    monkeypatch.chdir(tmp_path)
    p = _mixed()
    p.opt()
    saved = p.solution
    refs = []

    def reject(model, *args):
        refs.extend(ref(a) for a in args if isinstance(a, np.ndarray))
        return HighsStatus.kError

    monkeypatch.setattr(Highs, "passModel", reject)
    with pytest.raises(RuntimeError, match="rejected"):
        highs._prepare_direct(p)
    gc.collect()
    assert refs and all(r() is None for r in refs)
    assert p.solution is saved
    assert p.n_formulations == p.n_solutions == 1


def test_direct_eligibility(tmp_path, monkeypatch):
    """The compatibility adapter and parametric programs stay separate."""
    monkeypatch.chdir(tmp_path)
    p = _mixed()
    p.floor.function._materialize()
    with pytest.raises(TypeError):
        p.floor[0].function.A[:1] = [1]
    p.overwrite = True
    p.floor = materialized(p.floor)
    assert highs._prepare_direct(p) is not None
    q = Prg()
    q.x, q.limit = V(), T(_=[(0, 1)])
    q.cap = q.x <= q.limit
    with pytest.raises(ValueError, match="Use solve"):
        highs._prepare_direct(q)
    assert not list(tmp_path.iterdir())


def test_rejection_traceback_releases_buffers(tmp_path, monkeypatch):
    """Keeping the exception for logging must not pin a rejected matrix."""
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.x = V()
    p.large = 1e16 * p.x <= 15
    p.cost = inf(-p.x)
    refs = []
    pack = highs._highs_sparse.arrays

    def capture(snapshot):
        arrays = pack(snapshot)
        refs.append(ref(snapshot))
        refs.extend(ref(a) for a in arrays.values())
        return arrays

    monkeypatch.setattr(highs._highs_sparse, "arrays", capture)
    with pytest.raises(RuntimeError, match="rejected") as error:
        highs._prepare_direct(p)
    gc.collect()
    assert error.value.__traceback__ is not None
    assert refs and all(r() is None for r in refs)
    assert p.n_solutions == p.n_formulations == 0


def test_reduced_binary_edit_uses_named_bounds(tmp_path, monkeypatch):
    """A formerly continuous variable can retain its pre-edit upper bound."""
    monkeypatch.chdir(tmp_path)
    p = Prg()
    p.x = V()
    p.cap = p.x <= 4
    p.cost = inf(-p.x)
    q = p.crumple()
    with pytest.raises(TypeError):
        q.variables[0].bnr = True
    q.overwrite = True
    q.x = V(bnr=True)
    q.cost = inf(-q.x)
    assert q.effective_bounds.upper[0] == 4
    assert highs._prepare_direct(q) is None
    assert not list(tmp_path.iterdir())
    q.opt()
    assert q.X[0] == [1] and q.obj() == -1
