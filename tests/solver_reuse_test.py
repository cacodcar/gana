"""Exercise public repeat solves with independent solution histories."""

import json
from typing import Any

import pytest
from highspy import Highs, HighsModelStatus, HighsStatus

from gana import Prg, V, inf


def _plan():
    p: Any = Prg("repeat")
    p.x, p.y = V(), V()
    p.need = p.x + p.y >= 10
    p.cost = inf(p.x + 2 * p.y)
    return p


def test_live_costs_and_saved_history(tmp_path, monkeypatch):
    """Only the first solve transfers a matrix. Removed costs become zero."""
    p = _plan()
    calls = []
    load = Highs.passModel

    def record(self, *args):
        calls.append(self)
        return load(self, *args)

    monkeypatch.setattr(Highs, "passModel", record)
    with p.reuse(solver=True) as active:
        assert active is p
        p.opt()
        first = p.formulation
        p.export_solution(tmp_path / "first.json")
        p.cost = inf(2 * p.x + p.y + 7)
        p.opt()
        assert first.getObjectiveValue() == 17
        p.cost = inf(p.y)
        p.opt()
        p.opt()
        assert list(first.getLp().col_cost_) == [0, 1]
        assert first.getObjectiveValue() == 0
    assert calls == [first]
    assert p.n_formulations == 1
    assert p.formulations == {0: first}
    assert p.n_solutions == 4
    assert p.X == {0: [10, 0], 1: [0, 10], 2: [10, 0], 3: [10, 0]}
    p.export_solution(tmp_path / "again.json", n_sol=0)
    assert (tmp_path / "first.json").read_bytes() == (
        tmp_path / "again.json"
    ).read_bytes()
    with pytest.raises(ValueError, match="formulation"):
        p.import_solution(tmp_path / "first.json")
    p.export_solution(tmp_path / "second.json", n_sol=1)
    assert (
        json.loads((tmp_path / "second.json").read_text())["objective_value"]
        == 17
    )


@pytest.mark.parametrize("solver", [False, True])
def test_keep_independent_models(solver):
    """Keeping formulations also keeps the old optimizer and its solution."""
    p = _plan()
    with p.reuse(solver=solver, keep_formulations=True):
        p.opt()
        first = p.formulation
        p.cost = inf(2 * p.x + p.y + 3)
        p.opt()
    assert p.n_formulations == p.n_solutions == 2
    assert first is p.formulations[0] and first is not p.formulation
    assert first.getSolution().col_value == [10, 0]
    assert first.getObjectiveValue() == 10
    assert p.formulation.getObjectiveValue() == 13


def test_block_keeps_earlier_models_and_releases_on_failure():
    """A live slot belongs to this program and this block only."""
    p, q = _plan(), _plan()
    p.opt()
    old = p.formulation
    with pytest.raises(RuntimeError, match="stop"):
        with p.reuse(solver=True):
            p.opt()
            live = p.formulation
            with p.reuse(), q.reuse(solver=True):
                q.opt()
                q.opt()
                p.cost = inf(2 * p.x + p.y)
                p.opt()
            assert live is p.formulation and live is not q.formulation
            message = "stop"
            raise RuntimeError(message)
    assert q.n_formulations == 1
    assert old.getSolution().col_value == [10, 0]
    p.opt()
    assert p.formulations == {0: old, 1: live, 2: p.formulation}
    assert p.formulation is not live
    assert p.n_solutions == 4


def test_same_shape_replacements_and_status():
    """A contradictory replacement cannot reuse a previous feasible solve."""
    p = _plan()
    p.cap = p.x + p.y <= 12
    with p.reuse(solver=True):
        p.opt()
        old = p.formulation
        p.overwrite = True
        p.need = p.x + p.y >= 13
        p.opt()
        assert old is not p.formulation
        assert p.formulation.getModelStatus() == HighsModelStatus.kInfeasible
        assert p.n_solutions == 1
        p.need = 2 * p.x + p.y >= 14
        p.opt()
        assert p.X == {0: [10, 0], 1: [7, 0]}
        assert p.n_formulations == 1


def test_mixed_columns_and_domain_edits():
    """Objective updates use solver order and rebuild on a new column map."""
    p: Any = Prg()
    p.x, p.idle, p.y = V(itg=True), V(), V(bnr=True)
    p.need = p.x + p.y >= 2.5
    p.cost = inf(p.x + 2 * p.y)
    with p.reuse(solver=True):
        p.opt()
        mixed = p.formulation
        p.cost = inf(2 * p.x + p.y + 4)
        p.opt()
        assert p.formulation is mixed
        assert mixed.getObjectiveValue() == 9
        assert p.X == {0: [3, None, 0], 1: [2, None, 1]}
        p.cost = inf(2 * p.x + p.y + p.idle)
        p.opt()
        extra = p.formulation
        assert extra is not mixed and p.X[2] == [2, 0, 1]
        with pytest.raises(TypeError):
            p.x[0].itg = False
        p.overwrite = True
        p.x = V()
        p.need = p.x + p.y >= 2.5
        p.cost = inf(2 * p.x + p.y + p.idle)
        p.opt()
        assert p.formulation is not extra and p.X[3] == [1.5, 0, 1]
        assert p.n_formulations == 1


def test_named_and_mutable_fallback(tmp_path, monkeypatch):
    """MPS requests and compatibility solves replace the live model."""
    monkeypatch.chdir(tmp_path)
    p = _plan()
    with p.reuse(solver=True):
        p.opt()
        direct = p.formulation
        p.opt(mps=True)
        assert (tmp_path / "repeat.mps").exists()
        assert p.formulation.getLp().col_names_ == ["V0", "V1"]
        p.opt()
        assert p.formulation is not direct
        assert not p.formulation.getLp().col_names_
        p.need.function._materialize()
        p.need |= 2 * p.x + p.y >= 10
        p.opt()
        assert p.X[3] == [5, 0]
        assert p.n_formulations == 1


def test_edited_reduced_bounds():
    """Changes to endpoints on a crumpled program affect the next solve."""
    p = _plan().crumple()
    with p.reuse(solver=True):
        p.opt()
        with pytest.raises(TypeError):
            p.effective_bounds.upper[0] = 4
        p.x_ub = p.x <= 4
        p.opt()
        assert p.X == {0: [10, 0], 1: [4, 6]}
        assert p.formulation.getObjectiveValue() == 16


@pytest.mark.parametrize("method", ["changeColsCost", "changeObjectiveOffset"])
def test_rejected_edit_rebuilds_current_objective(monkeypatch, method):
    """A rejected coefficient or offset cannot leave a partial objective."""
    p = _plan()
    with p.reuse(solver=True):
        p.opt()
        first = p.formulation
        monkeypatch.setattr(Highs, method, lambda *_: HighsStatus.kError)
        p.cost = inf(2 * p.x + p.y + 8)
        p.opt()
        assert p.formulation is not first
        assert p.formulation.getObjectiveValue() == 18
        assert p.n_formulations == 1 and p.n_solutions == 2


def test_offset_only_and_intervening_reduction():
    """A pure offset needs no cost edits, and reductions own their slots."""
    p = _plan()
    with p.reuse(solver=True):
        p.opt()
        first = p.formulation
        p.cost = inf(p.x + 2 * p.y - 3)
        p.opt()
        assert p.formulation is first
        assert p.formulation.getObjectiveValue() == 7
        other = p.crumple()
        p.opt()
        # Reduction reads the same declarations without replacing the solver.
        assert p.formulation is first
        assert p.formulations[1] is other
        assert p.formulation.getObjectiveValue() == 7
        assert p.n_formulations == 2
        assert p.n_solutions == 3


def test_failed_solve_retries_with_clean_model():
    """Do not reuse invalidated or unsolved HiGHS state."""
    p = _plan()
    with p.reuse(solver=True):
        p.opt()
        first = p.formulation
        first.clearModel()
        p.opt()
        assert p.formulation is not first
        assert p.X == {0: [10, 0], 1: [10, 0]}


def test_scope_options():
    """Nested blocks may share, but cannot change the retention policy."""
    p = _plan()
    with pytest.raises(TypeError, match="bool"), p.reuse(solver="highs"):
        pytest.fail("invalid solver option")
    with p.reuse(solver=True):
        with (
            pytest.raises(ValueError, match="Nested"),
            p.reuse(keep_formulations=True),
        ):
            pytest.fail("conflicting options")
        with p.reuse(solver=True):
            p.opt()
        p.opt()
        assert p.n_formulations == 1


def test_fresh_and_live_exports_match(tmp_path):
    """A new optimum and its versioned record agree with independent solves."""
    p, fresh = _plan(), _plan()
    with p.reuse(solver=True):
        for n, weight in enumerate((1, 3, 5, 1)):
            for program in (p, fresh):
                program.cost = inf(weight * program.x + 2 * program.y - n)
                program.opt()
            p.export_solution(tmp_path / "live.json")
            fresh.export_solution(tmp_path / "fresh.json")
            assert (tmp_path / "live.json").read_bytes() == (
                tmp_path / "fresh.json"
            ).read_bytes()
    assert p.X == fresh.X and p.n_formulations == 1
    assert fresh.n_formulations == 4


def test_live_transfer_error_leaves_prior_solution(monkeypatch):
    """After a rejected replacement the next solve rebuilds cleanly."""
    p = _plan()
    with p.reuse(solver=True):
        p.opt()
        first = p.formulation
        p.overwrite = True
        p.need = p.x + p.y >= 12
        with monkeypatch.context() as context:
            context.setattr(Highs, "passModel", lambda *_: HighsStatus.kError)
            with pytest.raises(RuntimeError, match="rejected"):
                p.opt()
        assert p.n_solutions == 1 and p.formulation is first
        p.opt()
        assert p.formulation is not first
        assert p.X == {0: [10, 0], 1: [12, 0]}


def test_switch_solver_and_return_to_highs(tmp_path, monkeypatch):
    """A Gurobi solve replaces the live slot without sharing backend state."""
    monkeypatch.chdir(tmp_path)
    p = _plan()
    with p.reuse(solver=True):
        p.opt()
        first = p.formulation
        p.cost = inf(2 * p.x + p.y)
        p.opt(using="gurobi")
        assert (tmp_path / "repeat.mps").is_file()
        assert p.formulation.ObjVal == 10
        p.opt()
        assert p.formulation is not first
        assert p.X == {0: [10, 0], 1: [0, 10], 2: [0, 10]}
        assert p.n_formulations == 1
