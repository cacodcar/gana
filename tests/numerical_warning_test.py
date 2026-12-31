"""Numerical warnings must preserve results, solver settings and history."""

import json
import warnings
from pathlib import Path

import pytest

from gana import NumericalWarning, Prg, V, inf, sup
from gana.isolated import solve_gurobi, solve_highs

from .exact_inputs import integer


def _spread():
    p = Prg("spread")
    p.x, p.y = V(), V()
    p.cap = p.x + 1e9 * p.y <= 1
    p.cost = inf(1e9 * p.x + p.y)
    return p


@pytest.mark.parametrize(
    ("solver", "mps"), [("highs", False), ("highs", True), ("gurobi", False)]
)
def test_coefficient_ranges_reach_the_caller(
    tmp_path, monkeypatch, solver, mps
):
    monkeypatch.chdir(tmp_path)
    p = _spread()
    with pytest.warns(NumericalWarning) as record:
        p.opt(using=solver, mps=mps)
    assert len(record) == 1
    assert Path(record[0].filename).name == Path(__file__).name
    message = str(record[0].message)
    assert "spread" in message and "matrix" in message and "row 0" in message
    assert "objective" in message and "column 1" in message
    assert p.obj() == 0 and p.diagnostics().max_row_violation == 0
    assert p.status == "optimal" and p.tol is None


def test_no_warning_for_uniform_coefficients_or_objective_offset():
    p = Prg()
    p.x, p.y = V(), V()
    p.cap = 1e6 * p.x + 1e6 * p.y <= 1e6
    p.goal = inf(p.x + 0 * p.y + 1e12)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        p.opt()
        assert p.diagnostics().objective_error == 0
        assert p.obj() == 1e12


def test_promotion_before_solve_and_reuse_after_edit():
    p = _spread()
    with warnings.catch_warnings(), p.reuse(solver=True):
        warnings.simplefilter("error", NumericalWarning)
        with pytest.raises(NumericalWarning, match="scaling"):
            p.opt()
        assert p.n_formulations == p.n_solutions == 0
        p.overwrite = True
        p.cap = p.x + p.y <= 1
        p.cost = inf(p.x + p.y)
        p.opt()
        assert p.obj() == 0
        p.new = p.x + 1e9 * p.y <= 2
        with pytest.raises(NumericalWarning, match="row 1"):
            p.opt()
        assert p.n_solutions == 1


@pytest.mark.parametrize("solve", [solve_highs, solve_gurobi])
def test_isolated_warning_precedes_replacement(tmp_path, solve):
    path = tmp_path / "saved.json"
    path.write_bytes(b"previous result")
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        with pytest.raises(NumericalWarning, match="matrix"):
            solve(_spread, path)
    assert path.read_bytes() == b"previous result"
    with pytest.warns(NumericalWarning, match="objective"):
        assert solve(_spread, path) == "optimal"
    p = _spread()
    p.import_solution(path)
    assert p.obj() == 0 and p.diagnostics().solver is None


def test_exact_scaling_is_checked_before_solver_transfer():
    p = Prg()
    p.x, p.y = V(), V()
    p.cap = integer(2**140) * p.x + p.y <= integer(2**140)
    p.goal = inf(p.x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        with pytest.raises(NumericalWarning, match="matrix"):
            p.opt()
    assert not p.n_formulations


def _write(path, x, y, value):
    path.write_text(json.dumps([{"V0": x, "V1": y}, value]))


def test_one_warning_for_multiple_residuals_and_no_repeat_on_read(tmp_path):
    p = Prg()
    p.x, p.y = V(itg=True), V()
    p.cap = 0.125 * p.x <= 0.125
    p.balance = p.y == 0
    p.cost = inf(p.x + p.y)
    path = tmp_path / "point.json"
    dx, dy = 2**-22, 2**-24
    _write(path, 1 + dx, -dy, 1 + dx - dy + 2**-25)
    with pytest.warns(NumericalWarning, match="Imported") as record:
        p.import_solution(path)
        report = p.diagnostics()
    assert len(record) == 1
    message = str(record[0].message)
    assert "row 1 violation" in message and "scaled row 0" in message
    assert "integrality violation" in message and "column 0" in message
    assert "bound violation" in message and "column 1" in message
    assert "objective discrepancy" in message and "tolerance " not in message
    assert report.max_integrality_violation == dx
    assert report.max_bound_violation == dy
    assert report.objective_error == 2**-25


def test_scaled_residual_can_warn_without_a_large_raw_error(tmp_path):
    p = Prg()
    p.x = V()
    p.cap = 2**-10 * p.x <= 0
    p.goal = inf(p.x)
    path = tmp_path / "point.json"
    path.write_text(json.dumps([[2**-22], 2**-22]))
    with pytest.warns(NumericalWarning, match="scaled row 0"):
        p.import_solution(path)
    assert p.diagnostics().max_row_violation < 1e-9


def test_rejected_or_interrupted_import_preserves_prior_history(tmp_path):
    p = Prg(history_limit=1)
    p.x = V()
    p.cap = p.x <= 1
    p.goal = sup(p.x)
    p.opt()
    prior = p.solution
    path = tmp_path / "point.json"
    p.export_solution(path)
    valid = json.loads(path.read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        for delta, failure in ((2**-25, NumericalWarning), (1, ValueError)):
            valid["values"]["V0"] = valid["objective_value"] = 1 + delta
            path.write_text(json.dumps(valid))
            with pytest.raises(failure):
                p.import_solution(path)
            assert p.solution is prior and p.n_solutions == 1
            assert p.diagnostics().max_row_violation == 0


def test_reentrant_warning_cannot_attach_a_stale_result(tmp_path, monkeypatch):
    p = Prg()
    p.x = V()
    p.goal = inf(p.x)
    path = tmp_path / "point.json"
    path.write_text(json.dumps([[1], 1 + 2**-25]))

    def edit(*args, **kwargs):
        p.cap = p.x <= 0

    with warnings.catch_warnings():
        warnings.simplefilter("always", NumericalWarning)
        monkeypatch.setattr(warnings, "showwarning", edit)
        with pytest.raises(ValueError, match="changed during import"):
            p.import_solution(path)
    assert not p.n_solutions


@pytest.mark.parametrize("mps", [False, True])
def test_active_tolerance_and_solver_result(tmp_path, monkeypatch, mps):
    """Inject a controlled solver point, independent of presolve versions."""
    monkeypatch.chdir(tmp_path)
    p = Prg(tol=1e-10)
    p.x = V()
    p.cap = p.x <= 1
    p.goal = sup(p.x)
    backend = p._highs_backend()
    solve = backend.optimize
    delta = 2**-31

    def perturb(model, *, columns):
        values, cost, status = solve(model, columns=columns)
        if columns is None:
            values["V0"] += delta
        else:
            values.values[0] += delta
        return values, cost - delta, status

    monkeypatch.setattr(backend, "optimize", perturb)
    with pytest.warns(NumericalWarning, match="primal tolerance 1e-10"):
        p.opt(mps=mps)
    assert p.obj() == 1 + delta
    assert p.diagnostics().max_row_violation == delta
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        with pytest.raises(NumericalWarning, match="row 0"):
            p.opt(mps=mps)
    assert p.n_solutions == 1 and p.obj(0) == 1 + delta


def test_large_offset_roundoff_and_whole_unit_loss(tmp_path):
    p = Prg()
    p.x = V()
    p.cost = inf(p.x + 1e9)
    path = tmp_path / "result.json"
    path.write_text(json.dumps([[0.1], 1e9 + 0.1]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        p.import_solution(path)
        assert 0 < p.diagnostics().objective_error < 1e-7

    q = Prg()
    q.x = V()
    n = 2**55
    q.goal = sup(integer(n + 1) * q.x)
    path.write_text(json.dumps([[1], -float(n)]))
    with pytest.warns(NumericalWarning, match="objective discrepancy 1"):
        q.import_solution(path)
    assert q.diagnostics().recomputed_objective == n + 1


def test_warning_callback_invalidates_solver_candidate(monkeypatch):
    p = Prg()
    p.x = V()
    p.cap = p.x <= 3
    p.goal = inf(p.x)
    backend = p._highs_backend()
    solve = backend.optimize

    def perturb(model, *, columns):
        values, cost, status = solve(model, columns=columns)
        return values, cost + 0.25, status

    def edit(*args, **kwargs):
        p.floor = p.x >= 1

    monkeypatch.setattr(backend, "optimize", perturb)
    with warnings.catch_warnings():
        warnings.simplefilter("always", NumericalWarning)
        monkeypatch.setattr(warnings, "showwarning", edit)
        with pytest.raises(ValueError, match="changed during solve"):
            p.opt()
    assert p.n_solutions == 0 and not p.X
