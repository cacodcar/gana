"""Check solver configuration independently of numerical residuals."""

import json
from fractions import Fraction

import pytest
from highspy import Highs

from gana import Prg, V, inf, sup
from gana.isolated import solve_gurobi, solve_highs

from .exact_inputs import integer


def _sensitive():
    n = 2**28
    p = Prg(tol=1e-10)
    p.x, p.y = V(), V()
    p.a = p.x + p.y <= 3.75
    p.b = p.x + (1 + 1 / n) * p.y <= 3.75 + 2.5 / n
    p.goal = sup(n * p.x + (n + 0.5) * p.y - n * 3.75)
    return p


@pytest.mark.parametrize("mps", [False, True])
def test_primal_option_and_exact_vertex(tmp_path, monkeypatch, mps):
    monkeypatch.chdir(tmp_path)
    p = _sensitive()
    p.opt(mps=mps)
    assert p.formulation.getOptions().primal_feasibility_tolerance == 1e-10
    assert p.X[0] == [1.25, 2.5]
    assert p.obj() == 1.25
    p.tol = None
    report = p.diagnostics()
    assert report.solver == "highs"
    assert report.primal_tolerance == 1e-10
    assert (
        report.integer_tolerance
        == Highs().getOptions().mip_feasibility_tolerance
    )
    assert report.max_row_violation == report.objective_error == 0
    assert report.row is report.integer_column is None
    assert report.recomputed_objective == p.obj()


def test_reuse_retains_settings_only_while_unchanged():
    p = _sensitive()
    with p.reuse(solver=True):
        p.opt()
        original = p.formulation
        p.opt()
        assert p.formulation is original
        for tol in (None, 1e-10):
            p.tol = tol
            p.opt()
            expected = tol or Highs().getOptions().primal_feasibility_tolerance
            assert p.diagnostics().primal_tolerance == expected
            assert (
                p.formulation.getOptions().primal_feasibility_tolerance
                == expected
            )
        assert p.obj() == 1.25
        assert p.n_formulations == 1


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_tolerance(value):
    p = Prg(tol=1e-8)
    with pytest.raises(ValueError, match="tol"):
        p.tol = value
    assert p.tol == 1e-8


@pytest.mark.parametrize("value", [True, "1e-8"])
def test_nonnumeric_tolerance(value):
    with pytest.raises(TypeError, match="tol"):
        Prg(tol=value)


@pytest.mark.parametrize("mps", [True, False])
def test_solver_rejects_tolerance_before_replacing_history(
    tmp_path, monkeypatch, mps
):
    monkeypatch.chdir(tmp_path)
    p = _sensitive()
    p.opt()
    p.tol = 1e-14
    with pytest.raises(ValueError, match="tol"):
        p.opt(mps=mps)
    assert p.n_solutions == p.n_formulations == 1
    assert p.obj(0) == 1.25
    assert not (tmp_path / "prog.mps").exists()
    with pytest.raises(ValueError, match="current"):
        p.diagnostics()


@pytest.mark.parametrize("options", [{}, {"log_file": ""}])
def test_isolated_uses_factory_tolerance(tmp_path, options):
    options = {**options, "output_flag": False}
    path = tmp_path / "sol.json"
    assert solve_highs(_sensitive, path, options=options) == "optimal"
    p = _sensitive()
    p.import_solution(path)
    assert p.obj() == 1.25
    assert p.diagnostics().solver is None
    assert "primal_feasibility_tolerance" not in options


def _invalid_for_backend():
    p = _sensitive()
    p.tol = 1e-14
    return p


def test_isolated_override_and_failure_preserve_destination(tmp_path):
    path = tmp_path / "saved.json"
    opts = {"primal_feasibility_tolerance": 1e-10}
    solve_highs(_invalid_for_backend, path, options=opts)
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="tolerance"):
        solve_highs(_invalid_for_backend, path)
    assert path.read_bytes() == before


def _gurobi():
    p = Prg(tol=1e-9)
    p.x = V()
    p.bound = p.x <= 7
    p.goal = sup(p.x)
    return p


def test_gurobi_primal_setting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _gurobi()
    p.opt(using="gurobi")
    assert p.formulation.Params.FeasibilityTol == 1e-9
    report = p.diagnostics()
    assert report.solver == "gurobi"
    assert report.primal_tolerance == 1e-9
    assert report.integer_tolerance == p.formulation.Params.IntFeasTol
    assert report.recomputed_objective == 7
    p.tol = 1e-10
    with pytest.raises(ValueError, match="tol"):
        p.opt(using="gurobi")
    assert p.n_solutions == 1


def test_isolated_gurobi_precedence(tmp_path):
    path = tmp_path / "saved.json"
    opts = {"OutputFlag": 0, "feasibilitytol": 1e-9}
    assert solve_gurobi(_invalid_for_backend, path, options=opts) == "optimal"
    with pytest.raises((RuntimeError, ValueError), match=r"[Tt]ol"):
        solve_gurobi(_invalid_for_backend, path)


def test_diagnostics_remeasure_imported_rows_and_integrality(tmp_path):
    p = Prg()
    p.x, p.y = V(itg=True), V()
    p.cap = 0.125 * p.x + 0.0625 * p.y <= 0.25
    p.balance = p.y == 2
    p.goal = inf(p.x + 2 * p.y)
    dx, dy = 2**-21, 2**-24
    path = tmp_path / "point.json"
    path.write_text(
        json.dumps([{"V0": 1 + dx, "V1": 2 - dy}, 5 + dx - 2 * dy + 2**-25])
    )
    p.import_solution(path)
    info = p.diagnostics()
    assert info.row == 1 and info.max_row_violation == dy
    assert (
        info.scaled_row == 0 and info.max_scaled_row_violation == dx - dy / 2
    )
    assert info.integer_column == 0 and info.max_integrality_violation == dx
    assert info.max_bound_violation == 0 and info.bound_column is None
    assert info.objective_error == 2**-25
    assert info.recomputed_objective == 5 + dx - 2 * dy
    assert info.solver is info.primal_tolerance is None
    p.extra = p.x <= 3
    with pytest.raises(ValueError, match="current"):
        p.diagnostics()


def test_diagnostics_exact_rows_and_omitted_decision(tmp_path):
    p = Prg()
    p.x, p.unused = V(), V()
    big = 2**140
    p.row = integer(big) * p.x <= integer(big + 1)
    p.goal = inf(integer(big) * p.x - integer(big))
    assert p._native_export() is None
    path = tmp_path / "point.json"
    path.write_text(json.dumps([{"V0": 1}, 0]))
    p.import_solution(path)
    assert p.diagnostics().recomputed_objective == 0
    assert p.diagnostics().row is None


def test_reduced_bound_and_tiny_cost(tmp_path):
    p = Prg()
    p.x = V()
    p.limit = p.x <= 1
    p.goal = inf(p.x + 3)
    r = p.crumple()
    value = 1 + 2**-25
    path = tmp_path / "point.json"
    path.write_text(json.dumps([[value], 3 + value]))
    r.import_solution(path)
    info = r.diagnostics()
    assert info.bound_column == 0
    assert info.max_bound_violation == Fraction(1, 2**25)
    assert info.objective_error == 0


def test_report_exposes_rounding_but_keeps_wide_declared_value(tmp_path):
    n = 2**55
    p = Prg()
    p.x = V()
    p.goal = sup(integer(n + 1) * p.x)
    path = tmp_path / "wide.json"
    path.write_text(json.dumps([[1], -float(n)]))
    p.import_solution(path)
    report = p.diagnostics()
    assert report.recomputed_objective == n + 1
    assert report.objective_error == 1


def test_current_result_only_and_no_inherited_settings(tmp_path):
    p = _sensitive()
    with pytest.raises(ValueError, match="current"):
        p.diagnostics()
    p.opt()
    path = tmp_path / "saved.json"
    p.export_solution(path)
    p.import_solution(path)
    assert p.diagnostics().solver is None
    assert p.diagnostics().recomputed_objective == 1.25
    p.block = p.x >= 10
    p.opt()
    assert p.status == "infeasible"
    with pytest.raises(ValueError, match="current"):
        p.diagnostics()


def test_wide_omitted_columns_remain_independent_of_public_history(tmp_path):
    p = Prg()
    p.x, p.unused = V(), V()
    p.cap = integer(2**140) * p.x <= integer(2**140)
    p.goal = inf(p.x)
    path = tmp_path / "exact.json"
    path.write_text(json.dumps([{"V0": 1}, 1]))
    p.import_solution(path)
    p.X[0][0] = 7
    assert p.diagnostics().max_row_violation == 0
    assert p.diagnostics().recomputed_objective == 1
