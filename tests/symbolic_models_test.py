"""Symbolic programs are printable, but must never reach solver compilation."""

from __future__ import annotations

import pytest

from gana import Prg, V, inf
from gana.symbolic.errors import SymbolicProgramError
from gana.syms import alpha, eta, theta


def _model():
    m = Prg("symbolic")
    m.x = V()
    m.limit = m.x <= alpha
    m.objective = inf(theta * m.x + eta)
    return m


def test_symbolic_objective_constraint_and_rendering():
    m = _model()
    assert m.is_symbolic
    assert r"\alpha" in m.limit.latex()
    assert r"\theta" in m.objective.latex()
    assert r"\eta" in m.objective.latex()
    assert m.active_objective is m.objective


@pytest.mark.parametrize(
    "method",
    ("opt", "solve", "mps", "lp", "gurobi", "ppopt", "crumple"),
)
def test_symbolic_program_solver_gates(method, tmp_path, monkeypatch):
    m = _model()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SymbolicProgramError):
        getattr(m, method)()
    assert not list(tmp_path.glob("*.mps"))
    assert not list(tmp_path.glob("*.lp"))
    assert m.n_formulations == 0


@pytest.mark.parametrize(
    "field", ("A", "A_sparse", "B", "C", "F", "G", "H")
)
def test_symbolic_program_does_not_export_numeric_matrices(field):
    m = _model()
    with pytest.raises(SymbolicProgramError):
        getattr(m, field)


def test_symbolic_program_detected_by_transitive_dependency():
    m = Prg()
    m.x = V()
    m.limit = m.x <= theta
    assert m.is_symbolic
    with pytest.raises(SymbolicProgramError):
        m.opt()


def test_library_symbols_are_independent_between_programs():
    a, b = Prg("one"), Prg("two")
    a.theta, b.theta = theta, theta
    assert a.theta is not b.theta
    assert a.theta is not theta
    assert b.theta is not theta
    assert a.theta.latex() == b.theta.latex() == r"\theta"
