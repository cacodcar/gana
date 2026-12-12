"""Check Gurobi transfer, process boundaries and reconstruction."""

import os
from multiprocessing import active_children
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import pytest
from gurobipy import GRB
from scipy.sparse import csr_matrix

from gana import Prg, V, inf, isolated
from gana.backends import _gurobi_solver


def _build():
    p = Prg("mixed")
    p.x, p.on, p.y = V(itg=True, nn=False), V(bnr=True), V()
    p.minimum = p.x >= -2.5
    p.limit = p.x + p.on >= -1
    p.link = p.y == 3 * p.on
    p.cost = inf(p.x - p.y + 8)
    return p.crumple()


def _tracked():
    Path("worker.pid").write_text(str(os.getpid()), encoding="ascii")
    return _build()


def _infeasible():
    p = Prg()
    p.x = V()
    p.left, p.right = p.x <= 2, p.x >= 3
    p.cost = inf(p.x)
    return p


def test_isolated_recovery_matches_ordinary_gurobi(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = isolated._run_gurobi
    paths = []

    def launch(directory, settings):
        pid = int(Path("worker.pid").read_text())
        assert pid != os.getpid()
        assert all(child.pid != pid for child in active_children())
        paths.append(directory)
        run(directory, settings)

    monkeypatch.setattr(isolated, "_run_gurobi", launch)
    options = {"Threads": 1, "OutputFlag": 0}
    path = tmp_path / "new.json"
    assert isolated.solve_gurobi(_tracked, path, options=options) == "optimal"
    assert paths and not paths[0].exists()
    assert not list(tmp_path.glob("*.mps"))
    r = _build()
    r.import_solution(path)
    assert r.obj() == 3
    assert list(r.recover()["y"].values()) == [3]
    assert r.n_formulations == 0
    expected = _build()
    expected.opt(using="gurobi")
    expected.export_solution("expected.json")
    expected.formulation.dispose()
    assert Path("expected.json").read_bytes() == path.read_bytes()


def test_solver_failure_preserves_file(tmp_path):
    path = tmp_path / "result.json"
    path.write_bytes(b"previous")
    assert isolated.solve_gurobi(_infeasible, path) is None
    assert path.read_bytes() == b"previous"
    with pytest.raises(RuntimeError, match="Gurobi"):
        isolated.solve_gurobi(_build, path, options={"unknown_param": 1})
    assert path.read_bytes() == b"previous"


def test_incumbent_is_named_and_not_promoted(tmp_path):
    model = SimpleNamespace(
        Status=GRB.TIME_LIMIT,
        SolCount=1,
        ObjVal=3.125,
        NumVars=1,
        getVars=lambda: [SimpleNamespace(VarName="V4", X=-2.5)],
    )
    path = tmp_path / "primal.csv"
    _gurobi_solver._write(model, path)
    assert path.read_text().splitlines() == ["incumbent,3.125,1", "V4,-2.5"]


def test_identity_export_shares_matrix_and_drops_snapshot(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.x, m.y = V(), V()
    m.limit = m.x + m.y >= 3
    m.cost = inf(m.x + 2 * m.y)
    export = m._native_export
    optimize = m._optimize_gurobi
    snapshots = []

    def capture():
        snapshot = export()
        snapshots.append(ref(snapshot))
        return snapshot

    def verify(model):
        assert snapshots and snapshots[-1]() is None
        return optimize(model)

    snapshot = export()
    sentinel = object()
    assert (
        snapshot.sparse_matrix(snapshot.selected, lambda *_a, **_kw: sentinel)
        is sentinel
    )
    matrix = snapshot.sparse_matrix(snapshot.selected, csr_matrix)
    assert matrix.toarray().tolist() == [[-1, -1]]
    monkeypatch.setattr(m, "_native_export", capture)
    monkeypatch.setattr(m, "_optimize_gurobi", verify)
    m.opt(using="gurobi")
    m.formulation.dispose()
    assert m.obj() == 3
    assert Path(f"{m.name}.mps").exists()


@pytest.mark.parametrize("integer_first", [True, False])
def test_slice_only_when_general_integers_change_order(integer_first):
    m = Prg()
    m.a, m.b = V(itg=integer_first), V(itg=not integer_first)
    m.cap = 3 * m.a + 2 * m.b <= 12
    export = m._native_export()
    assert isinstance(export.selected, range) is not integer_first
    result = export.sparse_matrix(export.selected, csr_matrix)
    expected = [[2, 3]] if integer_first else [[3, 2]]
    assert result.toarray().tolist() == expected
