"""The isolated solver must produce ordinary, verifiable Gana solutions."""

import json
import os
from multiprocessing import active_children
from pathlib import Path

import pytest

from gana import Prg, T, V, inf, isolated
from gana.backends import _highs_solver
from gana.backends.native.results import SolutionColumns
from gana.isolated import _build, _save, solve_highs
from tests.compatibility_inputs import materialized


def _mixed():
    p = Prg("mixed")
    p.units = V(itg=True, nn=False)
    p.flag = V(bnr=True)
    p.spare = V()
    p.floor = p.units >= -2.7
    p.limit = p.flag <= 1
    p.cost = inf(3 * p.units - p.flag + 9)
    return p


def _legacy():
    p = _mixed()
    p.floor.function._materialize()
    with pytest.raises(TypeError):
        p.floor[0].function.A[:1] = [-1]
    return p


def _reduced():
    p = Prg("reduced")
    p.x, p.y = V(), V(bnr=True)
    p.floor = p.x + p.y >= 3
    p.cap = p.x <= 2
    p.cost = inf(p.x + 4 * p.y + 7)
    return p.crumple()


def _infeasible():
    p = _mixed()
    p.conflict = p.units <= -3
    return p


def _parametric():
    p = Prg()
    p.x, p.t = V(), T(_=[(0, 1)])
    p.limit = p.x <= p.t
    p.cost = inf(p.x)
    return p


def _tracked():
    Path("builder.pid").write_text(str(os.getpid()), encoding="ascii")
    return _mixed()


@pytest.mark.parametrize("factory", [_mixed, _legacy, _reduced])
def test_matches_ordinary_solve(tmp_path, monkeypatch, factory):
    """Preserve names, bounds, omission, offsets and reduction metadata."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "isolated result.json"
    expected = factory()
    expected.opt()
    expected.export_solution("expected.json")
    assert solve_highs(factory, path, options={"threads": 1}) == "optimal"
    assert path.read_bytes() == Path("expected.json").read_bytes()
    rebuilt = factory()
    rebuilt.import_solution(path)
    assert rebuilt.n_solutions == 1 and rebuilt.n_formulations == 0
    assert rebuilt.obj() == expected.obj()
    assert rebuilt.X[0] == expected.X[0]
    if factory is _reduced:
        assert rebuilt.obj() == 13
        assert list(rebuilt.recover()["x"].values()) == [2]
    else:
        assert rebuilt.X[0] == [-2, 1, None]
        assert rebuilt.obj() == 2


@pytest.mark.parametrize("compact", [True, False])
def test_transfer_after_row_edit(tmp_path, compact):
    """Recover mixed decision IDs and omit the spare after a row edit."""
    p = _mixed()
    p.floor.function._materialize()
    with pytest.raises(TypeError):
        p.floor[0].function.A[:1] = [-2]
    p.floor |= 2 * p.units >= -2.7
    p.floor.function._materialize()
    p.overwrite = True
    p.floor = materialized(p.floor)
    columns = _build(lambda: p, tmp_path, compact=compact)
    filename = "program.npz" if compact else "program.mps"
    assert (tmp_path / filename).is_file()
    _highs_solver.run_worker(tmp_path, {"output_flag": False})
    path = tmp_path / "edited.json"
    assert _save(tmp_path, columns, path) == "optimal"
    p.import_solution(path)
    assert p.X[0] == [-1, 1, None]
    assert p.obj() == 5


def test_builder_has_exited_before_solver(tmp_path, monkeypatch):
    """The solver must never overlap the full builder address space."""
    monkeypatch.chdir(tmp_path)
    launch = isolated._run
    starts = []

    def check_exit(directory, settings):
        pid = int(Path("builder.pid").read_text())
        assert pid != os.getpid()
        assert all(child.pid != pid for child in active_children())
        starts.append(directory)
        launch(directory, settings)

    monkeypatch.setattr(isolated, "_run", check_exit)
    result = tmp_path / "solved.json"
    assert solve_highs(_tracked, result) == "optimal"
    assert len(starts) == 1 and not starts[0].exists()
    assert not Path("mixed.mps").exists()
    changed = _mixed()
    changed.extra = changed.units >= 0
    with pytest.raises(ValueError, match="fingerprint"):
        changed.import_solution(result)
    assert changed.n_solutions == 0


def test_failure_keeps_previous_file(tmp_path):
    """An infeasible solve or a worker error cannot publish stale data."""
    path = tmp_path / "existing.json"
    path.write_bytes(b"prior")
    assert solve_highs(_infeasible, path) is None
    assert path.read_bytes() == b"prior"
    with pytest.raises(RuntimeError, match="rejected option"):
        solve_highs(_mixed, path, options={"not_a_highs_option": True})
    assert path.read_bytes() == b"prior"
    with pytest.raises(ValueError, match="multiparametric"):
        solve_highs(_parametric, path)
    assert path.read_bytes() == b"prior"


def test_bad_arguments_before_solving(tmp_path):
    with pytest.raises(ValueError, match="destination"):
        solve_highs(_mixed, tmp_path / "invalid.mps")
    with pytest.raises(TypeError, match="Prg"):
        _build(dict, tmp_path)
    with pytest.raises(ValueError, match="rejected option"):
        _highs_solver.read_model("absent", {"invalid": 3})


@pytest.mark.parametrize(
    "data, message",
    [
        ("optimal,2,2\nV0,2\nV0,3\n", "duplicate"),
        ("optimal,2,1\nV1,2\n", "Missing"),
        ("optimal,2,1\nV0,nan\n", "finite"),
    ],
)
def test_corrupt_worker_result(tmp_path, data, message):
    columns = SolutionColumns(b"V", "sha256:" + "0" * 64)
    (tmp_path / "primal.csv").write_text(data, encoding="ascii")
    dest = tmp_path / "result.json"
    with pytest.raises(ValueError, match=message):
        _save(tmp_path, columns, dest)
    assert not dest.exists()


def test_incumbent_round_trip(tmp_path, monkeypatch):
    """A feasible result at a limit must retain its incumbent status."""
    columns = _build(_mixed, tmp_path)

    def limited(_model):
        return iter([("V0", -1.0), ("X1", 1.0)]), 5.0, False

    monkeypatch.setattr(_highs_solver, "solve", limited)
    _highs_solver.run_worker(tmp_path, {"output_flag": False})
    dest = tmp_path / "result.json"
    assert _save(tmp_path, columns, dest) == "incumbent"
    assert json.loads(dest.read_text())["status"] == "incumbent"
    p = _mixed()
    p.import_solution(dest)
    assert p.obj() == 5 and p.X[0] == [-1, 1, None]
