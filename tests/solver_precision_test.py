"""Exercise the floating-point boundaries of solver transfer and recovery."""

import json
from math import inf, nextafter

import pytest
from highspy import HighsStatus

from gana import Prg, V, sup
from gana.backends import _highs_solver, _highs_sparse
from gana.isolated import solve_highs


def _model(cost=1e20, coefficient=1):
    m = Prg("limits")
    m.x = V()
    m.cap = coefficient * m.x <= 1
    m.value = sup(cost * m.x)
    return m


def _load(m, stem, options, named):
    if named:
        m.mps(stem)
        return _highs_solver.read_model(stem + ".mps", options)
    solver = _highs_solver._configured(options)
    data = _highs_sparse.arrays(m._native_export())
    if _highs_sparse.pass_arrays(solver, data) == HighsStatus.kError:
        message = "HiGHS rejected the sparse formulation"
        raise RuntimeError(message)
    return solver


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("threshold", [1e16, 1e20])
@pytest.mark.parametrize("sign", [-1, 1])
def test_cost_threshold(tmp_path, named, threshold, sign):
    options = {"infinite_cost": threshold, "output_flag": False}
    stem = str(tmp_path / "cost")
    safe = sign * nextafter(threshold, 0)
    lp = _load(_model(safe), stem, options, named).getLp()
    assert list(lp.col_cost_) == [-safe]
    for magnitude in (threshold, nextafter(threshold, inf)):
        with pytest.raises(ValueError, match="infinite_cost"):
            _load(_model(sign * magnitude), stem, options, named)


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("small,large", [(1e-9, 1e15), (1e-7, 1e12)])
def test_matrix_thresholds(tmp_path, named, sign, small, large):
    options = {
        "small_matrix_value": small,
        "large_matrix_value": large,
        "output_flag": False,
    }
    stem = str(tmp_path / "coefficient")

    def transfer(value):
        return _load(_model(1, sign * value), stem, options, named)

    for value in (nextafter(small, inf), nextafter(large, 0)):
        assert list(transfer(value).getLp().a_matrix_.value_) == [sign * value]
    for value in (nextafter(small, 0), small):
        with pytest.raises(ValueError, match="Rescale"):
            transfer(value)
    for value in (large, nextafter(large, inf)):
        with pytest.raises((ValueError, RuntimeError), match="HiGHS"):
            transfer(value)


@pytest.mark.parametrize(
    "cost,coefficient", [(1e20, 2), (1, 1e-10), (1, 1e16)]
)
def test_rejected_batch_preserves_solver(cost, coefficient):
    m = _model(1)
    with m.reuse(solver=True):
        m.opt()
        previous = m.formulation
        m.cap |= coefficient * m.x <= 1
        m.next_cost = sup(cost * m.x)
        with pytest.raises((ValueError, RuntimeError), match="Rescale"):
            m.opt()
        assert m.n_solutions == 1 and m.current_solution_id is None
        assert m.obj(n_sol=0) == 1
        assert list(previous.getLp().a_matrix_.value_) == [1]
        assert list(previous.getLp().col_cost_) == [-1]
        m.cap |= 2 * m.x <= 1
        m.repaired = sup(3 * m.x)
        m.opt()
        assert m.current_solution_id == 1 and m.obj() == 1.5


def test_isolated_cost_rejection(tmp_path):
    path = tmp_path / "saved.json"
    path.write_bytes(b"prior")
    with pytest.raises(RuntimeError, match="infinite_cost"):
        solve_highs(_model, path)
    assert path.read_bytes() == b"prior"


@pytest.mark.parametrize("offset", [1e12, -1e12])
@pytest.mark.parametrize("named", [False, True])
def test_round_trip_rounded_offset(offset, named, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.x = V()
    m.limit = m.x <= 0.3
    m.cost = sup(offset + m.x)
    m.opt(mps=named)
    path = tmp_path / "point.json"
    m.export_solution(path)
    m.import_solution(path)
    assert m.obj() == offset + 0.3 and m.X[1] == [0.3]
    data = json.loads(path.read_text())
    data["objective_value"] = nextafter(offset + 0.3, inf)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="objective"):
        m.import_solution(path)
    assert m.n_solutions == 2
