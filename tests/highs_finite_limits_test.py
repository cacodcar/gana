"""A finite bound must not disappear during HiGHS transfer."""

from math import inf, nextafter

import pytest
from highspy import Highs

from gana import Prg, V, sup
from gana.backends import _highs_solver, _highs_sparse
from gana.isolated import solve_highs


def scaled(factor=1e10):
    m = Prg("scale")
    m.x = V()
    m.limit = factor * m.x <= factor * 1e10
    m.guard = m.x <= 2e10
    m.cost = sup(m.x)
    return m


@pytest.mark.parametrize("mps", [False, True])
def test_preserve_finite_row(mps, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    safe = scaled(1)
    safe.opt(mps=mps)
    assert safe.obj() == 1e10
    path = tmp_path / "scale.mps"
    path.write_text("previous")
    m = scaled()
    with pytest.raises(ValueError, match="infinite_bound"):
        m.opt(mps=mps)
    assert m.n_solutions == 0
    assert path.read_text() == "previous"


def test_worker_preserves_previous_output(tmp_path):
    path = tmp_path / "solution.json"
    path.write_text("previous")
    with pytest.raises(RuntimeError, match="infinite_bound"):
        solve_highs(scaled, path)
    assert path.read_text() == "previous"


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("threshold", [1e16, 1e20])
def test_configured_threshold(tmp_path, sign, threshold):
    options = {"infinite_bound": threshold, "output_flag": False}
    model = Highs()
    for key, value in options.items():
        model.setOptionValue(key, value)
    stem = str(tmp_path / "bound")
    for size in (
        nextafter(threshold, 0),
        threshold,
        nextafter(threshold, inf),
    ):
        m = Prg()
        m.x = V(nn=False)
        m.cap = sign * m.x <= sign * size
        m.cost = sup(sign * m.x)
        m.mps(stem)
        data = _highs_sparse.arrays(m._native_export())
        if size < threshold:
            _highs_sparse.pass_arrays(model, data)
            named = _highs_solver.read_model(stem + ".mps", options)
            for solver in (model, named):
                assert solver.getLp().row_upper_[0] == sign * size
        else:
            with pytest.raises(ValueError, match="infinite_bound"):
                _highs_sparse.pass_arrays(model, data)
            with pytest.raises(ValueError, match="infinite_bound"):
                _highs_solver.read_model(stem + ".mps", options)


def test_rejected_rhs_keeps_reusable_solver():
    m = scaled(1)
    with m.reuse(solver=True):
        m.opt()
        previous = m.formulation
        m.limit |= 1e10 * m.x <= 1e20
        with pytest.raises(ValueError, match="infinite_bound"):
            m.opt()
        assert m.n_solutions == 1 and m.obj(n_sol=0) == 1e10
        assert m.formulation is previous
        assert previous.getLp().row_upper_[0] == 1e10
        m.limit |= m.x <= 1e10
        m.opt()
        assert m.obj() == 1e10


@pytest.mark.parametrize("mps", [False, True])
def test_reduced_upper_bound(mps, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = Prg()
    m.x = V()
    m.limit = m.x <= 1e20
    m.cost = sup(m.x)
    reduced = m.crumple()
    with pytest.raises(ValueError, match="infinite_bound"):
        reduced.opt(mps=mps)
