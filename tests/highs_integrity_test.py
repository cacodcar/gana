"""Solver transfers must preserve the feasible region."""

import pytest
from highspy import Highs, HighsStatus

from gana import Prg, V, inf, sup
from gana.isolated import solve_highs


def _tiny():
    """Dropping the first row doubles the reported optimum."""
    p = Prg()
    p.x = V()
    p.cap = 1e-10 * p.x <= 1
    p.box = p.x <= 2e10
    p.cost = sup(p.x)
    return p


@pytest.mark.parametrize("mps", [False, True])
def test_lost_coefficient(tmp_path, monkeypatch, mps):
    monkeypatch.chdir(tmp_path)
    p = _tiny()
    with pytest.raises(ValueError, match="Rescale"):
        p.opt(mps=mps)
    assert p.n_solutions == 0


def test_worker_rejects_coefficient_loss(tmp_path):
    path = tmp_path / "solution.json"
    with pytest.raises(RuntimeError, match="Rescale"):
        solve_highs(_tiny, path)
    assert not path.exists()


@pytest.mark.parametrize(
    "lo,hi,expected", [(0, 0.5, 0), (0.5, 2, 1), (0.2, 0.8, None)]
)
def test_reduced_binary_interval(lo, hi, expected):
    p = Prg()
    p.x = V()
    p.floor = p.x >= lo
    p.cap = p.x <= hi
    p.cost = inf(-p.x)
    q = p.crumple()
    q.overwrite = True
    q.x = V(bnr=True)
    q.cost = inf(q.x if expected == 1 else -q.x)
    q.opt()
    if expected is None:
        assert q.status == "infeasible"
    else:
        assert q.X[0] == [expected]


@pytest.mark.parametrize("method", ["passModel", "readModel"])
def test_unrelated_warning_with_cancelled_term(tmp_path, monkeypatch, method):
    """A stored zero can disappear without changing the constraint."""
    monkeypatch.chdir(tmp_path)
    load = getattr(Highs, method)

    def warn(model, *args):
        assert load(model, *args) != HighsStatus.kError
        return HighsStatus.kWarning

    monkeypatch.setattr(Highs, method, warn)
    p = Prg()
    p.x, p.y = V(), V()
    p.cap = p.x + p.y - p.y <= 1
    p.cost = sup(p.x)
    p.opt(mps=method == "readModel")
    assert p.obj() == 1
