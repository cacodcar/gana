"""Check the public HiGHS workflow with and without a named MPS."""

import json

import pytest
from highspy import Highs, HighsStatus

from gana import I, Prg, V, inf, sigma
from tests.compatibility_inputs import materialized


def _order():
    p = Prg("order")
    p.units, p.unused, p.flag = V(itg=True), V(), V(bnr=True)
    p.demand = p.units + p.flag >= 2.5
    p.cost = inf(2 * p.units - p.flag + 3.5)
    return p


@pytest.mark.parametrize("options", [{}, {"mps": False}])
def test_default_passes_arrays(tmp_path, monkeypatch, options):
    """Preserve a previous file and recover IDs after integer reordering."""
    monkeypatch.chdir(tmp_path)
    p = _order()
    path = tmp_path / "order.mps"
    path.write_bytes(b"previous export")

    def unexpected(*args):
        pytest.fail("Eligible HiGHS solves must avoid the MPS round trip")

    with monkeypatch.context() as direct:
        direct.setattr(Highs, "readModel", unexpected)
        direct.setattr(Prg, "_write_native_mps", unexpected)
        p.opt(**options)
    assert path.read_bytes() == b"previous export"
    assert not p.formulation.getLp().col_names_
    assert p.X[0] == [2, None, 1]
    assert p.obj() == 6.5
    p.export_solution("direct.json")
    p.opt(mps=True)
    assert p.formulation.getLp().col_names_ == ["X2", "V0"]
    assert p.n_solutions == p.n_formulations == 2
    assert p.X[1] == p.X[0]
    p.export_solution("named.json")
    assert json.loads((tmp_path / "direct.json").read_text()) == json.loads(
        (tmp_path / "named.json").read_text()
    )
    p.mps("explicit")
    assert path.read_bytes() == (tmp_path / "explicit.mps").read_bytes()


def test_scalar_account_objective(tmp_path, monkeypatch):
    """A single registered spend variable can be the entire objective."""
    monkeypatch.chdir(tmp_path)
    p = Prg("account")
    p.quantity, p.spend = V(), V()
    p.purchase = p.quantity >= 2
    p.bill = p.spend == 3 * p.quantity
    p.cost = inf(p.spend)
    assert p._native_export().objective == {1: 1}
    p.opt()
    assert not p.formulation.getLp().col_names_
    assert p.obj() == 6
    assert p.X[0] == [2, 6]
    assert not list(tmp_path.iterdir())


def test_selected_column_objective(tmp_path, monkeypatch):
    """Rebuild the cost vector after a scalar edit and a new selection."""
    monkeypatch.chdir(tmp_path)
    p = Prg("selection")
    p.i = I(size=3)
    p.x = V(p.i)
    p.required = p.x >= 2
    p.cap = p.x <= 5
    p.cost = inf(p.x[2])
    p.opt()
    assert p.obj() == 2
    with pytest.raises(TypeError):
        p.cost.C[0] = -2
    p.cost = inf(sigma(-2 * p.x(p.i[2])))
    p.opt()
    assert p.obj() == -10
    assert p.X[1][2] == 5
    p.cost = inf(p.x[1])
    p.opt()
    assert p.cost.X == {2: 2}
    assert p.X[2][1] == 2
    assert all(not h.getLp().col_names_ for h in p.formulations.values())


def test_materialized_transfer_and_explicit_mps(tmp_path, monkeypatch):
    """Honor a slice edit without overwriting a user's export."""
    monkeypatch.chdir(tmp_path)
    p = _order()
    p.demand.function._materialize()
    with pytest.raises(TypeError):
        p.demand[0].function.A[:1] = [-2]
    p.demand |= 2 * p.units + p.flag >= 2.5
    p.demand.function._materialize()
    p.overwrite = True
    p.demand = materialized(p.demand)
    assert p._native_export() is not None
    p.opt()
    assert not p.formulation.getLp().col_names_
    assert p.X[0] == [1, None, 1]
    assert p.obj() == 4.5
    assert not list(tmp_path.iterdir())
    p.opt(mps=True)
    assert (tmp_path / "order.mps").is_file()
    assert p.formulation.getLp().col_names_ == ["X2", "V0"]
    assert p.X[1] == p.X[0]


def test_failed_direct_transfer_keeps_history(tmp_path, monkeypatch):
    """Reject invalid input without silently retrying through an MPS."""
    monkeypatch.chdir(tmp_path)
    p = _order()
    p.opt()
    previous = p.solution
    monkeypatch.setattr(Highs, "passModel", lambda *_args: HighsStatus.kError)
    with pytest.raises(RuntimeError, match="rejected"):
        p.opt()
    assert p.solution is previous
    assert p.n_solutions == p.n_formulations == 1
    assert not list(tmp_path.iterdir())
