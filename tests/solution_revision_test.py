"""Check that imported points and saved policies use the accepted equations."""

import json

import pytest

from gana import Prg, T, V, inf, sup
from gana.backends.native.constraints import NativeConstraint
from gana.backends.native.results import SolutionColumns
from gana.block.priced import PriceProjection

from .exact_inputs import integer


def _forbid(*_args):
    pytest.fail("Replayed a scalar row instead of using the revision")


def test_exact_cost_distinguishes_json_integer_from_rounded_double(tmp_path):
    p = Prg(history_limit=1)
    p.x = V()
    p.cost = inf(p.x + 2**54)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps([[1], float(2**54)]))
    p.import_solution(path)
    path.write_text(json.dumps([[1], 2**54]))
    with pytest.raises(ValueError, match="objective"):
        p.import_solution(path)
    assert p.n_solutions == 1 and p.X[0] == [1]
    path.write_text(json.dumps([[1], 2**54 + 1]))
    p.import_solution(path)
    assert list(p.solutions) == [1]


def test_wide_residual_is_checked_before_interchange(tmp_path):
    n = 2**160
    p = Prg()
    p.x, p.y = V(), V()
    p.link = integer(n + 1) * p.x - integer(n) * p.y == 1
    p.cost = inf(p.x)
    path = tmp_path / "wide.json"
    path.write_text("[[1,1],1]")
    p.import_solution(path)
    path.write_text("[[2,2],2]")
    with pytest.raises(ValueError, match="row 0"):
        p.import_solution(path)
    assert p.X == {0: [1, 1]}


def test_duplicate_names_reject_without_evicting_saved_result(tmp_path):
    p = Prg(history_limit=1)
    p.x = V(bnr=True)
    p.cap = p.x <= 1
    p.goal = sup(3 * p.x + 7)
    p.opt()
    path = tmp_path / "record.json"
    p.export_solution(path)
    before = path.read_bytes()
    path.write_bytes(before.replace(b'"X0":', b'"X0": 0.5, "X0":'))
    with pytest.raises(ValueError, match="Duplicate"):
        p.import_solution(path)
    assert list(p.solutions) == [0]
    p.export_solution(path)
    assert path.read_bytes() == before


def test_import_uses_native_revision_without_reading_python_csr(
    monkeypatch, tmp_path
):
    p = Prg()
    p.x, p.idle, p.y = V(itg=True), V(), V(bnr=True)
    p.link = 2 * p.x + p.y == 5
    p.goal = sup(p.x - p.y + 9)
    raw = p._native_export()
    path = tmp_path / "point.json"
    path.write_text("[[1,2],-10]")
    with monkeypatch.context() as guard:
        guard.setattr(type(raw.data), "__getitem__", _forbid)
        guard.setattr(NativeConstraint, "__iter__", _forbid)
        p.import_solution(path)
    assert p.X[0] == [2, None, 1] and p.obj() == 10


def test_price_accounts_come_from_captured_equalities(monkeypatch):
    p = Prg()
    p.x, p.bill, p.net = V(), V(), V()
    p.price = T(_=(1, 5))
    p.add_price(p.bill, p.x, p.price)
    p.total = p.net == p.bill + p.x
    p.goal = inf(p.net + 7)
    with monkeypatch.context() as guard:
        guard.setattr(Prg, "cons", _forbid)
        price = PriceProjection(p)
    assert price.decisions == [0]


@pytest.mark.parametrize("value", [float("inf"), float("nan"), True])
def test_pair_input_rejects_invalid_values_before_history(value):
    with pytest.raises(ValueError):
        SolutionColumns(b"V", "").scatter([(0, value)])


def test_edit_during_solve_keeps_last_accepted_result(monkeypatch, tmp_path):
    p = Prg(history_limit=1)
    p.x = V()
    p.cap = p.x <= 2
    p.goal = sup(p.x + 3)
    p.opt()
    path = tmp_path / "saved.json"
    p.export_solution(path)
    before = path.read_bytes()
    backend = p._highs_backend()
    solve = backend.optimize

    def edited(*args, **kwargs):
        result = solve(*args, **kwargs)
        p.cap |= p.x <= 1
        return result

    monkeypatch.setattr(backend, "optimize", edited)
    with pytest.raises(ValueError, match="changed during solve"):
        p.opt()
    assert list(p.solutions) == [0]
    p.export_solution(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("version", [1, 2])
def test_versioned_incumbent_rejects_bad_domain_and_stale_rows(
    version, tmp_path
):
    p = Prg(history_limit=1)
    p.x, p.unused = V(bnr=True), V()
    p.cap = p.x <= 1
    p.goal = sup(4 * p.x + 7)
    p.opt()
    path = tmp_path / "point.json"
    p.export_solution(path)
    record = json.loads(path.read_text())
    record["status"] = "incumbent"
    if version == 1:
        record.pop("coordinate_fingerprint")
        record.update(
            format_version=1, objective_sense="min", objective_value=-11
        )
    path.write_text(json.dumps(record))
    p.import_solution(path)
    assert p.status == "incumbent" and p.X[1] == [1, None]
    invalid = dict(
        record, values={"X0": 0.5}, objective_value=-9 if version == 1 else 9
    )
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="integer"):
        p.import_solution(path)
    p.cap |= p.x <= 0
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="fingerprint"):
        p.import_solution(path)
    assert list(p.solutions) == [1]


def test_policy_retains_captured_theta_domain(monkeypatch):
    p = Prg()
    p.x = V()
    p.t = T(_=(0, 2))
    p.link = p.x == p.t
    p.domain = p.t + p.t <= 3
    p.cost = inf(2 * p.x + 3)
    with monkeypatch.context() as guard:
        guard.setattr(Prg, "cons", _forbid)
        saved = p.solve()
    p.domain |= p.t + p.t <= 2
    assert saved.at(1.5).objective == pytest.approx(6)
    with pytest.raises(ValueError, match="outside"):
        saved.at(1.6)
