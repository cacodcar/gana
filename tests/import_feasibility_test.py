"""A matching model fingerprint alone cannot validate imported decisions."""

import json

import pytest

from gana import Prg, V, sup


@pytest.mark.parametrize(
    "x,y,value,reason",
    [
        (0.5, 1, 5, "integer"),
        (2, 0, 7, "bound"),
        (0, -1, 2, "bound"),
        (1, 2, 7, "row"),
        (1, 1, 5, "objective"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_invalid_import_is_atomic(tmp_path, x, y, value, reason, legacy):
    m = Prg()
    m.x, m.y = V(bnr=True), V()
    m.cap = m.x + m.y <= 2
    m.value = sup(2 * m.x + m.y + 3)
    m.opt()
    path = tmp_path / "result.json"
    m.export_solution(path)
    saved = path.read_bytes()
    record = json.loads(saved)
    record.update(values={"X0": x, "V1": y}, objective_value=value)
    payload = [record["values"], -value] if legacy else record
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=reason):
        m.import_solution(path)
    assert m.n_solutions == 1 and m.obj() == 6
    assert m.status == "optimal"
    m.export_solution(path)
    assert path.read_bytes() == saved


def test_invalid_reduced_import(tmp_path):
    m = Prg()
    m.x = V()
    m.limit = m.x <= 2
    m.value = sup(m.x)
    reduced = m.crumple()
    reduced.opt()
    path = tmp_path / "result.json"
    reduced.export_solution(path)
    record = json.loads(path.read_text())
    record.update(values={"V0": 3}, objective_value=3)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="bound"):
        reduced.import_solution(path)
    assert reduced.n_solutions == 1


@pytest.mark.parametrize("bad", [None, float("inf"), float("nan")])
def test_legacy_nonfinite_column(tmp_path, bad):
    m = Prg()
    m.x = V()
    m.cost = sup(m.x)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps([[bad], 0]))
    with pytest.raises(ValueError, match="finite"):
        m.import_solution(path)
    assert m.n_solutions == 0


@pytest.mark.parametrize(
    "distance,accepted", [(0.9e-6, True), (1.1e-6, False)]
)
def test_absolute_integer_tolerance(tmp_path, distance, accepted):
    m = Prg()
    m.x = V(itg=True)
    m.value = sup(m.x)
    value = 1000 + distance
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps([[value], -value]))
    if accepted:
        m.import_solution(path)
        assert m.n_solutions == 1
    else:
        with pytest.raises(ValueError, match="integer"):
            m.import_solution(path)
        assert m.n_solutions == 0


@pytest.mark.parametrize(
    "difference,accepted", [(0.9e-7, True), (1.1e-7, False)]
)
def test_row_residual_tolerance(tmp_path, difference, accepted):
    m = Prg()
    m.x = V()
    m.row = m.x == 1
    m.value = sup(m.x)
    path = tmp_path / "legacy.json"
    value = 1 - difference
    path.write_text(json.dumps([[value], -value]))
    if accepted:
        m.import_solution(path)
        assert m.n_solutions == 1
    else:
        with pytest.raises(ValueError, match="row"):
            m.import_solution(path)


def test_large_offset_cannot_hide_cost_error(tmp_path):
    m = Prg()
    m.x = V()
    m.value = sup(m.x + 1e12)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps([[3], -1e12 - 4]))
    with pytest.raises(ValueError, match="objective"):
        m.import_solution(path)


def test_python_export_path_checks_equality(tmp_path, monkeypatch):
    m = Prg()
    m.x = V()
    m.row = m.x == 1
    m.value = sup(m.x)
    monkeypatch.setattr(Prg, "_native_export", lambda _self: None)
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps([[0], 0]))
    with pytest.raises(ValueError, match="row"):
        m.import_solution(path)
    path.write_text(json.dumps([[1], -1]))
    m.import_solution(path)
    assert m.obj() == 1
