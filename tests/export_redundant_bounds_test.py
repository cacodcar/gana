"""Check the numerical rows sent to HiGHS before presolve."""

from math import inf as infinity

import pytest
from highspy import Highs, HighsModelStatus, HighsStatus, HighsVarType

from gana import I, P, Prg, V, inf, sigma, sup
from gana.backends import highs
from tests.compatibility_inputs import materialized


def _design(**domain):
    p = Prg()
    p.i = I(size=1)
    p.k = V(p.i, **domain)
    p.y = V(p.i, bnr=True)
    p.upper = p.k <= 1000 * p.y
    p.cost = inf(p.k)
    return p


def _mps(p, tmp_path):
    stem = tmp_path / "design"
    p.mps(str(stem))
    model = Highs()
    model.setOptionValue("output_flag", False)
    assert model.readModel(str(stem.with_suffix(".mps"))) != HighsStatus.kError
    return model


def _rows(model):
    result = []
    for i in range(model.getNumRow()):
        status, columns, values = model.getRowEntries(i)
        assert status == HighsStatus.kOk
        result.append(dict(zip(columns, values, strict=True)))
    return result


@pytest.mark.parametrize("minimum", [None, 0, 0.01])
def test_exported_capacity_rows(minimum, tmp_path):
    p = _design()
    p.lower = p.k >= (0 if minimum is None else minimum * p.y)
    expected = [{0: 1, 1: -1000}]
    if minimum:
        expected.append({0: -1, 1: minimum})
    direct, _, columns = highs._prepare_direct(p)
    assert list(columns) == [0, 1]
    for model in (direct, _mps(p, tmp_path)):
        lp = model.getLp()
        assert _rows(model) == expected
        assert list(lp.row_lower_) == [-infinity] * len(expected)
        assert list(lp.row_upper_) == [0] * len(expected)
        assert list(lp.col_lower_) == [0, 0]
        assert list(lp.col_upper_) == [infinity, 1]
        assert list(lp.integrality_) == [
            HighsVarType.kContinuous,
            HighsVarType.kInteger,
        ]
    assert "_legacy_cache" not in vars(p.lower)
    assert p.lower.redundant_bound is (not minimum)
    p.lower._materialize()
    assert p._native_export() is not None
    assert _rows(_mps(p, tmp_path)) == expected
    p.overwrite = True
    p.lower = materialized(p.lower)
    assert p._native_export() is not None
    assert _rows(_mps(p, tmp_path)) == expected


def test_mixed_minima_and_edits(tmp_path):
    p = Prg()
    p.i = I(size=2)
    p.k, p.y = V(p.i), V(p.i, bnr=True)
    p.minimum = P(p.i, _=[0, 0.01])
    p.upper = p.k <= 1000 * p.y
    p.lower = p.k >= p.minimum * p.y
    p.cost = inf(sigma(p.k))
    expected = [{0: 1, 2: -1000}, {1: 1, 3: -1000}, {1: -1, 3: 0.01}]
    with p.reuse():
        before = p._native_export()
        assert list(before.rows) == [0, 1, 3]
        assert p.n_constraints == 4
        direct, _, columns = highs._prepare_direct(p)
        assert list(columns) == [0, 1, 2, 3]
        assert _rows(direct) == expected
        named = _mps(p, tmp_path)
        assert named.getLp().row_names_ == ["C0", "C1", "C3"]
        assert _rows(named) == expected
        row = p.lower[0]
        assert row.A == [0, -1]
        assert any(c is row for c in p.y[0].cons_by)
        with pytest.raises(TypeError):
            row.A[0] = 0.25
        p.lower |= p.k(p.i[0]) >= 0.25 * p.y(p.i[0])
        restored = _mps(p, tmp_path)
        expected.insert(2, {0: -1, 2: 0.25})
        assert _rows(restored) == expected
        assert restored.getLp().col_names_ == named.getLp().col_names_
        assert list(before.rows) == [0, 1, 3]
        p.lower |= p.k(p.i[0]) >= -0.0 * p.y(p.i[0])
        assert _rows(_mps(p, tmp_path)) == _rows(direct)


def test_lower_row_protects_free_capacity(tmp_path):
    p = _design(nn=False)
    p.lower = p.k >= 0 * p.y
    for model in (highs._prepare_direct(p)[0], _mps(p, tmp_path)):
        assert {0: -1} in _rows(model)
        model.setOptionValue("output_flag", False)
        model.run()
        assert model.getModelStatus() == HighsModelStatus.kOptimal
        assert model.getObjectiveValue() == 0


def test_keep_equalities_offsets_and_subnormal_weights(tmp_path):
    p = _design()
    p.fixed = p.k == 0 * p.y
    p.floor = p.k >= 1 + 0 * p.y
    p.tiny = p.k >= 5e-324 * p.y
    snap = p._native_export()
    assert list(snap.rows) == [0, 1, 2, 3]
    assert list(snap.senses) == ["<", "<", "<", "="]
    assert 5e-324 in snap.data
    assert list(snap.rhs) == [0, -1, 0, 0]
    p.mps(str(tmp_path / "exact"))
    assert "5e-324" in (tmp_path / "exact.mps").read_text()
    p.tiny._materialize()
    assert len(p._mps_constraints()) == 4


def test_zero_left_side_cannot_satisfy_positive_minimum(tmp_path):
    p = _design()
    p.impossible = 0 * p.y >= 1
    for model in (highs._prepare_direct(p)[0], _mps(p, tmp_path)):
        model.setOptionValue("output_flag", False)
        model.run()
        assert model.getModelStatus() == HighsModelStatus.kInfeasible


def test_only_omitted_row_still_owns_both_columns(tmp_path):
    p = Prg()
    p.k, p.y = V(), V(nn=False)
    p.lower = p.k >= 0 * p.y
    snap = p._native_export()
    assert list(snap.rows) == []
    assert list(snap.selected) == [0, 1]
    assert list(snap.data) == [0, -1]
    assert _mps(p, tmp_path).getLp().col_names_ == ["V0", "V1"]
    assert list(highs._prepare_direct(p)[2]) == [0, 1]


def test_edited_lower_bound_can_become_an_upper_bound(tmp_path):
    p = Prg()
    p.k = V()
    p.cap = p.k <= 10
    p.lower = p.k >= 0
    p.goal = sup(p.k)
    assert _mps(p, tmp_path).getNumRow() == 1
    p.overwrite = True
    p.lower = p.k <= 0
    model = _mps(p, tmp_path)
    model.run()
    assert model.getSolution().col_value == [0]


@pytest.mark.parametrize("lower", [-2, 0, 2])
def test_reduced_capacity_uses_exported_lower_bound(lower, tmp_path):
    p = Prg()
    p.k, p.y = V(nn=False), V()
    p.limit = p.k >= lower
    p.upper = p.k <= 1000 * p.y
    q = p.crumple()
    q.lower = q.k >= 0 * q.y
    expected = [{0: 1, 1: -1000}]
    if lower < 0:
        expected.append({0: -1})
    assert _rows(highs._prepare_direct(q)[0]) == expected
    q.lower._materialize()
    assert _rows(_mps(q, tmp_path)) == expected


def test_symbolic_minimum_is_undecided():
    p = _design()
    p.minimum = P(sym=True)
    p.lower = p.k >= p.minimum * p.y
    assert not p.lower.redundant_bound
    assert not p.lower[0].redundant_bound
