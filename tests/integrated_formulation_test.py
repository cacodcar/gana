"""Trace declarations through reduction, adapters and immutable results."""

from fractions import Fraction
from math import inf as infinity
from math import nextafter
from unittest.mock import Mock

import gurobipy as gp
import pytest

from gana import I, P, Prg, V, _native, inf, sigma
from gana.reduction.exact import _validate
from gana.reduction.families import Families
from gana.reduction.report import Report


def test_shared_symbolic_graph_preserves_compact_coordinates():
    """Binding either input must leave the other and the template intact."""
    p = Prg()
    p.i = I(size=4096)
    p.x, p.y = P(p.i, sym=True), P(p.i, sym=True)
    common = p.x * 2 - p.y
    p.z = (common + common) / 2 + 1
    q = p.instantiate(x=list(range(4096)), y=[3] * 4096)
    assert not p.i._.family.cache
    assert not q.i._.family.cache
    assert list(q.z) == [2 * i - 2 for i in range(4096)]
    assert p.x.sym and p.y.sym


def test_unassigned_symbolic_values_are_still_validated():
    p = Prg()
    p.i = I(size=8)
    bad = P(p.i, sym=True)
    bad._[1] = 1
    with pytest.raises(ValueError, match="disagree"):
        p.x = bad


def test_failed_solve_preserves_shared_result_and_detached_history(tmp_path):
    """An editable list cannot change a previously stored solution."""
    p = Prg()
    p.x = V()
    p.need = p.x >= 3
    p.cost = inf(p.x + 2)
    p.opt()
    assert "X" not in vars(p)
    vector = p._saved_vectors[0]
    assert vector is p._solution_records[0].values
    assert vector is p.x._symbol_storage.owner.solution_values[0]
    p.export_solution(tmp_path / "before.json")
    p.cap = p.x <= 1
    p.opt()
    assert p.n_solutions == 1
    assert p.obj() == 5
    assert "X" not in vars(p)
    history = p.X
    history[0][0] = 100
    assert p.X is history
    assert vector == (3,)
    assert p.x[0].X[0] == 3
    p.export_solution(tmp_path / "after.json")
    assert (tmp_path / "before.json").read_bytes() == (
        tmp_path / "after.json"
    ).read_bytes()


def track_recovery(monkeypatch):
    record = Mock(wraps=_native.restore_decisions)
    monkeypatch.setattr(_native, "restore_decisions", record)
    return record


def test_chained_recovery_matches_integer_problem_and_offset(monkeypatch):
    p = Prg()
    p.x = V(itg=True)
    p.y, p.z = V(nn=False), V(nn=False)
    p.link = p.y == 2 * p.x + 5
    p.extra = p.z == p.y - 1
    p.cost = inf(2 * p.z - p.x + 2)
    reduced = p.crumple().crumple()
    record = track_recovery(monkeypatch)
    for i in range(6):
        x, y, z = reduced.crumple_report.restore([i])
        assert x == i and y == 2 * x + 5 and z == y - 1
        assert 2 * z - x + 2 == 3 * i + 10
    assert record.called
    reduced.opt()
    recovered = reduced.recover()
    assert [list(recovered[k].values()) for k in "xyz"] == [[0], [5], [4]]
    assert reduced.obj() == 10
    assert "X" not in vars(reduced)
    assert p.n_solutions == 0


def test_recovery_of_tied_optima_checks_the_original_problem():
    p = Prg()
    p.x, p.y = V(), V()
    p.total = p.x + p.y == 4
    p.cost = inf(p.x + p.y + 9)
    r = p.crumple()
    p.opt()
    r.opt()
    assert r.obj() == p.obj() == 13
    for values in ([0], [2], [4], None):
        recovered = r.recover(values)
        x, y = (next(iter(recovered[k].values())) for k in "xy")
        assert x >= 0 and y >= 0 and x + y == 4
        assert x + y + 9 == p.obj()


def test_reverse_blocks_and_arbitrary_precision(monkeypatch):
    report = Report(
        "blocks",
        5,
        bytearray(),
        substitutions=Families({0: (2, 3), 2: (3, (7,))}),
    )
    with monkeypatch.context() as mp:
        record = track_recovery(mp)
        assert report.restore([4, 5]) == [4, 5, 7, 4, 5]
    assert record.called
    exact = Report("wide", 2, bytearray(), substitutions={1: (5, {0: 3})})
    for value in (2**130, Fraction(2, 3)):
        result = exact.restore([value])
        assert result == [value, 5 + 3 * value]
        assert type(result[0]) is type(value)


def test_packed_recovery_rejects_a_scalar_edit():
    p = Prg()
    p.i = I(size=8193)
    p.x, p.y = V(p.i), V(p.i)
    p.cap = p.x + p.y <= 3
    p.cost = inf(sigma(p.x))
    r = p.crumple()
    r.crumple_report.validate(r)
    r.cap |= r.x(r.i[0]) + 2 * r.y(r.i[0]) <= 3
    with pytest.raises(ValueError, match="changed"):
        r.recover([0] * r.n_variables)


def test_only_exact_nonnegative_certificates_can_drop_a_row():
    facts = [(3, {0: 3}, 3)]
    assert _validate({0: 1}, 1, facts, [1 / 3]) == ((3, Fraction(1, 3)),)
    assert _validate({0: 1}, nextafter(1, 0), facts, [1 / 3]) is None
    assert _validate({0: 1}, 1, [(3, {0: 1}, 2**130)], [1]) is None
    for weight in (-1, infinity, float("nan")):
        assert _validate({0: 1}, 1, facts, [weight]) is None


def test_lp_and_mps_readback_match_native_mip(tmp_path, monkeypatch):
    """Check declared integrality, objective offset and row orientation."""
    monkeypatch.chdir(tmp_path)
    p = Prg(name="plan")
    p.x, p.y = V(itg=True), V()
    p.row = p.x + p.y >= 5
    p.limit = p.x <= 2
    p.cost = inf(p.x + 3 * p.y + 7)
    p.opt(mps=True)
    p.lp()
    assert p.obj() == 18
    for path in ("plan.lp", "plan.mps"):
        with gp.read(path) as model:
            model.Params.OutputFlag = 0
            model.optimize()
            assert model.NumIntVars == 1
            assert model.ObjVal == p.obj()


def test_recovery_rejects_relabelled_decision_coordinates():
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    p.cap = p.x <= 2
    p.cost = inf(sigma(p.x))
    r = p.crumple()
    r.x[0].index[0].name = "changed"
    with pytest.raises(ValueError, match="changed"):
        r.recover([0, 1, 2])


def test_revision_never_exposes_its_transfer_arrays():
    p = Prg()
    p.x, p.y = V(itg=True), V()
    p.row = p.x + 2 * p.y <= 6
    p.cost = inf(p.x + 4 * p.y + 7)
    snapshot = p._native_export()
    matrix = snapshot.compiled
    domains = (b"IC", bytes([1, 1]), snapshot.prefixes)
    original = matrix.formulation(
        domains, None, b"<", snapshot.objective, None, 7
    )
    first = original.buffers()
    assert list(memoryview(first["columns"]).cast("i")) == [1, 0]
    assert list(memoryview(first["cost"]).cast("d")) == [4, 1]
    first["value"][:] = bytes(len(first["value"]))
    first["cost"][:] = bytes(len(first["cost"]))
    p.row |= 9 * p.x + 2 * p.y <= 6
    second = original.buffers()
    assert list(memoryview(second["value"]).cast("d")) == [1, 2]
    assert list(memoryview(second["cost"]).cast("d")) == [4, 1]
    assert second["offset"] == 7
