"""Check live and captured values across coefficient edits."""

from copy import deepcopy
from math import copysign

import pytest
from highspy import Highs, HighsStatus

from gana import I, Prg, T, V, _native, inf, sigma, sup
from gana.backends.native.algebra import NativeRows
from gana.block.result_identity import ResultIdentity
from gana.reduction import exact
from gana.sets import evaluation
from tests import reference_elimination


@pytest.mark.parametrize("as_slice", [True, False])
@pytest.mark.parametrize("summed", [False, True])
def test_edit_then_evaluate_before_export(
    as_slice, summed, monkeypatch, tmp_path
):
    """The cancellation has a finite optimum because x has its own bound."""
    p = Prg()
    p.site, p.hour = I(size=1), I(size=1)
    p.x = V(p.site, p.hour, itg=True, ub=9)
    lhs = 3 * p.x - p.x
    p.cap = (sigma(lhs, p.hour) if summed else lhs) <= 12
    p.goal = sup(sigma(p.x) + 1)
    source = p.cap.function
    view = source(p.site) if summed else source(p.site, p.hour)
    derived = view + 1
    row = p.cap[0]
    terms = row.A

    def reject(*args):
        pytest.fail("An affine edit replayed Python numerical operations")

    monkeypatch.setattr(NativeRows, "_replay_rows", reject)
    first = tmp_path / "first.json"
    with p.reuse(solver=True):
        for i, (weight, best) in enumerate(((3, 7), (4, 5), (1, 10), (3, 7))):
            if as_slice:
                terms[:1] = [weight]
            else:
                terms[0] = weight
            assert view[0] is row.function
            assert row.A is terms
            assert view.eval(2) == source.eval(2) == 2 * (weight - 1) - 12
            assert derived.eval(2) == -7
            assert p._compile_constraints() is not None
            p.opt()
            assert p.obj() == best
            assert p.x[0].X[i] == best - 1
            if i == 0:
                p.export_solution(first)
        again = tmp_path / "again.json"
        p.export_solution(again, n_sol=0)
        assert first.read_bytes() == again.read_bytes()


def test_promote_products_and_preserve_integer_cancellation(monkeypatch):
    """The products overflow i128 even though the final difference fits."""

    def reject(*args):
        pytest.fail("Built-in arithmetic escaped to Python")

    monkeypatch.setattr(evaluation, "_custom", reject)
    p = Prg()
    p.x = V()
    f = p.x + p.x
    terms = f[0].A
    n = 2**100
    terms[::-1] = [1 - n, n]
    assert f.eval(n) == n
    assert f[0].matrix == {0: 1}
    with pytest.raises(ValueError):
        terms[::2] = [1, 2]
    assert f.eval(n) == n


def test_saved_policy_is_independent_after_copy():

    p = Prg()
    p.x, p.t = V(), T(_=(0, 2))
    p.limit = p.x >= p.t
    p.cost = inf(2 * p.x + 3)
    saved = p.solve()
    assert saved.at(1).objective == 5
    cloned = deepcopy(saved)
    assert cloned.at(1).objective == 5
    assert cloned._policy_snapshot is not saved._policy_snapshot
    with pytest.raises(ValueError, match="outside"):
        cloned.at(3)
    assert (2 * p.t + 3).eval(mp_values=3) == 9


def test_packed_elimination_uses_the_scanned_revision(monkeypatch):
    """No Python translation of packed equations is needed for elimination."""

    def reject(*args):
        pytest.fail("A packed reduction rebuilt its numerical proof")

    monkeypatch.setattr(exact, "_native", reject)
    monkeypatch.setattr(reference_elimination, "_wide", reject)
    p = Prg()
    p.x, p.y = V(itg=True), V(nn=False)
    p.link = p.y == 2 * p.x + 5
    p.again = 2 * p.y == 4 * p.x + 10
    p.cap = p.y <= 11
    p.goal = inf(2 * p.y - p.x + 4)
    reduced = p.crumple()
    assert list(reduced.crumple_report.restore([2])) == [2, 9]
    assert reduced.effective_bounds.upper[0] == 3
    assert reduced.active_objective.constant == 14


@pytest.mark.parametrize("failure", [None, "return", "raise"])
def test_bound_and_objective_batch_recovers_on_second_call(
    monkeypatch, failure
):
    """A solver that accepted only the bound must never become current."""
    p = Prg()
    p.x, p.y = V(), V()
    p.need = p.x + p.y >= 10
    p.goal = inf(p.x + 2 * p.y)
    reduced = p.crumple()
    called = []
    bounds = Highs.changeColsBounds
    cost = Highs.changeColsCost

    def set_bounds(self, *args):
        called.append("bounds")
        return bounds(self, *args)

    def set_cost(self, *args):
        called.append("cost")
        if failure == "return":
            return HighsStatus.kError
        if failure == "raise":
            message = "rejected cost"
            raise RuntimeError(message)
        return cost(self, *args)

    with reduced.reuse(solver=True):
        reduced.opt()
        accepted = reduced.formulation
        monkeypatch.setattr(Highs, "changeColsBounds", set_bounds)
        monkeypatch.setattr(Highs, "changeColsCost", set_cost)
        reduced.effective_bounds.upper[0] = 4
        reduced.goal = inf(reduced.x + 3 * reduced.y + 5)
        reduced.opt()
        assert called == ["bounds", "cost"]
        assert (reduced.formulation is accepted) == (failure is None)
        assert reduced.X == {0: [10, 0], 1: [4, 6]}
        assert reduced.obj() == 27


def test_implication_uses_native_auxiliary_problem(monkeypatch):
    """Neither the LP nor its proof needs Python row arithmetic."""

    def reject(*args):
        pytest.fail("The auxiliary proof used compatibility arithmetic")

    monkeypatch.setattr(reference_elimination, "_facts", reject)
    monkeypatch.setattr(exact, "_validate", reject)
    p = Prg()
    p.x, p.y, p.z = V(), V(nn=False), V()
    p.a = p.x + p.z <= 1
    p.b = p.y - p.z <= 2
    p.c = p.x + p.y <= 3
    reduced = p.crumple()
    assert reduced.B == [1, 2]
    assert reduced.crumple_report.row(2)[3] == ((0, 1), (1, 1))


@pytest.mark.parametrize("interleaved", [False, True])
def test_repeated_constraints_retain_membership_order(interleaved):
    """Adjacent declarations can share their batch and row identity."""
    p = Prg()
    p.x = V()
    p.cap = 2 * p.x <= 8
    if interleaved:
        p.floor = p.x >= 1
    p.again = p.cap
    if not interleaved:
        assert p._compile_constraints() is not None
    expected = [p.cap[0]]
    if interleaved:
        expected.append(p.floor[0])
    expected.append(p.cap[0])
    assert list(map(id, p.x[0].cons_by)) == list(map(id, expected))


def test_solved_shift_and_captured_theta_avoid_replay(monkeypatch):
    """Frozen coordinates stay valid when the source owner grows."""

    def reject(*args):
        pytest.fail("An evaluation reconstructed coefficient rows")

    monkeypatch.setattr(NativeRows, "_replay_rows", reject)
    p = Prg()
    p.i = I(size=3)
    p.x = V(p.i)
    p.flow = p.x == [2, 4, 6]
    p.goal = inf(sigma(p.x))
    p.opt()
    carry = p.x(p.i - 1) / 2
    assert carry.solution() == [0, 1, 2]
    assert [row.X[0] for row in carry] == [0, 1, 2]
    p.t = T(p.i[:2], _=(1, 3))
    p.minimum = p.x >= p.t[1]
    p.t |= T(p.i[1:], _=[(1, 3), (4, 6)])
    assert p.F == [[0, -1, 0]] * 3 + [[0, 0, 0]] * 3


def test_maximization_sign_preserves_negative_zero_and_wide_integers():
    """Signed values survive the solver and file boundaries."""

    p = Prg()
    p.x = V()
    p.goal = sup(p.x)
    identity = ResultIdentity.capture(p)
    for convert in (p.goal.declared, identity.declared):
        assert copysign(1, convert(0.0)) == -1
        assert convert(-(2**127)) == 2**127
        assert convert(2**230 + 1) == -(2**230 + 1)


def test_free_axis_comparison_precedes_float_conversion():
    """Adjacent large integers round to the same solver float."""

    n = 2**60
    axes = _native.FixedAxes([(n, n + 1), (3, 3), (1, 2)])
    assert axes.columns() == [0, 2]
    assert axes.point() == [0, 3, 0]
