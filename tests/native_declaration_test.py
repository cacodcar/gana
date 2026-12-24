"""Exercise a committed numerical revision before the first export."""

from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest

from gana import I, Prg, V, inf, sigma, sup
from gana.backends.native.algebra import NativeRows
from gana.backends.native.constraints import numerical_model
from gana.reduction.report import Report
from gana.sets import evaluation

from .objective_copy_test import roundtrip


def _values(f, key):
    return list(memoryview(f.buffers()[key]).cast("d"))


def _program():
    p = Prg()
    p.i = I(size=1)
    p.x = V(p.i, itg=True, ub=9)
    p.cap = 3 * p.x - p.x <= 12
    p.goal = sup(sigma(p.x) + 1)
    return p


def _fail(*args, **kwargs):
    pytest.fail("Numerical replay or export during an edit")


def test_commit_occurrences_before_export(monkeypatch):
    p = _program()
    owner = p._numerical_model
    baseline = owner.latest()
    live = p.cap[0].A
    monkeypatch.setattr(Prg, "_native_export", _fail)
    monkeypatch.setattr(NativeRows, "_replay_rows", _fail)
    for multiplier in (4, 1, 3):
        live[:1] = [multiplier]
        assert live is p.cap[0].A
        assert _values(owner.latest(), "value") == [1, multiplier - 1]
        assert _values(baseline, "value") == [1, 2]


def test_rhs_and_cost_after_compilation():
    p = _program()
    initial = p._native_export()
    owner = p._numerical_model
    p.cap[0].function.B = 8
    assert _values(owner.latest(), "row_upper") == [9, 8]
    costs = p.goal.C
    costs[0] = -2
    p.goal.constant = -5
    current = owner.latest()
    assert _values(current, "cost") == [-2]
    assert current.buffers()["offset"] == -5
    assert list(initial.rhs) == [9, 12]
    assert initial.objective == {0: -1}
    assert initial.constant == -1
    assert list(p._native_export().rhs) == [9, 8]
    p.opt()
    assert p.obj() == 13


def test_rejected_batch_and_stale_generation():
    p = _program()
    owner = p._numerical_model
    generation = owner.generation
    with pytest.raises((ValueError, IndexError)):
        owner.commit(
            generation,
            p.variables._native,
            (([(1, 67, True)], [(1, 67, True)]), [], None, None),
            (None, {}, 0),
        )
    assert owner.generation == generation
    p.goal = inf(4 * sigma(p.x))
    with pytest.raises((ValueError, IndexError)):
        owner.commit(generation, p.variables._native, None, (None, {}, 0))
    assert _values(owner.latest(), "cost") == [4]


@pytest.mark.parametrize("copy", ["deepcopy", "pickle"])
def test_reconnect_exposed_objective(copy):
    p = _program()
    costs = p.goal.C
    q = roundtrip(p, copy)
    q.goal.C[:] = [-4]
    assert _values(numerical_model(q).latest(), "cost") == [-4]
    assert _values(numerical_model(p).latest(), "cost") == [-1]
    assert costs == [-1]


def test_fraction_input_uses_native_arithmetic():
    p = _program()
    with patch.object(evaluation, "_custom", _fail):
        assert (2 * p.x + 1).eval(Fraction(1, 3)) == 2 / 3 + 1
        assert evaluation.columns([(0, Fraction(1, 7)), (0, 3)]) == {
            0: Fraction(22, 7)
        }


def test_bound_only_revision_and_domain_edits():
    p = _program()
    q = p.crumple()
    owner = q._numerical_model
    original = owner.latest()
    q.effective_bounds.upper[0] = 4
    assert _values(original, "upper") == [6]
    assert _values(owner.latest(), "upper") == [4]
    p.x[0].itg = False
    assert p._native_export().kinds == ["C"]


def test_exact_inverse_promotes_without_custom_operators(monkeypatch):

    report = Report("wide", 2, bytearray())
    report.substitutions[1] = (Fraction(1, 3), {0: 2**170})
    monkeypatch.setattr(Report, "_custom_values", _fail)
    assert report.restore([2**170]) == [2**170, 2**340 + Fraction(1, 3)]


def test_explicit_materialization_preserves_the_committed_handle():
    p = _program()
    row = p.cap[0]
    a = row.A
    owner = numerical_model(p)
    p.cap.function._materialize()
    a[0] = 5
    assert row.A is a
    assert _values(owner.latest(), "value") == [1, 4]
    row.function.B = 7
    assert _values(owner.latest(), "row_upper") == [9, 7]


def test_reentrant_replacement_does_not_undo_newer_edits(monkeypatch):
    p = _program()
    p.overwrite = True
    original = p.cap
    owner = p._numerical_model
    before = owner.generation

    def edit(name):
        assert name == "cap"
        assert _values(owner.latest(), "value") == [1, 2]
        p.cap[0].A[0] = 7

    monkeypatch.setattr("gana.block.declarations.warn_replace", edit)
    with pytest.raises(RuntimeError, match="Program changed"):
        p.cap = p.x <= 3
    assert p.cap is original
    assert owner.generation == before + 1
    assert _values(owner.latest(), "value") == [1, 6]


def test_packed_terms_do_not_recompute_in_the_display_recipe(monkeypatch):
    p = _program()
    monkeypatch.setattr("gana.sets.function.F._combine_row", _fail)
    assert p.cap[0].A == [3, -1]
    assert p.cap[0].B == 12
    assert p.cap.function.eval(2) == -8


@pytest.mark.parametrize("method", ["pickle", "deepcopy", "replace"])
def test_exposed_list_keeps_tracking_after_replacement(method):
    p = _program()
    row = p.cap[0].function
    if method == "replace":
        row.A = [4, -1]
        assert _values(numerical_model(p).latest(), "value") == [1, 3]
    else:
        p = roundtrip(p, method)
    owner = numerical_model(p)
    p.cap[0].function.A[0] = 6
    assert p.cap.function.eval(2) == -2
    assert _values(owner.latest(), "value") == [1, 5]


def test_buffer_write_is_visible_before_solve():
    p = _program().crumple()
    owner = numerical_model(p)
    first = owner.latest()
    memoryview(p.effective_bounds.upper)[0] = 4
    assert _values(first, "upper") == [6]
    assert _values(owner.latest(), "upper") == [4]
    p.opt()
    assert p.obj() == 5


def test_direct_objective_and_sense_reach_solver():
    p = _program()
    goal = inf(3 * sigma(p.x) + 5)
    goal.pname = "direct"
    p.add_objective(goal)
    p.cap.leq = False
    revision = p._numerical_model.latest()
    assert _values(revision, "cost") == [3]
    assert revision.buffers()["offset"] == 5
    p.opt()
    assert p.obj() == 23


def test_fraction_ends_compensation_at_the_same_term_as_python():
    terms = [1e16, 1.0, Fraction(1), -1e16]
    assert evaluation.combine([], 0, terms, 0, 1)[0] == terms
    assert evaluation._evaluate([_RowData(terms)], {0: 1}, {}) == [sum(terms)]


class _RowData:
    def __init__(self, terms):
        self.A = terms
        self.B = 0
        self.P = [0] * len(terms)
        self._theta_terms = []


def test_eval_keeps_overloaded_multiplication_local_to_one_row():
    calls = []

    class Shifted(float):
        def __rmul__(self, factor):
            calls.append(factor)
            return factor * (float(self) + 1)

    p = Prg()
    p.i = I(size=2)
    p.x = V(p.i)
    formula = 2 * p.x + 1
    with patch.object(evaluation, "_custom", wraps=evaluation._custom) as op:
        assert formula.eval([Shifted(3), 3.0]) == [9, 7]
        assert op.call_count == 1
    assert calls == [2]
    first, second = formula.eval([np.float64(3), 3.0])
    assert isinstance(first, np.float64)
    assert first == second == 7


def test_unrelated_binding_errors_are_not_replayed(monkeypatch):
    def broken(rows):
        message = "invalid input layout"
        raise TypeError(message)

    p = Prg()
    p.x = V()
    monkeypatch.setattr(evaluation._native, "evaluate_rows", broken)
    with pytest.raises(TypeError, match="invalid input layout"):
        (2 * p.x + 1).eval(3)


@pytest.mark.parametrize("method", ["deepcopy", "pickle"])
def test_alias_copied_before_its_program_stays_live(method):
    p = _program()
    coefficients = p.cap[0].A
    detached = roundtrip(coefficients, method)
    detached[0] = 8
    assert coefficients[0] == 3
    alias, q = roundtrip((coefficients, p), method)
    assert alias is q.cap[0].A
    alias[0] = 5
    assert _values(numerical_model(q).latest(), "value") == [1, 4]
    assert coefficients[0] == 3
