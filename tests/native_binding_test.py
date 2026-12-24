"""Contract checks for staged binding, selected snapshots and fixed axes."""

import warnings
from importlib import import_module

import numpy as np
import pytest

from gana import I, P, Prg, T, V, inf, sigma
from gana.storage import parameters as storage
from gana.symbolic.errors import SymbolicProgramError


def abstract():
    p = Prg()
    p.i = I(size=3)
    p.a = P(p.i, sym=True)
    p.b = P(p.i, sym=True)
    shared = p.a * 2 + p.b
    p.rate = (shared + shared) / 4
    return p


def test_bind_shared_terms_without_export_or_scalar_replay(monkeypatch):
    p = abstract()

    def unexpected(*_args, **_kwargs):
        pytest.fail("Binding exported a vector or replayed a scalar operation")

    native = import_module("gana._native")
    with monkeypatch.context() as guard:
        guard.setattr(storage.ParameterValues, "__iter__", unexpected)
        guard.setattr(storage.ParameterStorage, "expose", unexpected)
        guard.setattr(native, "bind_coefficients", unexpected)
        guard.setattr(native, "parameter_values", unexpected)
        q = p.instantiate(a=[1, 2, 3], b=[6, 8, 10])
    assert list(q.rate) == [4, 6, 8]
    assert q.rate._native_storage.owner is not None
    q.a._[0] = 100
    assert list(q.rate) == [4, 6, 8]
    assert p.is_symbolic


def test_partial_inputs_are_captured_and_warnings_abort_updates(tmp_path):
    p = abstract()
    p.x = V(p.i)
    p.need = p.x >= p.rate
    p.bill = inf(sigma(p.rate * p.x) + 9)
    half = p.instantiate(a=[1, 2, 3])
    half.a._[1] = 45
    with pytest.raises(SymbolicProgramError):
        half.mps(str(tmp_path / "incomplete"))
    q = half.instantiate(b=[6, 8, 10])
    assert list(q.a) == [1, 45, 3]
    assert q.C == [4, 6, 8]
    assert q.B == [-4, -6, -8]
    old = q.rate._
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="overwritten"):
            q.rate |= P(q.i, _=[7, 8, 9])
    assert q.rate._ is old
    assert list(old) == q.C == [4, 6, 8]
    q.opt()
    assert q.obj() == 125
    direct = Prg()
    direct.i = I(size=3)
    direct.x = V(direct.i)
    direct.rate = P(direct.i, _=[4, 6, 8])
    direct.need = direct.x >= direct.rate
    direct.bill = inf(sigma(direct.rate * direct.x) + 9)
    direct.opt()
    assert (q.A, q.B, q.C, q.obj()) == (
        direct.A,
        direct.B,
        direct.C,
        direct.obj(),
    )


def test_selected_operands_report_local_errors_and_keep_prior_versions():
    native = import_module("gana._native")
    data = native.NumericOwner([3, 0, 6]).payload()
    selected = data.take([2, 0, 2, 1])
    data.set_many([1], [4])
    with pytest.raises(ZeroDivisionError, match="/ at position 3"):
        native.bind_parameters([selected, 3.0], [("/", 1, 0)])
    result = native.bind_parameters([selected, 3.0], [("*", 0, 1)])
    assert result.payload().values() == [18, 9, 18, 0]
    assert data.values() == [3, 4, 6]
    with pytest.raises(ValueError, match="position 0"):
        native.bind_parameters([[1e308], 2.0], [("*", 0, 1)])


def test_fixed_price_and_rhs_preserve_domain_and_offset(monkeypatch):
    p = Prg()
    p.price, p.base, p.demand = T(_=(3, 3)), T(_=(2, 2)), T(_=(1, 5))
    p.x, p.bill = V(), V()
    p.add_price(p.bill, p.x, p.price, multiplier=2)
    p.need = p.x == p.demand + p.base
    p.objective_min = inf(p.bill + 7)
    native = import_module("gana._native")
    calls = []
    fold = native.fixed_values

    def record(base, matrix, point, subtract):
        calls.append(subtract)
        return fold(base, matrix, point, subtract)

    monkeypatch.setattr(native, "fixed_values", record)
    solution = p.solve()
    assert calls == [True, False, False]
    for demand in (1, 2.5, 5):
        result = solution.at(3, 2, demand)
        assert result[p.x[0]] == pytest.approx(demand + 2)
        assert result.objective == pytest.approx(6 * (demand + 2) + 7)
    with pytest.raises(ValueError):
        solution.at(3, 2, 6)


def test_fixed_axes_validate_buffers_and_do_not_modify_inputs():
    fold = import_module("gana._native").fixed_values
    rhs = np.array([4.0, 6.0])
    matrix = np.array([[1.0, 3.0], [4.0, -2.0]])
    point = np.array([2.0, 1.0])
    result = np.frombuffer(fold(rhs, matrix, point, True))
    np.testing.assert_array_equal(result, [-1, 0])
    result[0] = 112
    np.testing.assert_array_equal(rhs, [4, 6])
    with pytest.raises(ValueError, match="aligned"):
        fold(rhs, matrix, point[:1], False)
    matrix[1, 1] = np.inf
    with pytest.raises(ValueError, match="position 1"):
        fold(rhs, matrix, point, False)
