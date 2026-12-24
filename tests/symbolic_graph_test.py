"""Deferred numerical work goes through a single shared native graph."""

import pytest

from gana import I, P, Prg, V, _native, inf, sigma, sup
from gana.backends.native import algebra
from gana.symbolic import plan
from gana.symbolic.expression import SymbolicExpression

from .objective_copy_test import roundtrip


def _forbid_reconstruction(monkeypatch):
    """Reject a second traversal or an operator replay during assignment."""

    def unexpected(*args, **kwargs):
        pytest.fail("Instantiation tried to reconstruct an expression")

    monkeypatch.setattr(SymbolicExpression, "latex", unexpected)
    monkeypatch.setattr(algebra, "try_build", unexpected)
    monkeypatch.setattr(algebra, "try_sum", unexpected)
    monkeypatch.setattr(plan, "affine", unexpected)
    monkeypatch.setattr(plan, "projection", unexpected)
    monkeypatch.setattr(plan, "reduction", unexpected)
    monkeypatch.setattr(_native, "binding_order", unexpected)
    monkeypatch.setattr(_native, "bind_parameters", unexpected)
    monkeypatch.setattr(_native, "parameter_values", unexpected)
    monkeypatch.setattr(P, "_numeric_operation", unexpected)


@pytest.mark.parametrize("copy_method", ["deepcopy", "pickle"])
def test_partial_binding_keeps_shared_reversed_groups(
    copy_method, monkeypatch
):
    m = Prg()
    m.day = I(size=2)
    m.site = I("north", "south")
    m.x = V(m.day, m.site)
    m.price = P(m.day, m.site, sym=True)
    m.charge = P(sym=True)
    m.duty = P(m.site, _=[2, 3])
    shared = sigma(m.price, m.day) + m.duty
    m.rate = (shared + shared) / 2 + m.charge
    m.cost = m.rate * m.x
    m.limit = sigma(m.cost, m.day)(m.site[::-1]) <= [20, 14]
    m.goal = sup(sigma(m.x) - m.charge)
    m.duty._[0] = 99
    with monkeypatch.context() as guard:
        _forbid_reconstruction(guard)
        half = m.instantiate(price=[1, 2, 3, 4])
        half.price._[0] = 100
        restored = roundtrip(half, copy_method)
        final = restored.instantiate(charge=1)
    assert "rate" in final.cost.latex() or "price" in final.cost.latex()
    assert list(final.price) == [100, 2, 3, 4]
    assert list(final.rate) == [7, 10]
    assert final.A == [[0, 10, 0, 10], [7, 0, 7, 0]]
    assert final.B == [20, 14]
    assert final.C == [-1] * 4
    assert final.goal.constant == 1
    final.opt()
    assert final.obj() == 3
    assert m.price.sym and half.charge.sym


def test_bind_selected_weights_and_signed_bounds_without_row_replay(
    monkeypatch,
):
    m = Prg()
    m.i = I(size=3)
    m.cap = P(m.i, sym=True)
    m.floor = P(m.i, sym=True)
    m.x = V(m.i[::-2], lb=m.floor, ub=m.cap)
    m.net = m.cap * m.x
    m.bill = inf(sigma(m.net))
    with monkeypatch.context() as guard:
        _forbid_reconstruction(guard)
        half = m.instantiate(floor=[1, 22, 2])
        half.floor._[0] = 9
        with pytest.raises(ValueError):
            half.instantiate(cap=[2, 0, 1])
        result = half.instantiate(cap=[3, 0, 4])
    assert result.C == [4, 3]
    assert result.A == [[-1, 0], [0, -1], [1, 0], [0, 1]]
    assert result.B == [-2, -1, 4, 3]
    result.opt()
    assert result.obj() == 11
    assert m.cap.sym and half.cap.sym


def test_unresolved_ids_and_local_error_do_not_change_the_graph():
    a = _native.Expression("input", (51, 3))
    b = _native.Expression("input", (17, 1))
    selected = _native.Expression("select", [0, 2, 1], a)
    ratio = _native.Expression("/", None, b, selected)
    blank = _native.Bindings([])
    assert blank.resolve(ratio) == [17, 51]
    partial = _native.Bindings([(17, 12)], blank)
    assert partial.resolve(ratio) == [51]
    bad = _native.Bindings([(51, [2, 0, 3])], partial)
    with pytest.raises(ZeroDivisionError, match="position 2"):
        bad.resolve(ratio)
    complete = _native.Bindings([(51, [2, 4, 3])], partial)
    assert complete.resolve(ratio).payload().values() == [6, 4, 3]
    assert blank.resolve(ratio) == [17, 51]


def test_long_chain_and_shared_nodes_bind_without_rendering(monkeypatch):
    m = Prg()
    m.i = I(size=2)
    m.p = P(m.i, sym=True)
    subtotal = m.p
    for _ in range(1200):
        subtotal = subtotal + 1
    for _ in range(12):
        subtotal = subtotal + subtotal
    m.amount = subtotal
    with monkeypatch.context() as guard:
        _forbid_reconstruction(guard)
        instance = m.instantiate(p=[1, 2])
    assert list(instance.amount) == [1201 * 4096, 1202 * 4096]


def test_selection_keeps_untouched_coordinate_members_lazy():
    m = Prg()
    m.day, m.site = I(size=512), I(size=3)
    m.price = P(m.day, m.site, sym=True)
    selected = m.price(m.day[-1], m.site[::-1])
    m.total = sigma(selected)
    assert len(m.day._.family.cache) == 1
    assert m.price.map.compact
    instance = m.instantiate(price=list(range(1536)))
    assert float(instance.total) == 1533 + 1534 + 1535


def test_pending_input_names_follow_partial_bindings():
    model = Prg()
    model.x = V()
    model.price, model.charge = P(sym=True), P(sym=True)
    model.budget = (model.price + model.charge) * model.x <= 8
    half = model.instantiate(price=2)
    with pytest.raises(RuntimeError, match="charge") as exc:
        half.opt()
    assert "price" not in str(exc.value)
    assert half.instantiate(charge=2).A == [[4]]
