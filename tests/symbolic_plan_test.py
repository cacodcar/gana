"""Indexed symbolic formulas keep their declarations until binding."""

from importlib import import_module

import pytest

from gana import I, P, Prg, V, inf, sigma
from gana.symbolic.errors import SymbolicProgramError


def contract():
    p = Prg()
    p.h = I(size=4)
    p.x = V(p.h)
    p.sell = P(p.h, sym=True, ltx=r"\pi")
    p.duty = P(p.h, sym=True, ltx=r"\pi")
    p.rate = P(sym=True)
    gross = p.sell * p.rate - p.duty
    p.net = (gross + gross) / 2 + 1
    p.limit = p.x >= p.net
    p.bill = inf(sigma(p.net * p.x))
    return p


def test_shared_terms_bind_once_without_intermediate_parameter_arrays(
    monkeypatch,
):
    p = contract()
    builds = []
    original = P._with_values

    def record(parameter, values, **options):
        builds.append(values)
        return original(parameter, values, **options)

    monkeypatch.setattr(P, "_with_values", record)
    q = p.instantiate(sell=[2, 4, 6, 8], duty=[1, 3, 5, 7], rate=2)
    expected = [4, 6, 8, 10]
    assert list(q.net) == q.C == expected
    assert q.B == [-4, -6, -8, -10]
    assert len(builds) == 4  # Three input arrays and the result.
    assert p.net.sym and p.is_symbolic
    assert not q.is_symbolic
    q.opt()
    assert q.obj() == sum(x * x for x in expected)


def test_partial_binding_preserves_names_and_refuses_numeric_export(tmp_path):
    p = contract()
    original = p.net.latex()
    half = p.instantiate(sell=[2, 4, 6, 8])
    target = tmp_path / "draft"
    output = target.with_suffix(".mps")
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(SymbolicProgramError, match="duty"):
        half.mps(str(target))
    assert output.read_text(encoding="utf-8") == "existing"
    final = half.instantiate(duty=[1, 3, 5, 7], rate=2)
    assert final.C == [4, 6, 8, 10]
    assert original == p.net.latex()
    assert list(p.sell) == [None] * 4


def test_failed_division_leaves_every_input_unbound():
    p = Prg()
    p.h = I(size=3)
    p.cost = P(p.h, sym=True)
    p.amount = P(p.h, sym=True)
    p.unit = (p.cost + 2) / p.amount
    with pytest.raises(ZeroDivisionError, match="Parameter division by zero"):
        p.instantiate(cost=[1, 2, 3], amount=[3, 0, 5])
    assert list(p.cost) == list(p.amount) == [None] * 3
    q = p.instantiate(cost=[1, 2, 3], amount=[3, 2, 5])
    assert list(q.unit) == [1, 2, 1]


def test_native_plan_rejects_unknown_or_forward_references():
    bind = import_module("gana._native").bind_coefficients
    with pytest.raises(ValueError):
        bind([[1, 2], [3]], [("?", 0, 1)])
    with pytest.raises(IndexError):
        bind([[1, 2], [3]], [("+", 0, 2)])


def test_bound_display_and_roundoff_match_numeric_operators():
    p = Prg()
    p.hour = I("dawn", "dusk")
    p.a = P(p.hour, sym=True, ltx="a")
    p.b = P(p.hour, sym=True, ltx="b")
    p.fee = ((p.a + p.b) - p.a) * 3
    price = [1e20, 0]
    increment = [1, -1.5]
    q = p.instantiate(a=price, b=increment)
    a = P(q.hour, _=price, ltx="a")
    b = P(q.hour, _=increment, ltx="b")
    ordinary = ((a + b) - a) * 3
    assert list(q.fee) == list(ordinary) == [0, -4.5]
    assert q.fee.ltx == ordinary.ltx
    assert q.fee.index == q.a.index
