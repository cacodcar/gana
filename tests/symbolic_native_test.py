"""Symbolic operands cannot be used as native coefficients."""

import pytest

from gana import I, P, Prg, V
from gana.backends.native import algebra
from gana.storage import parameters
from gana.symbolic.errors import SymbolicProgramError


@pytest.mark.parametrize("value", [None, 0, 2])
def test_native_dispatch_rejects_symbols_before_packing(value, monkeypatch):
    """No native allocation may occur even for the numeric first operand."""
    m = Prg()
    m.x = V()
    if value is not None:
        with pytest.raises(ValueError):
            P(_=value, sym=True, name="cost")
    cost = P(sym=True, name="cost")
    expense = cost * m.x
    numeric = 2 * m.x

    def fail():
        pytest.fail("Symbolic coefficient reached the native backend")

    monkeypatch.setattr(algebra, "_native", fail)
    for operand in (cost, expense):
        with pytest.raises(SymbolicProgramError, match="cost"):
            algebra.try_build(operand, m.x, mul=True)
        with pytest.raises(SymbolicProgramError, match="cost"):
            algebra.try_build(m.x, operand, add=True)
        with pytest.raises(SymbolicProgramError, match="cost"):
            algebra.try_build(numeric, operand, add=True)
        with pytest.raises(SymbolicProgramError, match="cost"):
            algebra.try_sum(operand)
    with pytest.raises(SymbolicProgramError, match="cost"):
        parameters.register(cost)
    assert "_native_storage" not in vars(cost)
    assert "_legacy_cache" not in vars(numeric)


def test_native_writes_reject_symbolic_data_atomically():
    """An implicit float conversion must never discard a symbol."""
    m = Prg()
    m.price = P(_=[1, 3], mutable=True)
    first, last = m.price.map
    source = Prg()
    source.fee = P(sym=True)
    fee = source.fee
    with pytest.raises(SymbolicProgramError, match="fee"):
        m.price._[0] = fee
    with pytest.raises(SymbolicProgramError, match="fee"):
        m.price.map.update({first: 0, last: fee})
    with pytest.raises(SymbolicProgramError, match="fee"):
        m.price._[:] = [2, fee]
    with pytest.raises(SymbolicProgramError, match="rates"):
        m.price._[:] = P(I(size=2), sym=True, name="rates")
    assert list(m.price) == [1, 3]
    assert m.price.map.copy() == {first: 1, last: 3}
    assert not m.is_symbolic
    fee.instantiate(_=4)
    m.price._[0] = float(fee)
    assert list(m.price) == [4, 3]
