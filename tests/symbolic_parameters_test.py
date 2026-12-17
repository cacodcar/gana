"""Regression contract for opt-in symbolic P and predefined Greek symbols."""

from __future__ import annotations

import pytest

from gana import I, P
from gana.syms import alpha, eta, theta


def test_predefined_symbols_are_unassigned_and_immutable():
    assert isinstance(theta, P)
    assert theta.sym
    assert len(theta) == 1
    assert list(theta) == [None]
    assert theta.latex() == r"\theta"
    assert eta.latex() == r"\eta"
    with pytest.raises(TypeError):
        theta.name = "changed"


def test_symbolic_parameter_arithmetic_formats_without_values():
    assert (theta + eta).latex() == r"\theta+\eta"
    assert (theta - eta).latex() == r"\theta-\eta"
    assert (theta * eta).latex() == r"\theta\eta"
    assert (2 * theta).latex() == r"2\theta"
    assert (theta * 2).latex() == r"2\theta"
    assert ((theta + eta) * alpha).latex() == (
        r"(\theta+\eta)\alpha"
    )
    assert (theta / eta).latex() == r"\frac{\theta}{\eta}"
    assert (theta**2).latex() == r"\theta^{2}"
    assert (2 - theta).latex() == r"2-\theta"
    assert (2 / theta).latex() == r"\frac{2}{\theta}"


def test_symbolic_numeric_values_are_available_without_losing_labels():
    a = P(_=2, sym=True, name="a", ltx=r"\alpha")
    b = P(_=3, sym=True, name="b", ltx=r"\beta")
    result = a * b + 1
    assert result.sym
    assert result._ == [7.0]
    assert result.latex() == r"\alpha\beta+1"
    assert a.latex() == r"\alpha"


def test_indexed_symbol_retains_coordinate_domain():
    index = I("north", "south")
    price = P(index, sym=True, name="price", ltx=r"\pi")
    assert price.sym
    assert len(price) == 2
    assert list(price) == [None, None]
    assert (price * 2).sym
    assert len(price * 2) == 2


def test_ordinary_parameter_arithmetic_is_unchanged():
    a = P(_=2)
    b = P(_=3)
    result = a * b
    assert not a.sym
    assert not b.sym
    assert not result.sym
    assert result._ == [6.0]
