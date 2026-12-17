"""Pure symbolic display trees are independent of numeric solver state."""

from gana.symbolic import SymbolicExpression as E


def test_greek_juxtaposition_and_numeric_coefficients():
    theta = E.symbol(r"\theta", name="theta")
    eta = E.symbol(r"\eta", name="eta")
    assert E.binary("mul", theta, eta).latex() == r"\theta\eta"
    assert E.binary("mul", E.number(2), theta).latex() == r"2\theta"
    assert E.binary("mul", theta, E.number(2)).latex() == r"2\theta"
    assert E.binary("mul", E.number(2), E.number(3)).latex() == r"2\cdot 3"


def test_precedence_and_fraction():
    theta = E.symbol(r"\theta", name="theta")
    eta = E.symbol(r"\eta", name="eta")
    alpha = E.symbol(r"\alpha", name="alpha")
    plus = E.binary("add", theta, eta)
    assert plus.latex() == r"\theta+\eta"
    assert E.binary("mul", plus, alpha).latex() == r"(\theta+\eta)\alpha"
    assert E.binary("mul", theta, plus).latex() == r"\theta(\theta+\eta)"
    assert E.binary("div", plus, alpha).latex() == (
        r"\frac{\theta+\eta}{\alpha}"
    )
    assert E.binary("pow", plus, E.number(2)).latex() == (
        r"(\theta+\eta)^{2}"
    )


def test_subtraction_and_negation():
    a = E.symbol(r"\alpha", name="alpha")
    b = E.symbol(r"\beta", name="beta")
    c = E.symbol(r"\gamma", name="gamma")
    nested = E.binary("add", b, c)
    assert E.binary("sub", a, nested).latex() == r"\alpha-(\beta+\gamma)"
    assert E.unary("neg", nested).latex() == r"-(\beta+\gamma)"
    assert E.binary("mul", E.unary("neg", a), b).latex() == r"-\alpha\beta"
    assert E.binary("pow", E.unary("neg", a), E.number(2)).latex() == (
        r"(-\alpha)^{2}"
    )


def test_tree_is_immutable_and_symbols_are_explicit():
    from dataclasses import FrozenInstanceError

    import pytest

    a = E.symbol(r"\theta", name="theta")
    b = E.display(r"\mathbf{x}")
    expr = E.binary("mul", a, b)
    assert expr.symbols == frozenset({"theta"})
    with pytest.raises(FrozenInstanceError):
        expr.text = "new"


def test_negative_rhs_keeps_multiplication_and_addition_unambiguous():
    a = E.symbol(r"\alpha", name="alpha")
    b = E.symbol(r"\beta", name="beta")
    minus_b = E.unary("neg", b)
    assert E.binary("mul", a, minus_b).latex() == r"\alpha(-\beta)"
    assert E.binary("add", a, minus_b).latex() == r"\alpha+(-\beta)"
    assert E.binary("sub", a, minus_b).latex() == r"\alpha-(-\beta)"
