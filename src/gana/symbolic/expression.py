"""Immutable, display-only expression trees for opt-in symbolic parameters.

These nodes never carry solver coefficients or evaluate a numerical model.
They are deliberately independent of Gana's Python/Rust affine compiler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Self

type Operation = Literal[
    "symbol", "display", "number", "add", "sub", "mul", "div",
    "floordiv", "mod", "pow", "neg", "pos", "abs", "sum",
]

_PRECEDENCE = {
    "add": 10, "sub": 10, "mul": 20, "div": 20,
    "floordiv": 20, "mod": 20, "neg": 25, "pos": 25,
    "pow": 30, "abs": 40, "sum": 40, "number": 40, "symbol": 40, "display": 40,
}


@dataclass(frozen=True, slots=True)
class SymbolicExpression:
    """Small immutable LaTeX syntax tree; no algebraic simplification.

    Each symbolic leaf records its own semantic name, independently of its
    LaTeX spelling. Ordinary display leaves are not counted as symbols.
    """

    op: Operation
    args: tuple[Self, ...] = ()
    text: str = ""
    name: str = ""

    @classmethod
    def symbol(cls, latex: str, *, name: str = "") -> Self:
        """Make one true symbolic parameter, without assuming its value."""
        return cls("symbol", text=latex, name=name or latex)

    @classmethod
    def display(cls, latex: str) -> Self:
        """Reference an existing nonsymbolic Gana operand for printing."""
        return cls("display", text=latex)

    @classmethod
    def number(cls, number: int | float) -> Self:
        """Represent a numerical scalar exactly as printed by Python."""
        return cls("number", text=str(number))

    @classmethod
    def binary(cls, op: Operation, left: Self, right: Self) -> Self:
        """Create a supported binary syntax node."""
        if op not in {"add", "sub", "mul", "div", "floordiv", "mod", "pow"}:
            raise ValueError(f"Unsupported symbolic binary operation: {op}")
        return cls(op, (left, right))

    @classmethod
    def unary(cls, op: Operation, value: Self) -> Self:
        """Create a supported unary syntax node."""
        if op not in {"neg", "pos", "abs"}:
            raise ValueError(f"Unsupported symbolic unary operation: {op}")
        return cls(op, (value,))

    @classmethod
    def reduction(cls, value: Self, domain: str = "") -> Self:
        """Keep a sum as a display-only expression with its source symbols."""
        return cls("sum", (value,), text=domain)

    @property
    def symbols(self) -> frozenset[str]:
        """Return symbolic parameter identities referenced by this tree."""
        if self.op == "symbol":
            return frozenset({self.name})
        return frozenset().union(*(child.symbols for child in self.args))

    def _wrapped(self, parent_precedence: int, *, equal: bool = False) -> str:
        """Parenthesize exactly when precedence or associativity requires."""
        value = self.latex()
        needs_parens = _PRECEDENCE[self.op] < parent_precedence
        if equal and _PRECEDENCE[self.op] == parent_precedence:
            needs_parens = True
        return f"({value})" if needs_parens else value

    def latex(self) -> str:
        """Render precedence-aware LaTeX without rewriting mathematical form."""
        if self.op in {"symbol", "display", "number"}:
            return self.text
        if self.op == "sum":
            child = self.args[0]
            prefix = (
                rf"\sum_{{i \in {self.text}}}"
                if self.text
                else r"\sum"
            )
            return prefix + " " + child._wrapped(20)
        if self.op in {"neg", "pos", "abs"}:
            inner = self.args[0]
            if self.op == "abs":
                return rf"\left|{inner.latex()}\right|"
            prefix = "-" if self.op == "neg" else "+"
            return prefix + inner._wrapped(_PRECEDENCE[self.op])
        left, right = self.args
        if self.op == "add":
            rhs = f"({right.latex()})" if right.op == "neg" else right._wrapped(10)
            return left._wrapped(10) + "+" + rhs
        if self.op == "sub":
            rhs = (
                f"({right.latex()})"
                if right.op == "neg"
                else right._wrapped(10, equal=True)
            )
            return left._wrapped(10) + "-" + rhs
        if self.op == "mul":
            # Bare juxtaposition is inappropriate between two numerals.
            if left.op == "number" and right.op == "number":
                return left.latex() + r"\cdot " + right.latex()
            if right.op == "number" and left.op != "number":
                left, right = right, left
            if right.op == "neg":
                return left._wrapped(20) + f"({right.latex()})"
            return left._wrapped(20) + right._wrapped(20)
        if self.op == "div":
            return rf"\frac{{{left.latex()}}}{{{right.latex()}}}"
        if self.op == "floordiv":
            fraction = rf"\frac{{{left.latex()}}}{{{right.latex()}}}"
            return rf"\left\lfloor{fraction}\right\rfloor"
        if self.op == "mod":
            return left._wrapped(20) + r"\bmod " + right._wrapped(20)
        if self.op == "pow":
            return left._wrapped(30, equal=True) + rf"^{{{right.latex()}}}"
        raise ValueError(f"Unknown symbolic operation: {self.op}")
