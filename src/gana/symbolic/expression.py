"""Immutable LaTeX syntax trees independent of the affine compiler."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Literal, Self

type Operation = Literal[
    "symbol",
    "display",
    "number",
    "add",
    "sub",
    "mul",
    "div",
    "floordiv",
    "mod",
    "pow",
    "neg",
    "pos",
    "abs",
    "sum",
]

_SUM = 10
_PRODUCT = 20
_SIGN = 25
_POWER = 30
_ATOM = 40
_PRECEDENCE = {
    "add": _SUM,
    "sub": _SUM,
    "mul": _PRODUCT,
    "mod": _PRODUCT,
    "neg": _SIGN,
    "pos": _SIGN,
    "pow": _POWER,
    "sum": _SUM,
}


def _juxtapose(left: str, right: str) -> str:
    """Keep adjacent numerals distinct and terminate TeX control words."""
    if left[-1:].isdigit() and right[:1].isdigit():
        return left + r"\cdot " + right
    if re.match("[a-zA-Z]", right) and re.search(r"\\[a-zA-Z]+$", left):
        return left + " " + right
    return left + right


@dataclass(frozen=True, slots=True)
class SymbolicExpression:
    """Expression for display and dependency tracking, without evaluation.

    Symbol identities are independent of their LaTeX spelling. Coordinates
    belong to leaves so a selection can update each occurrence without
    rewriting a user-supplied TeX string or indexing a scalar coefficient.
    """

    op: Operation
    args: tuple[Self, ...] = ()
    text: str = ""
    name: str = ""
    coordinates: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()

    def __deepcopy__(self, memo) -> Self:
        """Frozen syntax holds only strings and other immutable nodes."""
        return self

    @classmethod
    def symbol(cls, latex: str, *, name: str = "") -> Self:
        """Make one symbolic parameter without assuming its value."""
        return cls("symbol", text=latex, name=name or latex)

    @classmethod
    def display(cls, latex: str) -> Self:
        """Reference an ordinary operand without a symbolic dependency."""
        return cls("display", text=latex)

    @classmethod
    def indexed(
        cls, latex: str, coordinates: tuple[str, ...], *, name: str = ""
    ) -> Self:
        """Index an ordinary operand or a named symbolic parameter."""
        op: Operation = "symbol" if name else "display"
        return cls(op, text=latex, name=name, coordinates=coordinates)

    @classmethod
    def number(cls, number: int | float) -> Self:
        """Render a numerical scalar as a literal."""
        literal = int(number) if isinstance(number, bool) else number
        return cls("number", text=str(literal))

    @classmethod
    def binary(cls, op: Operation, left: Self, right: Self) -> Self:
        """Create a supported binary syntax node."""
        if op not in {"add", "sub", "mul", "div", "floordiv", "mod", "pow"}:
            message = f"Unsupported symbolic binary operation: {op}"
            raise ValueError(message)
        return cls(op, (left, right))

    @classmethod
    def unary(cls, op: Operation, value: Self) -> Self:
        """Create a supported unary syntax node."""
        if op not in {"neg", "pos", "abs"}:
            message = f"Unsupported symbolic unary operation: {op}"
            raise ValueError(message)
        return cls(op, (value,))

    @classmethod
    def reduction(
        cls, value: Self, domain: str = "", *, variable: str = "i"
    ) -> Self:
        """Preserve a sum and its underlying dependencies."""
        return cls("sum", (value,), text=domain, name=variable)

    def nodes(self) -> Iterator[Self]:
        """Visit each shared node once without traversing owner objects."""
        seen: set[int] = set()
        pending = [self]
        while pending:
            node = pending.pop()
            if id(node) not in seen:
                seen.add(id(node))
                yield node
                pending.extend(node.args)

    @property
    def symbols(self) -> frozenset[str]:
        """Return symbolic parameter identities referenced by this tree."""
        return frozenset(n.name for n in self.nodes() if n.op == "symbol")

    def _postorder(self) -> Iterator[Self]:
        """Visit each operand before the operation that uses it."""
        pending = [(self, False)]
        while pending:
            node, visited = pending.pop()
            if node.args and not visited:
                pending.append((node, True))
                pending.extend((child, False) for child in reversed(node.args))
            else:
                yield node

    def _map_leaves(self, project: Callable[[Self], Self]) -> Self:
        """Project coordinates without recursion through deep expressions."""
        stack: list[Self] = []
        for node in self._postorder():
            if not node.args:
                stack.append(project(node))
                continue
            start = len(stack) - len(node.args)
            args = tuple(stack[start:])
            stack[start:] = [replace(node, args=args)]
        return stack[0]

    def align(
        self, labels: tuple[str, ...], rows: tuple[tuple[str, ...], ...]
    ) -> Self:
        """Snapshot labels only when an operand has a different row order."""

        def aligned(leaf: Self) -> Self:
            if leaf.coordinates == labels and not leaf.rows:
                return replace(leaf, rows=rows)
            return leaf

        return self._map_leaves(aligned)

    def select(
        self,
        old: tuple[str, ...],
        new: tuple[str, ...],
        *,
        position: int | None = None,
        positions: tuple[int | None, ...] | None = None,
    ) -> Self:
        """Relabel axes and project independently aligned rows."""
        return self._map_leaves(
            lambda leaf: leaf._project(old, new, position, positions)
        )

    def _project(self, old, new, position, positions) -> Self:
        """Select one leaf in its own coordinate order."""
        if not self.coordinates:
            return self
        if self.rows:
            if position is not None:
                return replace(self, coordinates=self.rows[position], rows=())
            if positions is not None:
                rows = tuple(
                    self.coordinates if i is None else self.rows[i]
                    for i in positions
                )
                labels = rows[0] if len(rows) == 1 else self.coordinates
                return replace(self, rows=rows, coordinates=labels)
        return replace(self, coordinates=self._selected_labels(old, new))

    def _selected_labels(
        self, old: tuple[str, ...], new: tuple[str, ...]
    ) -> tuple[str, ...]:
        """Keep unrelated, repeated and already bound axes intact."""
        if self.coordinates == old:
            return new
        labels: dict[str, deque[str]] = defaultdict(deque)
        for source, target in zip(old, new):
            labels[source].append(target)
        return tuple(
            labels[label].popleft() if labels[label] else label
            for label in self.coordinates
        )

    def _wrapped(
        self, value: str, precedence: int, *, signed: bool = False
    ) -> str:
        """Group low-precedence children and adjacent signs only as needed."""
        if _PRECEDENCE.get(self.op, _ATOM) < precedence or (
            signed and value.startswith(("-", "+"))
        ):
            return f"({value})"
        return value

    def _product(self, lhs: str, rhs: str) -> str:
        """Use coefficient-first juxtaposition without collecting factors."""
        left, right = self.args
        if right.op == "number" and left.op != "number":
            left, right = right, left
            lhs, rhs = rhs, lhs
        lhs = left._wrapped(lhs, _PRODUCT + int(left.op == "mod"))
        rhs = right._wrapped(
            rhs, _PRODUCT + int(right.op == "mod"), signed=True
        )
        return _juxtapose(lhs, rhs)

    def _binary_latex(self, lhs: str, rhs: str) -> str:
        """Respect associativity and the built-in grouping of fractions."""
        left, right = self.args
        if self.op in {"add", "sub"}:
            sign = "+" if self.op == "add" else "-"
            rhs = right._wrapped(
                rhs, _SUM + int(self.op == "sub"), signed=True
            )
            return lhs + sign + rhs
        if self.op == "mul":
            return self._product(lhs, rhs)
        if self.op in {"div", "floordiv"}:
            fraction = rf"\frac{{{lhs}}}{{{rhs}}}"
            if self.op == "floordiv":
                return rf"\left\lfloor{fraction}\right\rfloor"
            return fraction
        if self.op == "mod":
            rhs = right._wrapped(rhs, _PRODUCT + 1, signed=True)
            return left._wrapped(lhs, _PRODUCT) + r"\bmod " + rhs
        if self.op == "pow":
            base = left._wrapped(lhs, _POWER + 1, signed=True)
            return base + rf"^{{{rhs}}}"
        message = f"Unknown symbolic operation: {self.op}"
        raise ValueError(message)

    def _render(self, children: list[str]) -> str:
        """Compose the node given the rendered text of its children."""
        if self.op in {"symbol", "display", "number"}:
            if self.coordinates:
                base = self.text
                if re.search(r"(?<!\\)_", base):
                    base = "{" + base + "}"
                return base + "_{" + ",".join(self.coordinates) + "}"
            return self.text
        if self.op == "sum":
            prefix = (
                rf"\sum_{{{self.name} \in {self.text}}}"
                if self.text
                else r"\sum"
            )
            return prefix + " " + self.args[0]._wrapped(children[0], _PRODUCT)
        if self.op == "abs":
            return rf"\left|{children[0]}\right|"
        if self.op in {"neg", "pos"}:
            prefix = "-" if self.op == "neg" else "+"
            return prefix + self.args[0]._wrapped(
                children[0],
                _PRODUCT + int(self.args[0].op == "mod"),
                signed=True,
            )
        return self._binary_latex(*children)

    def latex(self) -> str:
        """Render even long chains without consuming Python's call stack."""
        rendered: list[str] = []
        for node in self._postorder():
            start = len(rendered) - len(node.args)
            rendered[start:] = [node._render(rendered[start:])]
        return rendered[0]
