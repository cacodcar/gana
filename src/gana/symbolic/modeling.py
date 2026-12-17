"""Display-only mixed symbolic modeling expressions.

Opt-in symbolic coefficients bypass native affine compilation entirely.
Numerical-only F/C/O objects continue using their unchanged constructors.
"""

from __future__ import annotations

from itertools import product

from ..sets.constraint import C
from ..sets.function import F
from .expression import SymbolicExpression as E
from .parameters import expression_for


def has_symbolic(value) -> bool:
    """Inspect local metadata without replaying native expression objects."""
    state = getattr(value, "__dict__", {})
    return bool(state.get("sym") or state.get("_symbolic_expr") is not None)


def _length(value) -> int:
    return len(value) if hasattr(value, "index") else 1


def _expression(value) -> E:
    from ..sets.function import F
    from ..sets.parameter import P

    if isinstance(value, P):
        return expression_for(value)
    if isinstance(value, F) and value.__dict__.get("_symbolic_expr") is not None:
        return value._symbolic_expr
    if isinstance(value, (int, float)):
        return E.number(value)
    if isinstance(value, list):
        return E.display(r"\varphi")
    if hasattr(value, "latex"):
        return E.display(value.latex())
    raise TypeError(f"Unsupported symbolic operand: {type(value).__name__}")


def _root_variables(value):
    from ..sets.function import F
    from ..sets.variable import V

    if isinstance(value, V):
        return [value._owner_root]
    if isinstance(value, F):
        return value.variables
    return []


def _root_thetas(value):
    from ..sets.function import F
    from ..sets.theta import T

    if isinstance(value, T):
        return [value._owner_root]
    if isinstance(value, F):
        return value.rhs_thetas
    return []


def _owners(values, gather):
    owners = {}
    for value in values:
        for owner in gather(value):
            owners[id(owner)] = owner
    return list(owners.values())


def _layout(one, two):
    from ..sets.parameter import P

    lengths = [_length(value) for value in (one, two) if value is not None]
    size = max(lengths, default=1)
    for count in lengths:
        if not count or size % count:
            raise ValueError(
                "Symbolic expression operands have incompatible dimensions"
            )
    candidates = [
        value for value in (one, two)
        if value is not None and hasattr(value, "index") and len(value) == size
    ]
    candidates.sort(key=lambda value: isinstance(value, P))
    axes = tuple(candidates[0].index) if candidates else ()
    return size, axes


class SymbolicF(F):
    """F-compatible symbolic expression; never constructs numeric rows."""

    def __init__(
        self,
        one=None,
        two=None,
        one_type=None,
        two_type=None,
        mul=False,
        add=False,
        sub=False,
        div=False,
        parent=None,
        pos=None,
        index=None,
        case=None,
        consistent=False,
        issumhow=None,
    ):
        from ..sets.cases import Elem

        del one_type, two_type, consistent, issumhow
        if parent is not None:
            raise ValueError("Symbolic rows are created by their owning expression")
        if not any((mul, add, sub, div)):
            raise ValueError("Symbolic functions require one arithmetic operation")
        if sum((mul, add, sub, div)) != 1:
            raise ValueError("Exactly one symbolic arithmetic operation is required")
        if (mul or div) and _root_variables(two) and _root_variables(one):
            raise NotImplementedError(
                "Nonlinear products of decision variables are unsupported"
            )
        if div and (_root_variables(two) or _root_thetas(two)):
            raise NotImplementedError(
                "Division by a decision/parametric variable is nonlinear"
            )
        if mul and not (
            has_symbolic(one)
            or has_symbolic(two)
            or isinstance(one, (int, float))
            or isinstance(two, (int, float))
        ):
            raise NotImplementedError(
                "Multiplication requires numerical parameter scaling"
            )

        operation = (
            "mul" if mul else "add" if add else "sub" if sub else "div"
        )
        self.one, self.two = one, two
        self.mul, self.add, self.sub, self.div = mul, add, sub, div
        self.one_type = self._type(one, Elem)
        self.two_type = self._type(two, Elem)
        self.variables = _owners((one, two), _root_variables)
        self.rhs_thetas = _owners((one, two), _root_thetas)
        self.mul_parameters = []
        self.rhs_parameters = []
        self.case = case
        self.parent, self.pos = None, pos
        self.n = None
        self.pname = ""
        self.category = ""
        self.name = "symbolic"
        self.calculation = None
        self.X = {}
        self._symbolic_expr = E.binary(
            operation, _expression(one), _expression(two)
        )
        self._length, self.index = _layout(one, two)
        if index is not None:
            self.index = tuple(index)
        self._install_rows()

    @staticmethod
    def _type(value, enum):
        from ..sets.function import F
        from ..sets.parameter import P
        from ..sets.theta import T
        from ..sets.variable import V

        if isinstance(value, P):
            return enum.P
        if isinstance(value, V):
            return enum.V
        if isinstance(value, T):
            return enum.T
        if isinstance(value, F):
            return enum.F
        return None

    def _install_rows(self):
        """Expose scalar members required by the existing Prg registries."""
        self._ = [self] if self._length == 1 else []
        keys = list(product(*self.index)) if self.index else [()]
        for position in range(1, self._length + 1):
            if self._length == 1:
                break
            row = object.__new__(SymbolicF)
            row.__dict__.update(self.__dict__)
            row.parent, row.pos, row.n = self, position - 1, None
            row._length, row.index = 1, ()
            row._ = [row]
            row.map = {(): row}
            self._.append(row)
        self.map = dict(zip(keys, self._))

    def __len__(self):
        return self._length

    def __getitem__(self, position):
        return self._[position]

    def __iter__(self):
        return iter(self._)

    def __call__(self, *key):
        if not key or key == self.index:
            return self
        # Selection of a symbolic indexed expression remains display-only.
        raise NotImplementedError(
            "Symbolic F selection requires an explicit indexed expression"
        )

    def latex(self):
        return self._symbolic_expr.latex()

    @property
    def longname(self):
        return self.latex()

    def __neg__(self):
        result = object.__new__(SymbolicF)
        result.__dict__.update(self.__dict__)
        result._symbolic_expr = E.unary("neg", self._symbolic_expr)
        result.parent, result.pos, result.n = None, None, None
        result._install_rows()
        return result

    def __mul__(self, other):
        from ..sets.function import F
        from ..sets.parameter import P

        if other is None:
            return None
        if isinstance(other, (int, float)) and other == 0:
            return 0
        if not isinstance(other, (int, float, list, P)):
            raise NotImplementedError(
                "Multiplication requires a numerical or symbolic parameter"
            )
        return F(one=other, two=self, mul=True)

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        from ..sets.function import F

        return F(one=other, two=self, sub=True)

    def __truediv__(self, other):
        from ..sets.function import F
        from ..sets.parameter import P

        if not isinstance(other, (P, int, float)):
            raise NotImplementedError("Symbolic division requires a parameter")
        return F(one=self, two=other, div=True)

    def sum(self, over=None, position=None):
        """Preserve the symbolic reduction without requesting matrix rows."""
        from ..sets.rows import _axis_position

        axes = self.index
        if over is None:
            if position is not None:
                raise ValueError("A reduction position requires an index")
            remaining = ()
            domain = ""
        else:
            axis = _axis_position(axes, over, position)
            remaining = axes[:axis] + axes[axis + 1:]
            domain = over.ltx
        result = object.__new__(SymbolicF)
        result.__dict__.update(self.__dict__)
        result._symbolic_expr = E.reduction(self._symbolic_expr, domain)
        result._length = (
            len(list(product(*remaining))) if remaining else 1
        )
        result.index = remaining
        result.parent, result.pos, result.n = None, None, None
        result._install_rows()
        return result


class SymbolicC(C):
    """C-compatible unevaluated relation, never holding numerical matrices."""

    def __init__(
        self,
        function,
        leq=False,
        parent=None,
        pos=None,
        nn=False,
        category="General",
    ):
        self.function, self.leq, self.nn = function, leq, nn
        self.parent, self.pos = parent, pos
        self.category, self.pname, self.n = category, None, None
        self.variables = function.variables
        self.index = function.index
        self._symbolic_expr = function._symbolic_expr
        self.binding = False
        self.cons_by_pos = {}
        self._ = [self] if len(function) == 1 else []
        if len(function) > 1:
            for position, row_function in enumerate(function):
                row = object.__new__(SymbolicC)
                row.__dict__.update(self.__dict__)
                row.function = row_function
                row.parent, row.pos, row.n = self, position, None
                row._ = [row]
                self._.append(row)

    def __len__(self):
        return len(self.function)

    def __getitem__(self, position):
        return self._[position]

    def __iter__(self):
        return iter(self._)

    def update_variables(self):
        """Symbolic relations have no numerical constraint memberships."""

    def unregister_variables(self):
        """Symbolic relations have no numerical constraint memberships."""

    def latex(self):
        left = self.function._symbolic_expr
        rel = r"\leq" if self.leq else "="
        if left.op == "sub":
            lhs, rhs = left.args
            body = f"{lhs.latex()} {rel} {rhs.latex()}"
        else:
            body = f"{left.latex()} {rel} 0"
        return body

    def show(self, descriptive=False):
        from IPython.display import Math, display

        if descriptive:
            for row in self._:
                display(Math(row.latex()))
        else:
            display(Math(self.latex()))
