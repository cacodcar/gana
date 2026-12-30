"""Display-only affine expressions with shared syntax and lazy scalar rows.

The output coordinates follow Gana's consecutive-repeat rule. They live
separately from the immutable syntax, so projecting a scalar never needs
an affine matrix, a numeric placeholder or a tree for every other row.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import chain, product
from math import isfinite
from typing import cast

from .. import _native
from ..backends.native.algebra import _layout as _output_layout
from ..indexing.coordinates import Positions
from ..indexing.staging import CartesianMap
from ..sets.birth import make_T
from ..sets.cases import FCase
from ..sets.constraint import C
from ..sets.function import F
from ..sets.index import I
from ..sets.operands import normalize_operand
from ..sets.parameter import P
from ..sets.readonly import Values, freeze
from ..sets.rows import _axis_position, reduction_coordinates
from ..sets.theta import T
from ..sets.variable import V
from . import plan
from .errors import symbolic_program_error
from .expression import SymbolicExpression as E
from .parameters import (
    _capture,
    _is_scalar,
    coefficient,
    expression_for,
    replace_values,
)


def _labels(axes):
    """Keep one subscript per axis, including repeated axes."""
    if isinstance(axes, set):
        groups = (",".join(_labels(group)) for group in axes)
        return ("(" + ")|(".join(groups) + ")",)
    return tuple(
        axis[0].ltx if isinstance(axis, list) else axis.ltx for axis in axes
    )


class _ProductKeys(Sequence):
    """Read frozen staging axes without expanding their Cartesian product."""

    def __init__(self, mapping):
        """Keep compact axis snapshots even after the staging P changes."""
        self.axes, self.size = mapping.axes, len(mapping)

    def __len__(self):
        """Count the distinct staged coordinates."""
        return self.size

    def __iter__(self):
        """Stream coordinates in row-major order."""
        return product(*self.axes)

    def __getitem__(self, position):
        """Decode only the requested output position."""
        if isinstance(position, slice):
            return tuple(self[n] for n in range(self.size)[position])
        position = range(self.size)[position]
        coordinate = []
        for axis in reversed(self.axes):
            position, offset = divmod(position, len(axis))
            coordinate.append(axis[offset])
        return tuple(reversed(coordinate))


def _layout(value):
    """Reuse frozen coordinates without replaying native expression rows."""
    if isinstance(value, P) and isinstance(value.map, CartesianMap):
        if value.map.compact:
            return value.index, _ProductKeys(value.map)
    owner = value.__dict__.get("_row_owner")
    if owner is not None:
        axes, keys = _output_layout(owner)
        return axes, (_key(keys, value.pos),)
    axes, keys = _output_layout(value)
    if isinstance(keys, Positions):
        keys = keys.freeze()
    return axes, keys


def _key(keys, position):
    """Read a single output coordinate from a native or Python layout."""
    return (
        keys.key(position) if isinstance(keys, Positions) else keys[position]
    )


def _align(left, right, layouts):
    """Prefer non-parameter domains on ties, matching ordinary row_layout."""
    n, m = len(left), len(right)
    if not min(n, m) or max(n, m) % min(n, m):
        message = f"Operand lengths {n} and {m} are not compatible"
        raise ValueError(message)
    choose_right = n < m or (n == m and isinstance(left, P))
    return layouts[1] if choose_right else layouts[0]


def _operation(mul=False, add=False, sub=False, div=False, **options):
    """Require the same single binary operator for both display paths."""
    flags = {"mul": mul, "add": add, "sub": sub, "div": div}
    if sum(flags.values()) != 1:
        message = "Exactly one arithmetic operation is required"
        raise ValueError(message)
    return next(key for key, enabled in flags.items() if enabled)


def _validate_scaling(coefficient, operand, *, divide):
    """Check known denominators and the stricter direct T scaling domain."""
    if not isinstance(coefficient, P):
        F._nonlinear_error()
    if divide and any(v == 0 for v in coefficient._):
        message = "Division by zero"
        raise ZeroDivisionError(message)
    if isinstance(operand, T):
        _validate_theta_scaling(coefficient, operand)


def _validate_theta_scaling(coefficient, operand):
    """Match the scalar and componentwise domains of ordinary T scaling."""
    if not _is_scalar(coefficient) and len(coefficient) != len(operand):
        message = "Theta scaling requires one coefficient per interval"
        raise ValueError(message)
    if any(v is not None and not isfinite(v) for v in coefficient._):
        message = "Theta scaling requires finite coefficients"
        raise ValueError(message)


def _owners(operand):
    """Collect original owners, avoiding NativeRows compatibility replay."""
    if isinstance(operand, F):
        owner = operand.__dict__.get("_row_owner", operand)
        native = owner.__dict__.get("_native_owners")
        if native is not None:
            return [item.root for item in native]
        if isinstance(operand, SymbolicF):
            return operand.elements
        return [
            obj._owner_root
            for obj in chain(operand.variables, operand.rhs_thetas)
            if isinstance(obj, (V, T))
        ]
    return [operand._owner_root]


def _axis_names(axes):
    """Start with a single printed name for each output dimension."""
    return tuple((label,) for label in _labels(axes))


def _operand_names(value, axes):
    """Include alternate row domains captured inside parameter arithmetic."""
    names = value.__dict__.get("_axis_names") or _axis_names(axes)
    node = value.__dict__.get("_symbolic_expr")
    if not isinstance(value, P) or node is None:
        return names
    groups = [dict.fromkeys(group) for group in names]
    for leaf in node.nodes():
        if leaf.rows and len(leaf.coordinates) == len(groups):
            for group, label in zip(groups, leaf.coordinates):
                group[label] = None
    return tuple(tuple(group) for group in groups)


def _aligned_names(axes, operands, layouts):
    """Collect corresponding axes under consecutive-repeat broadcasting.

    Different domains of the same shape are paired positionally. Reducing
    either domain must bind both indices, even if the original labels differ.
    """
    groups = [dict.fromkeys(group) for group in _axis_names(axes)]
    if not isinstance(axes, set):
        for value, (source, _) in zip(operands, layouts):
            if isinstance(source, set):
                continue
            names = _operand_names(value, source)
            for n, (axis, output) in enumerate(zip(source, axes)):
                if len(axis) != len(output):
                    break
                groups[n].update(dict.fromkeys(names[n]))
    return tuple(tuple(group) for group in groups)


def _bound_labels(node):
    """Find indices already bound by inner sums without parsing LaTeX."""
    for child in node.nodes():
        if child.op == "sum":
            yield from child.name.strip("()").split(",")


def _reduce_expression(node, axes, over, position, names=None):
    """Bind only the reduced subscript, keeping free coordinates selectable."""
    if over is None:
        return E.reduction(node)
    position = _axis_position(axes, over, position)
    names = names or _axis_names(axes)
    before = tuple(chain.from_iterable(names))
    used = set(_bound_labels(node))
    used.update(label.strip("{}") for label in before)
    labels = []
    variable = "i"
    for _ in names[position]:
        while variable in used:
            variable += "'"
        labels.append(variable)
        used.add(variable)
    after = list(names)
    after[position] = tuple(labels)
    body = node.select(before, tuple(chain.from_iterable(after)))
    if len(labels) == 1:
        return E.reduction(body, over.ltx, variable=variable)
    domain = r"\operatorname{zip}(" + ",".join(names[position]) + ")"
    return E.reduction(body, domain, variable="(" + ",".join(labels) + ")")


def _binary_expr(left, right, operation, case=None):
    """Import ordinary affine operations with their true precedence."""
    if case == FCase.NEGVAR:
        return E.unary("neg", _expression(right))
    if case == FCase.FVAR:
        return _expression(right)
    if operation == "mul" and isinstance(right, P):
        left, right = right, left
    return E.binary(operation, _expression(left), _expression(right))


def _native_expr(value, recipe):
    """Read frozen operations without replaying the numerical batch."""
    kind, source, *rest = recipe
    if kind == "binary":
        other, options = rest
        return _binary_expr(
            source, other, _operation(**options), options.get("case")
        )
    if kind == "packed":
        return E.display(f"({value.latex()})")
    child = _expression(source)
    if kind == "sum":
        return _reduce_expression(child, _layout(source)[0], *rest)
    if kind == "select":
        return child.select(_labels(_layout(source)[0]), _labels(rest[0]))
    if kind == "scale":
        return E.binary("mul", expression_for(rest[0]), child)
    # An ordinary objective retains the original scalar syntax.
    return E.unary("neg", child) if kind == "negate" else child


def _element_expr(value):
    """Omit an implicit scalar index even in captured native snapshots."""
    labels = _labels(value.index)
    if len(value) == 1 and value._owner_root.__dict__.get(
        "_implicit_coordinates"
    ):
        labels = ()
    return E.indexed(value.ltx, labels)


def _expression(value) -> E:
    """Freeze syntax before arithmetic, including ordinary affine operands."""
    if isinstance(value, (V, T)):
        return _element_expr(value)
    if not isinstance(value, F):
        return expression_for(value)
    if isinstance(value, SymbolicF):
        return value._display_expr()
    if "_native_recipe" in value.__dict__:
        return _native_expr(value, value.__dict__["_native_recipe"])
    if value.case in (FCase.SUM, FCase.NEGSUM) or value.two is None:
        return E.display(f"({value.latex()})")
    operation = _operation(value.mul, value.add, value.sub, value.div)
    return _binary_expr(value.one, value.two, operation, value.case)


def _selection_axes(axes, request):
    """Resolve a grouped or flat selection in the requested order."""
    if len(request) == 1 and isinstance(request[0], tuple):
        request = request[0]
    if not all(isinstance(axis, I) for axis in request):
        message = "Expression selection requires one index per output axis"
        raise TypeError(message)
    dimensions = (
        {len(group) for group in axes}
        if isinstance(axes, set)
        else {len(axes)}
    )
    if len(request) not in dimensions:
        message = "Expression selection must match its output dimensions"
        raise ValueError(message)
    return request


def _select(axes, keys, request):
    """Retain the corresponding source positions for each selected row."""
    request = _selection_axes(axes, request)
    if isinstance(keys, Positions):
        selected, positions = keys.product(request, last=True)
    else:
        selected = tuple(product(*request))
        lookup = {key: pos for pos, key in enumerate(keys)}
        positions = tuple(lookup[key] for key in selected)
    return request, selected, positions


def sum_parameter(source, over, position):
    """Capture the grouped coordinates and bind the displayed subscript."""
    axes = source.index
    _, output = reduction_coordinates(source)
    formula, (remaining, keys) = plan.reduction(
        coefficient(source), (axes, output), over, position, ordered=False
    )
    result = P(sym=True)
    result.index = remaining
    result._implicit_coordinates = not remaining
    product_axes = plan.product_axes(keys)
    if product_axes is None:
        replace_values(result, dict.fromkeys(keys))
    else:
        result.map = CartesianMap(product_axes)
        vars(result)["_"] = [None] * len(keys)
    vars(result)["_symbolic_expr"] = _reduce_expression(
        expression_for(source),
        axes,
        over,
        position,
        _operand_names(source, axes),
    )
    vars(result)["_calculation"] = formula
    return result


class _Rows(Sequence):
    """Expose stable scalar members only when callers request them."""

    def __init__(self, owner, size):
        """Store the parent once; new members inherit registration offsets."""
        self.owner, self.size = owner, size

    def __len__(self):
        """Count rows without decoding coordinates."""
        return self.size

    def __getitem__(self, position):
        """Preserve row identity, negative indices and slice list semantics."""
        if isinstance(position, slice):
            return [self[n] for n in range(self.size)[position]]
        position = range(self.size)[position]
        cache = self.owner._symbolic_rows
        if position not in cache:
            row = self.owner._member(position)
            start = self.owner.__dict__.get("_symbolic_number_start")
            row.n = None if start is None else start + position
            cache[position] = row
        return cache[position]


def _install_rows(owner, size):
    """Delay scalar creation for functions and constraints alike."""
    owner._symbolic_rows = {}
    owner._ = _Rows(owner, size)


class SymbolicF(F):
    """A display-only affine function with a single shared expression tree."""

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
        *,
        relation_inequality=None,
        relation_projection=None,
    ):
        """Resolve operand types without compiling or inverting operands."""
        del one_type, two_type  # Validate actual operands over type hints.
        if parent is not None or issumhow is not None or pos is not None:
            message = "Symbolic members and reductions require their source"
            raise ValueError(message)
        operation = _operation(mul, add, sub, div)
        if relation_inequality is not None:
            self._relation_inequality = relation_inequality
        self._relation_projection = relation_projection
        left, right = self._operands(one, two, mul, div)
        self.one, self.two = _capture(left), _capture(right)
        self.case, self.consistent = case, consistent
        self.calculation = self.issumhow = None
        self.handle_rel(mul, add, sub, div, ignore=True)
        self.make_args()
        self._capture_owners(left, right)
        self._source = None
        self._symbolic_expr = _binary_expr(left, right, operation)
        self._layouts = (_layout(left), _layout(right))
        self._align_layout(left, right, operation)
        self._axis_names = _aligned_names(
            self.index, (left, right), self._layouts
        )
        if index is not None:
            self.index = tuple(index)
        self._formula, self._formula_owners = plan.affine(self, operation)

    def _align_layout(self, left, right, operation):
        """Project shared axes before falling back to positional repetition."""
        explicit = self._relation_projection is not None
        if not explicit:
            self._relation_projection = plan.projection(
                left, right, self._layouts, operation
            )
        if self._relation_projection is None:
            self._bind_layout(_align(left, right, self._layouts))
            return
        same_rank = len(self._layouts[0][0]) == len(self._layouts[1][0])
        if self.mul or self.div or explicit or same_rank:
            self._project_left = isinstance(left, P)
        else:
            self._project_left = len(self._layouts[0][0]) < len(
                self._layouts[1][0]
            )
        self._bind_layout(self._layouts[int(self._project_left)])

    def _coerce_addend(self, other):
        """Allow implicit interval literals before the row count is known."""
        if isinstance(other, tuple):
            return make_T(other)
        return super()._coerce_addend(other)

    def _operands(self, one, two, mul, div):
        """Resolve scalar and vector literals using the existing F rules."""
        left, right = self.types(one, None, two, None)
        if mul and isinstance(right, P):
            left, right = self.types(right, None, left, None)
        if (mul or div) and "_relation_inequality" not in vars(self):
            coefficient, operand = (left, right) if mul else (right, left)
            _validate_scaling(coefficient, operand, divide=div)
        return left, right

    def _capture_owners(self, left, right):
        """Keep variable, theta and parameter dependencies by identity."""
        owners = {id(o): o for obj in (left, right) for o in _owners(obj)}
        self.variables = [v for v in owners.values() if isinstance(v, V)]
        self.rhs_thetas = [t for t in owners.values() if isinstance(t, T)]
        coefficients = [p for p in owners.values() if isinstance(p, P)]
        self.mul_parameters, self.rhs_parameters = (
            (coefficients, []) if self.mul else ([], coefficients)
        )

    def _bind_layout(self, layout):
        """Start a fresh collection, independent of earlier registry labels."""
        self.parent = self.pos = self.n = None
        self.category = self.pname = ""
        self._row_layout = layout
        self.index, keys = layout
        self.__dict__.pop("map", None)
        self.__dict__.pop("_symbolic_number_start", None)
        _install_rows(self, len(keys))

    def _derive(self, node, layout, source=None):
        """Share operands and ownership across reductions and selections."""
        result = object.__new__(SymbolicF)
        result.__dict__.update(self.__dict__)
        result._symbolic_expr = node
        result._source = source
        result._bind_layout(layout)
        return result

    def _member(self, position):
        """Retain scalar identity and coordinates without copying syntax."""
        axes, keys = self._row_layout
        coordinate = _key(keys, position)
        row = self._derive(self._symbolic_expr, (axes, (coordinate,)))
        row._formula = _native.Expression("select", [position], self._formula)
        row.parent, row.pos, row.index = self, position, coordinate
        row.category, row._ = self.category, [row]
        return row

    def _display_expr(self):
        """Project a scalar only for display or further arithmetic."""
        if self.parent is None:
            return self._symbolic_expr
        return cast("SymbolicF", self.parent)._at(self.pos)

    def _at(self, position):
        """Follow each operand's independently ordered coordinates."""
        if self.parent is not None:
            return self._display_expr()
        if self._source is not None:
            source, positions = self._source
            if positions is None:
                return E.unary("neg", source._at(position))
            return source._at(positions.position(position))
        if self.case == FCase.SUM:
            axes, keys = self._row_layout
            return self._symbolic_expr.select(
                _labels(axes), _labels(_key(keys, position))
            )
        left, right = self._symbolic_expr.args
        return E.binary(
            self._symbolic_expr.op,
            self._aligned_node(left, self.one, self._layouts[0], position),
            self._aligned_node(right, self.two, self._layouts[1], position),
        )

    def _aligned_node(self, node, operand, layout, position):
        """Repeat each shorter operand consecutively at the output length."""
        axes, keys = layout
        if self._relation_projection is not None and (
            (operand is self.one) == self._project_left
        ):
            position = self._relation_projection.at(position)
        else:
            position //= len(self) // len(keys)
        if isinstance(operand, SymbolicF):
            return operand._at(position)
        return node.select(
            _labels(axes), _labels(_key(keys, position)), position=position
        )

    def __call__(self, *key):
        """Select by output coordinates, retaining the original syntax."""
        if not key or key == self.index:
            return self
        axes, keys = self._row_layout
        request, selected, positions = _select(axes, keys, key)
        node = self._display_expr().select(_labels(axes), _labels(request))
        view = _native.Expression("select", positions, self._formula)
        if len(selected) == 1:
            node = self._at(view.position(0))
        result = self._derive(node, (request, selected), (self, view))
        result._formula = view
        result._axis_names = _axis_names(request)
        return result

    def __getattr__(self, name):
        """Defer the compatibility map and reject numerical row access."""
        if name in {"A", "B", "P", "F", "Z", "X", "Y"}:
            raise symbolic_program_error(
                f"F.{name}", self._symbolic_expr.symbols
            )
        if name == "name":
            return self.latex()
        if name == "map":
            self.map = dict(zip(self._row_layout[1], self))
            return self.map
        raise AttributeError(name)

    def categorize(self, category: str):
        """Label existing rows; untouched rows inherit the category later."""
        self.category = category
        for row in self._symbolic_rows.values():
            row.category = category

    def latex(self):
        """Render a collection or one projected row."""
        return self._display_expr().latex()

    @property
    def longname(self):
        """Return the expression without recursing into reduction operands."""
        return self.latex()

    def __neg__(self):
        """Keep a unary sign around the entire expression."""
        result = self._derive(
            E.unary("neg", self._display_expr()),
            self._row_layout,
            (self, None),
        )
        result._formula = plan.negative(self)
        return result

    def __mul__(self, other):
        """Scale with a parameter, retaining dependencies even at zero."""
        other = normalize_operand(other)
        if other is None:
            return None
        if not isinstance(other, (P, int, float, list)):
            message = "Multiplication requires a parameter coefficient"
            raise NotImplementedError(message)
        return F(one=other, two=self, mul=True)

    def __rsub__(self, other):
        """Keep the minuend on the left of a reflected subtraction."""
        return F(one=other, two=self, sub=True)

    def __truediv__(self, other):
        """Preserve a fraction and check known denominators during creation."""
        return F(one=self, two=normalize_operand(other), div=True)

    def sum(self, over=None, position=None):
        """Reduce actual coordinates without visiting scalar expressions."""
        axes, keys = self._row_layout
        formula, layout = plan.reduction(
            self._formula, (axes, keys), over, position, ordered=True
        )
        node = _reduce_expression(
            self._display_expr(), axes, over, position, self._axis_names
        )
        result = self._derive(node, layout)
        result._formula = formula
        if over is None:
            result._axis_names = ()
        else:
            axis = _axis_position(axes, over, position)
            names = self._axis_names
            after = axis + 1
            result._axis_names = names[:axis] + names[after:]
        result.case, result.issumhow = FCase.SUM, (self, over, position)
        return result

    @property
    def matrix(self):
        """Reject direct sparse numerical coefficient access."""
        raise symbolic_program_error("F.matrix", self._symbolic_expr.symbols)

    def generate_matrices(self):
        """Reject explicit attempts to compile symbolic rows."""
        raise symbolic_program_error(
            "F.generate_matrices", self._symbolic_expr.symbols
        )

    def solution(self, n_sol=0):
        """Symbolic formulations have no numerical solutions."""
        del n_sol
        raise symbolic_program_error("F.solution", self._symbolic_expr.symbols)

    def eval(self, *values, at=None, mp_values=None):
        """Symbolic coefficients cannot be evaluated as numerical rows."""
        del values, at, mp_values
        raise symbolic_program_error("F.eval", self._symbolic_expr.symbols)


class SymbolicC(C):
    """A relation over symbolic rows, with no numerical column memberships."""

    def __init__(
        self,
        function,
        leq=False,
        parent=None,
        pos=None,
        nn=False,
        category="General",
    ):
        """Retain relation flags, source owners and its lazy output domain."""
        self.function, self.leq, self.nn = function, leq, nn
        self.parent, self.pos = parent, pos
        self.category, self.pname, self.n = category, None, None
        self.variables = function.variables
        self.index, self.struct = function.index, function.struct
        self.args = {"leq": leq, "nn": nn}
        self._symbolic_expr = function._symbolic_expr
        self.binding = False
        self.cons_by_pos = {}
        _install_rows(self, len(function))
        freeze(self)

    def _member(self, position):
        """Share the function's matching member without expanding siblings."""
        row = SymbolicC(
            self.function[position],
            self.leq,
            self,
            position,
            self.nn,
            self.category,
        )
        vars(row)["_"] = Values([row])
        return row

    def __getattr__(self, name):
        """Expose the underlying coordinate map only when requested."""
        if name == "map":
            return self.function.map
        raise AttributeError(name)

    def __call__(self, *key):
        """Select corresponding function rows, preserving relation metadata."""
        if not key or key == self.index:
            return self
        return C(self.function(*key), category=self.category, **self.args)

    def categorize(self, category: str):
        """Propagate a category without allocating untouched scalar members."""
        self.category = category
        for row in self._symbolic_rows.values():
            row.category = category

    def update_variables(self):
        """No numerical constraint memberships are installed."""

    def unregister_variables(self):
        """No numerical constraint memberships need removal."""

    def latex(self):
        """Show an outer difference as two sides of a relation."""
        node = cast("SymbolicF", self.function)._display_expr()
        rel = r"\leq" if self.leq else "="
        if node.op == "sub":
            lhs, rhs = node.args
            return f"{lhs.latex()} {rel} {rhs.latex()}"
        return f"{node.latex()} {rel} 0"

    def output(self, n_sol=0, compare=False):
        """Symbolic constraints have no numerical results."""
        del n_sol, compare
        raise symbolic_program_error("C.output", self._symbolic_expr.symbols)

    def mps(self):
        """Reject direct requests for a numerical export identifier."""
        raise symbolic_program_error("C.mps", self._symbolic_expr.symbols)
