"""Objective Function"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Literal, cast

from IPython.display import Math, display

from gana.types import Number

from .. import _native
from ..symbolic.errors import symbolic_program_error
from . import evaluation
from .function import F

if TYPE_CHECKING:
    from ..backends.native.algebra import NativeRows
    from .variable import V


def _track(method):
    def update(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        _notify(self.token)
        return result

    return update


def _notify(token):
    import_module("gana.backends.native.registration").notify(token)


class _Costs(list):
    """Keep exposed objective occurrences live across successive edits."""

    def __init__(self, values, token):
        super().__init__(values)
        self.token = token

    def __reduce_ex__(self, protocol):
        return _Costs, (list(self), self.token)

    __setitem__ = _track(list.__setitem__)
    __delitem__ = _track(list.__delitem__)
    __iadd__ = _track(list.__iadd__)
    __imul__ = _track(list.__imul__)
    append = _track(list.append)
    extend = _track(list.extend)
    insert = _track(list.insert)
    pop = _track(list.pop)
    remove = _track(list.remove)
    clear = _track(list.clear)
    reverse = _track(list.reverse)
    sort = _track(list.sort)


class O:
    """
    Objective Function

    :param function: function to minimize
    :type function: F | V
    """

    sense: Literal["min", "max"] = "min"
    vector: tuple[Number, ...] | None = None
    X: dict[int, Number | list[Number]]

    # region Construction and ownership

    def __init__(self, function: F | V, *, parameter=None):
        """Capture one scalar row while retaining the expression for display.

        Indexed objectives must be reduced explicitly. A variable's scalar
        member still exposes a nested A matrix, whereas an F member exposes
        its coefficient vector directly. Constants use F's negated-RHS sign.
        """
        if len(function) != 1 and parameter is None:
            message = (
                "An objective must be scalar; explicitly reduce indexed "
                "expressions with sigma or select one scalar member."
            )
            raise ValueError(message)
        function, initialized = self._initialize_expression(function)
        if initialized:
            return
        # A valid scalar objective has a populated row; preserve the original
        # attribute errors for incomplete expressions rather than filtering.
        self.function = (
            cast("F | V", function[0])
            if all(v.parent is None for v in function.variables)
            else function
        )
        row = cast("F | V", function[0])
        coefficients = row.A
        # The preceding shape check flattens V's single row; F is already flat.
        self.C = list(
            cast(
                "list[Number]",
                coefficients[0]
                if coefficients and isinstance(coefficients[0], list)
                else coefficients,
            )
        )
        self.constant = -(getattr(row, "B", 0) or 0)
        self._ = self.function

        # The index is taken from the function
        self.index = self.function.index
        # so are the variables

        self.variables = list(row.variables)
        # the name, always minimization in gana
        self.name = rf"min({self.function})"
        # whats contained in the set

        # value obtained after optimization
        self.X = {}

        # number in the program
        self.n: int | None = None

        # name given by user in program
        self.pname: str | None = None

    def _initialize_expression(self, function):
        """Capture syntax or native batch metadata before row access."""
        if getattr(function, "__dict__", {}).get("sym"):
            message = "An objective requires a variable or affine expression"
            raise TypeError(message)
        function, initialized = self._initialize_native(function)
        if initialized:
            return function, True
        if getattr(function, "rhs_thetas", ()):
            message = "Theta-dependent objectives are not supported"
            raise ValueError(message)
        node = getattr(function, "__dict__", {}).get("_symbolic_expr")
        if node is not None:
            self._symbolic_expr = node
            self.function = self._ = function
            self.index, self.variables = function.index, function.variables
            self.name = rf"min({function})"
            self.n = self.pname = None
            return function, True
        return function, False

    def _initialize_native(self, function):
        """Reject theta dependence before capturing a native scalar objective.

        An exposed selection must use its shared mutable compatibility rows.
        Return those rows for ordinary initialization when native capture is
        unavailable; leave the scalar-size check with the public constructor.
        """
        if "_native_batch" not in function.__dict__:
            return function, False
        native = cast("NativeRows", function)
        if import_module("gana.backends.native.theta").has_thetas(native):
            message = "Theta-dependent objectives are not supported"
            raise ValueError(message)
        if native._is_lazy():
            import_module("gana.backends.native.algebra").initialize_objective(
                self,
                function,
            )
            return function, True
        return native._materialize(), False

    def update_variables(self):
        """
        Register an objective once per variable identity for solver export.
        """
        if "_symbolic_expr" in self.__dict__:
            return
        if "_native_owners" in self.__dict__:
            import_module("gana.backends.native.algebra").objective_links(self)
            return
        # Repeated terms share a column and must emit one accumulated value.
        for v in {id(v): v for v in self.variables}.values():
            v.min_by.append(self)

    def unregister_variables(self):
        """
        Remove inactive export registrations without discarding solve history.
        """
        if "_symbolic_expr" in self.__dict__:
            return
        if "_native_owners" in self.__dict__:
            import_module("gana.backends.native.algebra").objective_links(
                self,
                remove=True,
            )
            return
        for v in {id(v): v for v in self.variables}.values():
            v.min_by[:] = [
                objective for objective in v.min_by if objective is not self
            ]

    # endregion

    # region Matrix representation

    def _require_numeric(self, operation):
        """Reject direct coefficient and solver access for symbolic rows."""
        node = self.__dict__.get("_symbolic_expr")
        if node is not None:
            raise symbolic_program_error(operation, node.symbols)

    def _native_matrix_current(self):
        """Use the immutable batch captured when the objective was built."""
        return "_native_owners" in self.__dict__

    @property
    def P(self):
        """Variable positions"""
        self._require_numeric("O.P")
        if self._native_matrix_current():
            return self._native_batch.columns(0)
        return [v.n for v in self.variables]

    @property
    def matrix(self) -> dict:
        """
        Map scalar columns to accumulated coefficients, including repeats.
        """
        if self._native_matrix_current() and "C" not in vars(self):
            try:
                return self._native_batch.objective_matrix()
            except OverflowError:
                pass  # Preserve unbounded Python column accumulation.
        # Column IDs may still be unset before registration assigns numbers.
        return evaluation.columns(list(zip(self.P, self.C, strict=True)))

    def _cost_vector(self, width: int) -> list[float]:
        """Accumulate the scalar row in the program's column order.

        The public C list contains one coefficient per occurrence. Once it
        has been exposed, subsequent edits must reach every new vector.
        """
        if self._native_matrix_current() and "C" not in vars(self):
            try:
                return self._native_batch.objective_vector(width)
            except OverflowError:
                pass  # Use Python integers beyond the native range.
        coefficients: list[float] = [0] * width
        for column, coefficient in self.matrix.items():
            coefficients[column] = coefficient
        return coefficients

    def __setattr__(self, name, value):
        """Keep the owner's revision current even for direct scalar writes."""
        token = vars(self).get("_program_token")
        if name == "C" and type(value) is list:
            value = _Costs(value, token)
        object.__setattr__(self, name, value)
        if token is not None and name in {"constant", "C"}:
            _notify(token)

    def __getattr__(self, name):
        """
        Materialize only the native objective attributes explicitly requested.
        """
        if name in {"C", "constant", "X"}:
            self._require_numeric(f"O.{name}")
        if "_native_owners" not in self.__dict__:
            raise AttributeError(name)
        if name == "_native_batch":
            # Copy/pickle can restore O before its function through owner
            # links.
            # Resolve only on use, once the complete graph has received state.
            batch = cast("NativeRows", self.function)._native_batch
            self.__dict__[name] = batch
            return batch
        if name == "C":
            costs = self._native_batch.coefficients(0)
            vars(self)["C"] = _Costs(costs, vars(self).get("_program_token"))
            return vars(self)["C"]
        if name == "variables":
            return cast("F", self.function[0]).variables
        if name == "index":
            return self.function.index
        if name == "name":
            return rf"min({self.function})"
        raise AttributeError(name)

    def __getstate__(self):
        """Serialize native rows through their owning expression only once."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if key != "_native_batch"
        }

    def __setstate__(self, state):
        """
        Restore references without reading a partially reconstructed function.

        Owner membership creates cycles, so the function may receive its native
        batch after this objective. __getattr__ resolves that shared batch on
        first use; it never creates a second copy of the coefficient storage.
        """
        self.__dict__.update(state)

    # endregion

    # region Solution and output

    def declared(self, value):
        """Convert a canonical minimization result to its declaration."""
        if self.vector is not None:
            return list(self.vector)
        return _native.orient_value(value, self.sense == "max")

    def output(self, asfloat: bool = False, *, n_sol: int | None = None):
        """Report a successful solve in the declared direction."""
        number = max(self.X, default=None) if n_sol is None else n_sol
        value = None if number is None else self.X[number]
        if asfloat:
            return value.copy() if isinstance(value, list) else value
        display(Math(self.latex() + r"=" + rf"{value}"))
        return None

    # endregion

    # region Display and export

    def _display_row(self):
        """Exposed affine terms can differ from the original syntax."""
        if "C" not in vars(self):
            return False
        if "_native_owners" in vars(self):
            return self.constant != self._native_batch.offset(
                0
            ) or self.C != self._native_batch.coefficients(0)
        expression = vars(self).get("_declared_expression", self.function)
        return isinstance(expression, F) and not getattr(
            expression, "issumhow", None
        )

    def _row_latex(self):
        """Render the captured values of an editable numerical row."""
        sign = -1 if self.sense == "max" else 1
        terms = [
            rf"{sign * c} \cdot {v.latex()}"
            for c, v in zip(self.C, self.variables, strict=True)
        ]
        if self.constant or not terms:
            terms.append(str(sign * self.constant))
        return " + ".join(terms).replace(" + -", " - ")

    def latex(self):
        """Display the declaration, retaining compact and symbolic sums."""
        if self.vector is not None:
            body = str(list(self.vector))
        elif "_abstract_parameter" in vars(self):
            body = vars(self)["_abstract_parameter"].latex()
        elif self._display_row():
            body = self._row_latex()
        elif "_declared_expression" in vars(self):
            body = vars(self)["_declared_expression"].latex()
        elif self.sense == "max":
            body = rf"-\left({self.function.latex()}\right)"
        else:
            body = self.function.latex()
        return rf"{self.sense} \hspace{{0.2cm}} {body}"

    def show(self):
        """Pretty Print"""
        display(Math(self.latex()))

    def mps(self):
        """Name in MPS file"""
        self._require_numeric("O.mps")
        return f"O{self.n}"

    def __str__(self):
        """Return the objective name."""
        return rf"{self.name}"

    def __repr__(self):
        """Display the objective by name."""
        return str(self)

    def __hash__(self):
        """Hash the objective by name."""
        return hash(str(self))

    # endregion
