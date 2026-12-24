"""Parameter set."""

from __future__ import annotations

import logging
import operator
import weakref
from importlib import import_module
from itertools import product
from typing import TYPE_CHECKING, Self, Union

from gana.types import Number, NumericList, NumericTuple

from ..indexing.staging import CartesianMap, fill_map
from ..plotting.api import ElementPlots
from ..storage import parameters as storage
from ..symbolic import parameters as symbolic
from ._element import _E
from .birth import make_T
from .cases import PCase
from .constraint import C
from .function import F
from .index import I
from .operands import normalize_operand
from .variable import V

logger = logging.getLogger("gana")

if TYPE_CHECKING:
    from .theta import T

# Optional adapters below are disabled; retain their imports and availability
# checks alongside that commented implementation until the adapters return.
# try:
#     from pyomo.environ import Param as PyoParam
#
#     has_pyomo = True
# except ImportError:
#     has_pyomo = False
#
# try:
#     from sympy import Idx, IndexedBase, symbols
#
#     has_sympy = True
# except ImportError:
#     has_sympy = False

# Preserve original union members; keep Self at use sites.
# Forward references preserve runtime introspection without circular imports.
type ArithmeticOperand = Union[
    "V",
    "T",
    "F",
    Number,
    NumericTuple,
    NumericList,
]
type ComparisonOperand = Union[
    "P",
    "T",
    "F",
    Number,
    NumericTuple,
    NumericList,
]


class P(ElementPlots, _E[float]):
    """
    Ordered set of parameters.

    Does not support `inf` or `nan` values.

    :param index: Indices of the parameter set.
    :type index: tuple[I], optional
    :param _: List of parameters. All values are converted to float.
    :type _: list[int | float], optional
    :param sym: Declare an abstract input without numerical values.
        Use ``m.price.instantiate(_=values)`` to bind an input in place
        or ``m.instantiate(price=values)`` to build an independent program.
    :type sym: bool, optional
    :param mutable: If the parameter set is mutable.
    :type mutable: bool, optional
    :param tag: Tag/details
    :type tag: str, optional

    :ivar index: Index of the parameter set
    :vartype index: I
    :ivar _: List of parameters (converted to float)
    :vartype _: list[int | float]
    :ivar mutable: If the parameter set is mutable
    :vartype mutable: bool
    :ivar tag: Tag/details
    :vartype tag: str
    :ivar name: Name, set by the program
    :vartype name: str
    :ivar n: Number id, set by the program
    :vartype n: int
    :ivar map: Index to parameter mapping
    :vartype map: dict[X | Idx, Var]
    :ivar case: Special case of the parameter set
    :vartype case: PCase

    Comparisons defer unsupported operand types to Python reflection. Set
    comparisons use ``all`` except ``!=``, which detects any difference.

    :raises ValueError: If the parameter values and the length of indices do
        not match
    """

    _native_storage: storage.ParameterStorage
    _compact_staging = True
    sym: bool = False
    _implicit_coordinates: bool
    _symbolic_constant: bool = False

    # region Construction and validation

    def __getattr__(self, name):
        """Expose independently editable staging only when explicitly read."""
        if name in ("_", "map") and "_native_storage" in vars(self):
            self._native_storage.expose(self)
            return vars(self)[name]
        raise AttributeError(name)

    @property
    def _numeric_values(self):
        """Read a calculated buffer without exposing its raw declaration."""
        values = vars(self).get("_")
        if isinstance(values, (list, storage.ParameterValues)):
            return values
        native = storage.numeric_storage(self)
        return values if native is None else storage.ParameterValues(native)

    def __len__(self) -> int:
        """Count distinct keys without constructing an intermediate map."""
        if "map" in vars(self):
            return len(self.map)
        return self._native_storage.positions.handle.distinct_len()

    def __iter__(self):
        """Export a calculated vector on demand without decoding labels."""
        if "_" in vars(self):
            return iter(self._)
        return iter(self._native_storage.handle.values())

    def __setattr__(self, name, value):
        """
        Prevent replacement of native facades outside atomic program updates.
        """
        if name in ("_", "map"):
            self._prepare_raw_edit()
        if name == "sym":
            message = "Set sym at construction or via a program replacement"
            raise AttributeError(message)
        object.__setattr__(self, name, value)

    def _prepare_raw_edit(self):
        """Raw edits belong to declarations. Registered facades stay paired."""
        if "_native_storage" not in vars(self):
            return
        if "_" in vars(self):
            raise TypeError(storage._STRUCTURAL)
        self._native_storage.expose(self)

    def __delattr__(self, name):
        """Keep the declaration mode intact after model registration."""
        if name in ("_", "map"):
            self._prepare_raw_edit()
        if name == "sym":
            message = "Cannot delete a parameter's symbolic status"
            raise AttributeError(message)
        object.__delattr__(self, name)

    def __getstate__(self):
        """A copied program reconnects its own abstract inputs."""
        state = vars(self).copy()
        state.pop("_program_ref", None)
        return state

    def instantiate(self, *, _):
        """Supply all values of this registered abstract parameter in place."""
        ref = vars(self).get("_program_ref")
        program = ref() if ref is not None else None
        if program is None or not self.sym or vars(self).get("_replaced"):
            message = "Expected an unbound parameter in a program"
            raise ValueError(message)
        program._instantiate_parameter(self, _)
        return self

    def __setstate__(self, state):
        """Restore Python metadata and rebind a deserialized native payload."""
        self.__dict__.update(state)
        native = self.__dict__.get("_native_storage")
        if native is not None:
            native.root = weakref.ref(self)

    def __init__(
        self,
        *index: I,
        _: list[float] | float | None = None,
        mutable: bool = False,
        tag: str | None = "",
        ltx: str | None = "",
        name: str = "",
        sym: bool = False,
    ):
        """Prepare ordinary numeric data or an opt-in symbolic declaration."""
        if sym:
            index = symbolic.declared_axes(index)
        _E.__init__(self, *index, tag=tag, ltx=ltx, mutable=mutable, name=name)
        self.case = PCase.SET
        self.n_splices = 1
        if sym:
            object.__setattr__(self, "sym", True)
            symbolic.initialize(self, _)
        elif _ is not None:
            self._initialize_values(_)

    @staticmethod
    def _check_literal(value) -> None:
        """Avoid silently stripping a symbolic declaration via float()."""
        if isinstance(value, P) and value.sym:
            message = "Inspect a symbolic parameter's values explicitly"
            raise TypeError(message)

    @staticmethod
    def _literal(value) -> float:
        """Convert a real scalar supplied outside the int/float fast path."""
        P._check_literal(value)
        return storage.finite(value)

    def _initialize_values(self, values) -> None:
        """
        Normalize values and reject length mismatches before filling the map.
        """
        self._check_literal(values)
        if not isinstance(values, list):
            values = normalize_operand(values)
        if isinstance(values, (str, bytes, bytearray)):
            message = "Parameter values cannot be text"
            raise TypeError(message)
        if isinstance(values, (int, float)):
            scalar = storage.finite(values)
            self._implicit_index(1)
            self._ = [scalar] * len(self.map)
            self._set_numeric_case(values)
        else:
            self._ = storage.numerical_data(values)
            if not self.index and self._:
                self._implicit_index(len(self._))
                self.name = "φ"
        if len(self._) != len(self.map):
            message = "Parameter values length must match its coordinates"
            raise ValueError(message)
        fill_map(self.map, self._)

    def _set_numeric_case(self, value: float) -> None:
        """
        Keep constant naming and sign shortcuts consistent after scalar
        updates.
        """
        self.name = str(value)
        if value == 0:
            self.case = PCase.ZERO
        elif value < 0:
            self.case = PCase.NEGNUM
        else:
            self.case = PCase.NUM

    @staticmethod
    def _check_staged_value(mapped, value) -> None:
        """Validate staged values again after any pre-registration edits."""
        if not isinstance(value, (int, float)):
            message = "Parameter values must be numeric"
            raise TypeError(message)
        if mapped is not value and mapped != value:
            message = "Parameter map and values disagree"
            raise ValueError(message)

    def _validated_values(self, *, collect: bool = True) -> dict:
        """Validate raw buffers and optionally collect a detached mutation map.

        Registration consumes the existing buffers immediately, so it needs
        validation without a second coordinate dictionary. Conversion still
        runs in that path to reject invalid numeric subclasses before binding.
        """
        if "_native_storage" in self.__dict__:
            # Both facades are views of one validated native payload.
            return self.map.copy() if collect else {}
        if len(self._) != len(self.map):
            message = "Parameter values length must match its coordinates"
            raise ValueError(message)
        if not collect and self._validate_compact_values():
            return {}
        return self._validate_mapped_values(collect=collect)

    def _validate_compact_values(self) -> bool:
        """Validate raw buffers without keys or redundant float conversion.

        Float subclasses still require their conversion hooks. Rust checks
        every value for finiteness again on entry into native storage.
        """
        mapping = self.map
        if not isinstance(mapping, CartesianMap) or not mapping.compact:
            return False
        for mapped, value in zip(mapping.staged_values(), self._):
            if (
                type(value) is float
                and type(mapped) is float
                and mapped == value
            ):
                continue
            self._check_staged_value(mapped, value)
            storage.finite(value)
        return True

    def _validate_mapped_values(self, *, collect: bool) -> dict:
        """Check edited or irregular maps in their actual insertion order."""
        mapping = {}
        for (key, mapped), value in zip(self.map.items(), self._):
            self._check_staged_value(mapped, value)
            if key is not None:
                converted = storage.finite(value)
                if collect:
                    mapping[key] = converted
        return mapping

    # endregion

    # region Indexing and selection

    def __bool__(self):
        """An abstract parameter has no numerical truth value."""
        if self.sym:
            message = "Unassigned symbolic parameters have no truth value"
            raise TypeError(message)
        return bool(len(self))

    def __getitem__(self, pos):
        """Retain a symbol's provenance through positions and slices."""
        if self.sym:
            return symbolic.positional_selection(self, pos)
        return self._numeric_values[pos]

    def __call__(self, *key: I) -> P:
        """
        Select parameter values by index coordinates in the requested order.

        .. admonition:: Example

            .. code-block:: python

                from gana import I, P, Prg

                p = Prg()
                p.hour = I(size=3)
                p.price = P(p.hour, _=[12, 20, 15])
                assert p.price[1] == 20
                assert list(p.price(p.hour[1:])) == [20, 15]
        """
        if not key or self._unpack_index(key) == self._unpack_index(
            self.index,
        ):
            # if the index is an exact match
            # or no key is passed
            return self

        # the check helps to handle if a variable itself is an index
        # we do not want to iterate over the entire variable set
        # but treat the variable as a single index element
        key = self._normalize_index(key)

        # if a subset is passed,
        # first create a product to match
        # the indices

        # create a new variable set to return
        if self.sym:
            return symbolic.select(self, key)
        p = self._new_selection(P(**self.args), key)
        if not storage.select(self, p, key):
            self._populate_selection(p, product(*key))
        return p

    def _populate_selection(self, selected, coordinates) -> None:
        """Populate Python containers with the historical skip policy."""
        # should be able to map these
        for coordinate in coordinates:
            # this helps weed out any None indices
            # i.e. skips
            index = None if any(i is None for i in coordinate) else coordinate

            if index is None:
                parameter = None
            else:
                parameter = self.map[index]

            selected.map[index] = parameter
            selected._.append(parameter)

    # endregion

    # region Unary operations and conversion

    def __neg__(self):
        """Negate numeric values or preserve a symbolic display operation."""
        if self.sym:
            return symbolic.symbolic_unary(self, "neg", numeric=operator.neg)
        if self.case in symbolic._CONSTANT_CASES and len(self):
            return self._with_values(
                storage.unary(self._numeric_values, operator.neg, "neg"),
                constant=True,
            )

        # else negate the number and return a new parameter set
        p = self._with_values(
            storage.unary(self._numeric_values, operator.neg, "neg"),
            **self.args,
        )
        if self.case == PCase.NEGSET:
            # if this is already a negated set
            # make it a normal set now
            p.name = f"{self.name[1:]}"  # remove the negative sign
            p.case = PCase.SET
        else:
            # if this is a normal set
            # make it a negated set
            p.case = PCase.NEGSET
            p.name = f"-{self}"  # add the negative sign
        # return the new parameter set
        return p

    def __pos__(self):
        """Preserve all values under unary plus."""
        return self

    def __abs__(self):
        """Take absolute numeric values or symbolic absolute value."""
        if self.sym:
            return symbolic.symbolic_unary(self, "abs", numeric=abs)
        if self.case in symbolic._CONSTANT_CASES and len(self):
            return self._with_values(
                storage.unary(self._numeric_values, abs, "abs"),
                constant=True,
                **self.args,
            )
        p = self._with_values(
            storage.unary(self._numeric_values, abs, "abs"), **self.args
        )
        p.name = f"|{self.name}|"
        return p

    def __float__(self):
        """Convert an assigned scalar, rejecting unknowns and vectors."""
        if self.sym:
            symbolic.require_values(self)
            if not symbolic._is_scalar(self):
                message = "Only a scalar symbolic parameter converts to float"
                raise TypeError(message)
            return self._numeric_values[-1]
        if self.case in [PCase.NUM, PCase.NEGNUM, PCase.ZERO]:
            return self._numeric_values[-1]
        message = "Only a scalar parameter converts to float"
        raise TypeError(message)

    # endregion

    # region Arithmetic helpers

    def _with_values(self, values, *, constant=False, **options):
        """Use the declaration's key order, including after domain growth."""
        owned = isinstance(values, import_module("gana._native").NumericOwner)
        if owned or (
            isinstance(values, list) and "_repeated_positions" in vars(self)
        ):
            native = storage.calculated(
                self, values, options, constant=constant
            )
            if native is not None:
                return native
        if owned:
            payload = values.payload()
            values = payload.get(0) if constant else payload.values()
        elif constant:
            values = values[0]
        return self._staged_result(values, options)

    def _staged_result(self, values, options):
        """Preserve implicit indices and insertion order on staged inputs."""
        if isinstance(self.index, set):
            result = P(_=values, **options)
            if symbolic._is_scalar(result):
                result._ = [result[0]] * len(self.map)
            result.index = self.index
            result._implicit_coordinates = False
            result.map = dict(zip(self.map, result._, strict=True))
            return result
        if symbolic._is_scalar(self) and isinstance(values, list):
            return P(_=values, **options)
        result = P(*self.index, _=values, **options)
        if vars(self).get("_implicit_coordinates", False):
            result._implicit_coordinates = True
        return result

    @staticmethod
    def _numeric_payload(other):
        """Read and validate an entire operand before doing arithmetic."""
        other = normalize_operand(other)
        if isinstance(other, (int, float)):
            return (storage.finite(other),), True, True
        if isinstance(other, P):
            return (
                other._numeric_values,
                symbolic._is_scalar(other),
                other.case in symbolic._CONSTANT_CASES,
            )
        if isinstance(other, list) and other:
            return (
                storage.numerical_data(other),
                False,
                False,
            )
        message = (
            "Expected a numeric scalar, parameter or nonempty numeric list"
        )
        raise TypeError(message)

    def _numeric_alignment(self, other):
        """Broadcast a scalar and keep the non-scalar operand's full domain."""
        right, right_scalar, constant = self._numeric_payload(other)
        left_scalar = symbolic._is_scalar(self)
        left = self._numeric_values
        size = len(right) if left_scalar else len(left)
        if not right_scalar and len(right) != size:
            message = (
                "Numeric operand lengths must match unless one is a scalar"
            )
            raise ValueError(message)
        domain = (
            other
            if left_scalar and not right_scalar and isinstance(other, P)
            else self
        )
        fold = constant and self.case in symbolic._CONSTANT_CASES and size > 0
        return left, right, domain, fold, size

    def _numeric_operation(self, other, operation, symbol, reverse=False):
        """Retain symbolic metadata only when a parameter opts in."""
        if self.sym or (isinstance(other, P) and other.sym):
            return symbolic.symbolic_numeric_operation(
                self,
                other,
                operation,
                symbol,
                reverse=reverse,
            )
        left, right, domain, scalar, size = self._numeric_alignment(other)
        if reverse:
            left, right = right, left
        values = storage.calculate(left, right, size, operation, symbol)
        p = domain._with_values(
            values,
            constant=scalar,
            tag=self.tag,
            ltx=self.ltx,
            mutable=self.mutable,
        )
        if not scalar:
            p.name = self._operation_name(other, symbol, reverse)
        return p

    def _operation_name(self, other, symbol, reverse):
        """Keep the input order in the display of a numeric result."""
        label = "φ" if isinstance(other, list) else str(other)
        return (
            f"{label}{symbol}{self}" if reverse else f"{self}{symbol}{label}"
        )

    def _divide_numeric(self, numerator: Number) -> P:
        """Divide numeric values, preserving coordinates and constant cases."""
        return self._numeric_operation(
            numerator, operator.truediv, "/", reverse=True
        )

    # endregion

    # region Binary arithmetic

    # Handling basic operations----
    # if there is a zero on the left, just return P
    # if the other is a parameter, add the values
    # if the other is a function/variable, return a function

    # r<operation>
    # for the right hand side operations
    # they only kick in when the left hand side operator
    # does not have the operation/the operation did not work
    # in this case, we just do the equivalent self

    def __add__(self, other):
        """
        Add real values or defer symbolic addition to expression compilation.
        """
        other = normalize_operand(other)
        if other is None:
            return self
        if isinstance(other, (int, float, list, P)):
            return self._numeric_operation(other, operator.add, "+")
        if isinstance(other, tuple):
            other = make_T(other, index=self.index)
        if isinstance(other, C) and (
            self.sym or "_symbolic_expr" in vars(other)
        ):
            return NotImplemented
        if self.sym:
            return F(one=self, two=other, add=True)
        return F(one=other, two=self, add=True)

    def __radd__(
        self,
        other: Self | ArithmeticOperand | None,
    ) -> P:
        """Add this parameter to a left operand using aligned values."""
        if self.sym and isinstance(other, (int, float, list)):
            return self._numeric_operation(
                other, operator.add, "+", reverse=True
            )
        return self + other

    def __sub__(self, other):
        """
        Subtract real values or preserve the order of symbolic subtraction.
        """
        other = normalize_operand(other)
        if other is None:
            return self
        if isinstance(other, (int, float, list, P)):
            return self._numeric_operation(other, operator.sub, "-")
        if isinstance(other, tuple):
            other = make_T(other, index=self.index)
        if isinstance(other, C) and (
            self.sym or "_symbolic_expr" in vars(other)
        ):
            return NotImplemented
        return F(one=self, two=other, sub=True)

    def __rsub__(
        self,
        other: Self | ArithmeticOperand | None,
    ) -> P | F:
        """
        Subtract the parameter values from the left operand in order.

        .. admonition:: Example

            .. code-block:: python

                from gana import P

                demand = P(_=[3, 7])
                spare_capacity = 10 - demand
                assert list(spare_capacity) == [7, 3]
        """
        if self.sym and other is not None:
            other = normalize_operand(other)
            if isinstance(other, tuple):
                return F(
                    one=make_T(other, index=self.index), two=self, sub=True
                )
            return self._numeric_operation(
                other, operator.sub, "-", reverse=True
            )
        # let negation and __add__ handle the subtraction
        return -self + other

    def __mul__(self, other):
        """Multiply numbers or delegate symbolic scaling to its operand."""
        other = normalize_operand(other)
        if other is None:
            return None
        if isinstance(other, (int, float, list, P)):
            return self._numeric_operation(other, operator.mul, "*")
        if isinstance(other, tuple):
            return make_T(other, index=self.index) * self
        if isinstance(other, (F, V)):
            if self.sym:
                return F(one=self, two=other, mul=True)
            return other * self
        # Let T own its bound-transform rule without a cyclic import.
        return NotImplemented
        # TODO - handle multiplication with other types
        # call multiplication function
        # if isinstance(other, F):
        #     # if other is a function, use it
        #     # let F handle the multiplication
        #     if other.add:
        #         # if the function is an addition, return a function
        #         if self.case in [PCase.NEGNUM, PCase.NEGSET]:
        #             if other.two_type == Elem.P:
        #                 # if the other is a parameter, make it a subtraction
        # return F(one=self * other.one, sub=True, two=self * other.two)
        #             # make it a subtraction
        # return F(one=self * other.one, sub=True, two=self * other.two)

        # return F(one=self * other.one, add=True, two=self * other.two)

        # return F(one=self, mul=True, two=other, one_type=Elem.P)

    def __rmul__(
        self,
        other: Self | ArithmeticOperand | None,
    ) -> P:
        """Multiply the left operand by the corresponding parameter values."""
        # multiplication is commutative
        return self * other

    def __truediv__(self, other: Self | ArithmeticOperand | None) -> P:
        """Divide values, checking denominators even for zero numerators."""
        return self._numeric_operation(other, operator.truediv, "/")

    def __rtruediv__(self, other):
        """
        Evaluate reflected numeric division in its original operand order.
        """
        other = normalize_operand(other)
        if isinstance(other, (int, float, list, P)):
            return self._numeric_operation(
                other,
                operator.truediv,
                "/",
                reverse=True,
            )
        if self.sym and isinstance(other, tuple):
            return F(one=make_T(other, index=self.index), two=self, div=True)
        return self._divide_numeric(1) * other

    def __floordiv__(self, other: Self | ArithmeticOperand | None) -> P:
        """Apply Python floor division, including flooring by one."""
        return self._numeric_operation(other, operator.floordiv, "//")

    def __rfloordiv__(self, other):
        """Apply floor division with the external numerator first."""
        return self._numeric_operation(
            other,
            operator.floordiv,
            "//",
            reverse=True,
        )

    def __rmod__(self, other):
        """Compute remainders with the external dividend first."""
        return self._numeric_operation(other, operator.mod, "%", reverse=True)

    def __rpow__(self, other):
        """Raise external bases to this parameter's numeric exponents."""
        return self._numeric_operation(other, operator.pow, "^", reverse=True)

    def __mod__(self, other: Self | ArithmeticOperand | None) -> P:
        """Compute remainders without shortcuts or recursive fallback."""
        return self._numeric_operation(other, operator.mod, "%")

    def __pow__(self, other: Self | ArithmeticOperand | None) -> P:
        """Retain every declared coordinate, including for exponent zero."""
        if other is None:
            return self
        return self._numeric_operation(other, operator.pow, "^")

    # endregion

    # region Comparisons

    def _scalar(self):
        """A one-element collection still has a positional domain."""
        return symbolic._is_scalar(self)

    def _compare(self, other, operation, some, *, named=True):
        """Preserve reflected modeling operators outside numerical queries."""
        other = normalize_operand(other)
        if not isinstance(other, (P, int, float, list)):
            if not named:
                return NotImplemented
            message = "A numerical predicate needs numerical operands"
            raise TypeError(message)
        if self.sym or (isinstance(other, P) and other.sym):
            message = "Unassigned symbolic parameters cannot be compared"
            raise TypeError(message)
        if isinstance(other, P):
            return self._pairs(
                other._numeric_values, other._scalar(), operation, some, named
            )
        right, scalar, _ = self._numeric_payload(other)
        return self._pairs(right, scalar, operation, some, named)

    def _pairs(self, other, scalar, operation, some, named):
        """Check lengths before comparing pairs in either order."""
        left_scalar = self._scalar()
        left = self._numeric_values
        if not left_scalar and not scalar and len(left) != len(other):
            message = "Parameter comparison lengths must match"
            raise ValueError(message)
        if not len(left) or not len(other):
            return (
                not named
                and operation is operator.eq
                and len(left) == len(other)
            )
        return storage.compare(left, other, operation, some)

    def _signs(self):
        """Use counts for the current native payload or selected snapshot."""
        if self.sym:
            message = "Unassigned symbolic parameters have no numerical signs"
            raise TypeError(message)
        native = storage.numeric_storage(self)
        if native is not None:
            return native.handle.signs()
        counts = [0, 0, 0]
        for value in self:
            counts[0 if value < 0 else 2 if value > 0 else 1] += 1
        return counts

    def __eq__(self, other: object) -> bool:
        """Check whether all entries are equal to the paired value."""
        return self._compare(other, operator.eq, False, named=False)

    def is_any_eq(self, other) -> bool:
        """Check whether any entry is equal to the paired value."""
        return self._compare(other, operator.eq, True)

    def is_all_eq(self, other) -> bool:
        """Check whether all entries are equal to the paired value."""
        return self._compare(other, operator.eq, False)

    def __ne__(self, other: object) -> bool:
        """Check whether any entry is different from the paired value."""
        return self._compare(other, operator.ne, True, named=False)

    def is_any_ne(self, other) -> bool:
        """Check whether any entry is different from the paired value."""
        return self._compare(other, operator.ne, True)

    def is_all_ne(self, other) -> bool:
        """Check whether all entries are different from the paired value."""
        return self._compare(other, operator.ne, False)

    def __lt__(self, other: object) -> bool:
        """Check whether all entries are less than the paired value."""
        return self._compare(other, operator.lt, False, named=False)

    def is_any_lt(self, other) -> bool:
        """Check whether any entry is less than the paired value."""
        return self._compare(other, operator.lt, True)

    def is_all_lt(self, other) -> bool:
        """Check whether all entries are less than the paired value."""
        return self._compare(other, operator.lt, False)

    def __le__(self, other: object) -> bool:
        """Check whether all entries are at most the paired value."""
        return self._compare(other, operator.le, False, named=False)

    def is_any_le(self, other) -> bool:
        """Check whether any entry is at most the paired value."""
        return self._compare(other, operator.le, True)

    def is_all_le(self, other) -> bool:
        """Check whether all entries are at most the paired value."""
        return self._compare(other, operator.le, False)

    def __gt__(self, other: object) -> bool:
        """Check whether all entries are greater than the paired value."""
        return self._compare(other, operator.gt, False, named=False)

    def is_any_gt(self, other) -> bool:
        """Check whether any entry is greater than the paired value."""
        return self._compare(other, operator.gt, True)

    def is_all_gt(self, other) -> bool:
        """Check whether all entries are greater than the paired value."""
        return self._compare(other, operator.gt, False)

    def __ge__(self, other: object) -> bool:
        """Check whether all entries are at least the paired value."""
        return self._compare(other, operator.ge, False, named=False)

    def is_any_ge(self, other) -> bool:
        """Check whether any entry is at least the paired value."""
        return self._compare(other, operator.ge, True)

    def is_all_ge(self, other) -> bool:
        """Check whether all entries are at least the paired value."""
        return self._compare(other, operator.ge, False)

    def is_any_neg(self) -> bool:
        """Check whether any entry is negative."""
        return self._signs()[0] > 0

    def is_all_neg(self) -> bool:
        """Check whether all entries are negative."""
        return bool(len(self)) and self._signs()[0] == len(self)

    def is_any_zero(self) -> bool:
        """Check whether any entry is zero."""
        return self._signs()[1] > 0

    def is_all_zero(self) -> bool:
        """Check whether all entries are zero."""
        return bool(len(self)) and self._signs()[1] == len(self)

    def is_any_pos(self) -> bool:
        """Check whether any entry is positive."""
        return self._signs()[2] > 0

    def is_all_pos(self) -> bool:
        """Check whether all entries are positive."""
        return bool(len(self)) and self._signs()[2] == len(self)

    def is_all_nonneg(self) -> bool:
        """Check the nonempty domain for negative entries."""
        return bool(len(self)) and self._signs()[0] == 0

    def is_all_nonpos(self) -> bool:
        """Check the nonempty domain for positive entries."""
        return bool(len(self)) and self._signs()[2] == 0

    # endregion

    # region Matrix representation

    @property
    def A(self) -> list[list[float]]:
        """Generate a diagonal matrix representation of the variable set"""
        if self.sym:
            symbolic.require_values(self)
        return [[self._[i]] for i in range(len(self))]

    # endregion

    # region Display and representation

    @property
    def ltx(self) -> str:
        """Render symbolic letters raw, ordinary parameters in roman type."""
        if self.sym:
            return self._ltx or self.name.replace("_", r"\_") or "p"
        return r"{\mathrm{" + self._latex_name() + r"}}"

    @property
    def index_ltx(self) -> str:
        """Render grouped coordinates before inspecting singleton axes."""
        if isinstance(self.index, set):
            groups = (",".join(i.ltx for i in idx) for idx in self.index)
            return "(" + ")|(".join(groups) + ")"
        if len(self.index) == 1:
            return self.index[0].ltx
        return ",".join(
            i.ltx if not isinstance(i, list) else i[0].ltx for i in self.index
        )

    def latex(self) -> str:
        """
        LaTeX representation

        :returns: LaTeX representation of the parameter set
        :rtype: str
        """

        if self.sym:
            return symbolic.expression_for(self).latex()
        if self.case in [PCase.NUM, PCase.NEGNUM, PCase.ZERO]:
            return str(self)
        return self.ltx + r"_{" + self.index_ltx + r"}"

    def show(self, descriptive: bool = False):
        """Display the variables

        Args:
            descriptive (bool, optional): If True, shows all parameters.
            Defaults to False.
        """
        if descriptive:
            # just print out the parameters
            for p in self._:
                print(p)

        super().show()

    # endregion

    # region Legacy export sketches

    # def sympy(self):
    #     """symbolic representation"""
    #     if has_sympy:
    #         return IndexedBase(str(self))[
    #             symbols(",".join([f"{d}" for d in self.index]), cls=Idx)
    #         ]
    #     logger.warning(
    # "⚠ sympy is an optional dependency, pip install gana[all] to get optional
    # dependencies ⚠"
    #     )

    # def pyomo(self):
    #     """Pyomo representation"""
    #     # idx = [i.pyomo() for i in self.index]
    #     # return PyoParam(*idx, initialize=self._, doc=str(self))
    #     if has_pyomo:
    #         return PyoParam(
    #             initialize=self._,
    #             doc=str(self),
    #         )
    #     logger.warning(
    # "pyomo is an optional dependency, pip install gana[all] to get optional
    # dependencies"
    #     )

    # endregion
