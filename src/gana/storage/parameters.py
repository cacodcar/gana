"""Native parameter storage with synchronized Python facades.

Registered parameters require the Rust extension. Unregistered declarations
retain editable staging buffers; registered aliases share native payloads or
captured immutable versions.
"""

from __future__ import annotations

import operator
import os
import weakref
from collections.abc import Iterator, MutableMapping, MutableSequence
from importlib import import_module
from math import isfinite
from numbers import Complex, Real
from typing import Any

from ..indexing import selection
from ..indexing.coordinates import Positions
from ..sets.cases import PCase
from ..symbolic.errors import require_numeric_operand
from ..utils._display import MappingPreview, SequencePreview


def _validate_backend_setting() -> None:
    """Accept the old native setting; reject retired and invalid modes."""
    setting = os.environ.get("GANA_BACKEND")
    if setting == "python":
        message = (
            "GANA_BACKEND=python is no longer supported. Gana requires Rust; "
            "unset GANA_BACKEND or use rust-parameters."
        )
        raise ValueError(message)
    if setting not in (None, "rust-parameters"):
        message = (
            f"Unknown GANA_BACKEND: {setting!r}. "
            "Unset GANA_BACKEND to use the required Rust backend."
        )
        raise ValueError(message)


def _require_native() -> None:
    """Explain missing extensions; preserve dependency and ABI failures."""
    try:
        import_module("gana._native")
    except ModuleNotFoundError as error:
        if error.name != "gana._native":
            raise
        message = (
            "Gana requires its Rust extension (gana._native). Install a "
            "compatible Gana wheel, or build the extension from this source "
            "checkout with 'python -m pip install .'. A source build requires "
            "Rust 1.88 or newer."
        )
        raise ModuleNotFoundError(message, name="gana._native") from error


_validate_backend_setting()
_require_native()
# Fixed diagnostics retain existing consumers during the branch cleanup.
BACKEND = "rust-parameters"
NATIVE = True

_STRUCTURAL = (
    "Native parameter storage has fixed coordinates; assign P(...) through "
    "its program to resize or replace it"
)


def finite(value, position=0):
    """Accept real scalar inputs without parsing labels as coefficients."""
    if (
        isinstance(value, (str, bytes, bytearray))
        or value is None
        or (isinstance(value, Complex) and not isinstance(value, Real))
    ):
        message = f"Expected a real parameter value at position {position}"
        raise TypeError(message)
    number = value if type(value) is float else float(value)
    if not isfinite(number):
        message = f"Expected finite coefficients at position {position}"
        raise ValueError(message)
    return number


def numerical_data(values):
    """Validate ordinary numerical vectors in bulk, keeping a detached list."""
    data = import_module("gana._native").parameter_data(values)
    if data is not None:
        return data
    return [finite(value, i) for i, value in enumerate(values)]


class ParameterStorage:
    """Coordinate IDs and a shared native payload or immutable snapshot."""

    def __init__(self, keys, values, *, handle=None):
        """Accept validated staging values or an already captured snapshot."""
        self.positions = (
            keys if isinstance(keys, Positions) else Positions.create(keys)
        )
        native = import_module("gana._native")
        if handle is not None:
            self.owner, self.handle = None, handle
        else:
            self.owner = (
                values
                if isinstance(values, native.NumericOwner)
                else native.NumericOwner(values)
            )
            self.handle = self.owner.payload()
        self.root = None

    def __getstate__(self):
        """
        Serialize detached values and coordinates, never locks or addresses.
        """
        return self.positions, self.handle.values()

    def __setstate__(self, state):
        """Reconstruct an independent payload; P restores its weak callback."""
        keys, values = state
        # Older pickles stored the expanded keys instead of a selector.
        self.positions = (
            keys if isinstance(keys, Positions) else Positions.create(keys)
        )
        self.owner = import_module("gana._native").NumericOwner(values)
        self.handle = self.owner.payload()
        self.root = None

    def stage(self, parameter) -> None:
        """Keep a result native until raw staging buffers escape."""
        state = vars(parameter)
        state.pop("_")
        state.pop("map")
        state["_native_storage"] = self

    def expose(self, parameter) -> None:
        """Recreate independent editable buffers before a raw read or write."""
        values = self.handle.values()
        mapping: dict[tuple, float] = {}
        for key, value in zip(self.positions, values, strict=True):
            mapping.setdefault(key, value)
        state = vars(parameter)
        state.update(_=values, map=mapping)
        if len(mapping) != len(values):
            # Neither the map nor a fresh Cartesian product retains duplicates.
            state["_repeated_positions"] = self.positions
        del state["_native_storage"]

    def install(self, parameter) -> None:
        """
        Attach synchronized facades without retaining the owning P strongly.
        """
        self.root = weakref.ref(parameter)
        object.__setattr__(parameter, "_native_storage", self)
        object.__setattr__(parameter, "_", ParameterValues(self))
        object.__setattr__(parameter, "map", ParameterMap(self))

    def write(self, positions, values) -> None:
        """Convert the entire batch before detachment, locking or mutation."""
        converted: list[float] = []
        for value in values:
            require_numeric_operand(value, "Native parameter update")
            converted.append(finite(value, len(converted)))
        native = import_module("gana._native")
        if not isinstance(self.handle, native.NumericPayload):
            handle = native.NumericPayload(self.handle.values())
            handle.set_many(positions, converted)
            self.handle = handle
        else:
            self.handle.set_many(positions, converted)
        self._refresh()

    def _refresh(self) -> None:
        """Refresh constant shortcuts only while these facades are current."""
        parameter = self.root() if self.root is not None else None
        if parameter is not None and parameter._native_storage is self:
            refresh_case(parameter)

    def select(self, keys):
        """
        Resolve coordinates once and pin the current immutable data
        version.
        """
        positions = self.positions.resolve(keys)
        handle = self.handle.take(positions)
        return ParameterStorage(
            self.positions.take(positions),
            (),
            handle=handle,
        )

    def product(self, axes):
        """
        Capture values and Cartesian membership without per-coordinate IDs.
        """
        positions, selector = self.positions.product(axes)
        return ParameterStorage(
            positions,
            (),
            handle=self.handle.select(selector),
        )

    def freeze(self):
        """
        Pin current values for lazy skipped-coordinate compatibility
        facades.
        """
        handle = self.handle
        native = import_module("gana._native")
        if isinstance(handle, native.NumericPayload):
            handle = handle.span(0, 1, len(handle))
        return ParameterStorage(self.positions.freeze(), (), handle=handle)


class ParameterValues(SequencePreview, MutableSequence):
    """List-compatible reads and atomic, length-preserving numeric writes."""

    def __init__(self, storage: ParameterStorage):
        """Retain the payload even after its program replaces the root data."""
        self.storage = storage

    def __len__(self) -> int:
        """Read fixed membership without materializing Python numbers."""
        return len(self.storage.handle)

    def __iter__(self) -> Iterator[float]:
        """Export a coherent detached batch for traversal."""
        return iter(self.storage.handle.values())

    def __getitem__(self, position):
        """Preserve negative positions and detached Python list slices."""
        if isinstance(position, slice):
            return list(self)[position]
        position = range(len(self))[operator.index(position)]
        return self.storage.handle.get(position)

    def __setitem__(self, position, value) -> None:
        """
        Reject resizing; validate all slice values before a single update.
        """
        if isinstance(position, slice):
            require_numeric_operand(value, "Native slice update")
            positions = list(range(len(self))[position])
            values = list(value)
            if len(positions) != len(values):
                raise TypeError(_STRUCTURAL)
        else:
            positions = [range(len(self))[operator.index(position)]]
            values = [value]
        self.storage.write(positions, values)

    def __delitem__(self, position) -> None:
        """Coordinate deletion must use the supported program mutation API."""
        raise TypeError(_STRUCTURAL)

    def insert(self, _position, _value) -> None:
        """Coordinate growth must use the supported program mutation API."""
        raise TypeError(_STRUCTURAL)

    def reverse(self) -> None:
        """Prevent raw reordering of coordinate-aligned values."""
        raise TypeError(_STRUCTURAL)

    def copy(self) -> list[float]:
        """Explicit copies are detached and freely mutable."""
        return list(self)

    def __eq__(self, other):
        """Retain ordinary list comparison for legacy buffer assertions."""
        if isinstance(other, ParameterValues):
            other = list(other)
        return list(self) == other


class ParameterMap(MappingPreview, MutableMapping):
    """Insertion-ordered coordinate mapping over the same numeric payload."""

    def __init__(self, storage: ParameterStorage):
        """Share coordinates and data with the sequence facade."""
        self.storage = storage

    def __len__(self) -> int:
        """Count coordinates without exporting values."""
        return len(self.storage.positions)

    def __iter__(self) -> Iterator[Any]:
        """Traverse coordinates in their registration order."""
        return iter(self.storage.positions)

    def __getitem__(self, key):
        """Resolve one stable ID; missing coordinates retain KeyError."""
        return self.storage.handle.get(self.storage.positions[key])

    def __setitem__(self, key, value) -> None:
        """Point writes update both facades through their common payload."""
        self.update({key: value})

    def __delitem__(self, key) -> None:
        """Raw deletion would break coordinate alignment."""
        raise TypeError(_STRUCTURAL)

    def update(self, *args, **kwargs) -> None:
        """
        Validate the full batch before committing; reject coordinate growth.
        """
        incoming = dict(*args, **kwargs)
        if any(not isinstance(key, tuple) for key in incoming):
            raise TypeError(_STRUCTURAL)
        try:
            positions = self.storage.positions.resolve(incoming)
        except KeyError as error:
            raise TypeError(_STRUCTURAL) from error
        self.storage.write(positions, incoming.values())

    def copy(self) -> dict:
        """Export detached coordinates and values in one coherent batch."""
        return dict(zip(self, self.storage.handle.values()))


def select(source, target, axes):
    """
    Select native P values with compact axes and lazy skipped-coordinate
    slots.
    """
    native = source.__dict__.get("_native_storage")
    if native is None:
        return selection.reselect(source, target, axes, "p")
    axes = selection.axes_snapshot(axes)
    if selection.has_placeholders(axes):
        # Validate real coordinates now, even though scalar values remain lazy.
        selected = native.product(selection.valid_axes(axes, "p"))
        selection.install(target, ParameterMap(native.freeze()), axes, "p")
        if not target._.selection.skipped:
            # Arithmetic follows every occurrence. The mapping still has one
            # entry per key and supports its own independent local writes.
            target._.selection.numeric = selected
            target._repeated_positions = selected.positions
    else:
        native.product(axes).install(target)
    return True


def register(parameter) -> None:
    """Copy validated staging values into Rust without redundant Python lists.

    Coordinates are consumed synchronously by Positions.create. NumericOwner
    extracts its own vector, so retaining the old staging list cannot mutate
    the installed payload. Lazy selection facades still need a sequence export.
    """
    require_numeric_operand(parameter, "Native parameter registration")
    if "_" not in vars(parameter):
        # No raw buffers escaped. Install the result's independent Rust owner.
        storage = parameter._native_storage
        if len(parameter) != len(storage.handle):
            message = "Parameter values length must match its coordinates"
            raise ValueError(message)
        storage.install(parameter)
        return
    values = (
        parameter._ if isinstance(parameter._, list) else list(parameter._)
    )
    ParameterStorage(parameter.map, values).install(parameter)


def merge(parameter, incoming, values, warn, version):
    """Stage only incoming coordinates and publish one checked payload."""
    original, number = version
    storage = original
    if storage is None:
        # Pre-native saved owners still have separate numeric buffers.
        prior = parameter._validated_values()
        storage = ParameterStorage(prior, list(prior.values()))
    slots, positions, overlaps = storage.positions.merge(list(values))
    growth = positions is not storage.positions
    index = parameter._merged_index(incoming) if growth else parameter.index
    owner = storage.owner
    replacement = ParameterStorage(positions, (), handle=storage.handle)
    warn(parameter, parameter.map, values, overlaps)
    if vars(parameter).get("_replaced") or (
        vars(parameter).get("_native_storage") is not original
    ):
        message = "Parameter changed during merge"
        raise RuntimeError(message)
    replacement.handle = owner.merge(
        storage.handle, number, slots, list(values.values())
    )
    replacement.owner = owner
    replacement.install(parameter)
    storage.owner = None
    parameter.index = index
    parameter.n_splices += int(growth)
    refresh_case(parameter)


def refresh_case(parameter) -> None:
    """
    Keep scalar shortcuts and printed names consistent with numeric writes.
    """
    old_name = parameter.name
    numeric = parameter.case in (PCase.NUM, PCase.NEGNUM, PCase.ZERO)
    values = parameter._ if numeric else ()
    if values and compare(values, (values[0],), operator.eq, False):
        parameter._set_numeric_case(values[0])
    else:
        parameter.case = PCase.SET
        if numeric:
            parameter.name = parameter._registration_name
    if parameter._ltx == old_name.replace("_", r"\_"):
        parameter._ltx = ""


def _operand(values):
    """Use a captured native version or the actual staged list."""
    if isinstance(values, ParameterValues):
        return values.storage.handle
    if isinstance(values, tuple) and len(values) == 1:
        return values[0]
    return values if type(values) is list else list(values)


def numeric_storage(parameter):
    """A local list edit supersedes the captured selection for arithmetic."""
    values = vars(parameter).get("_")
    if isinstance(values, selection.SelectionValues) and values.data is None:
        return getattr(values.selection, "numeric", None)
    return vars(parameter).get("_native_storage")


def _calculation_positions(domain):
    """Use the same coordinates after resolving an abstract declaration."""
    if domain.sym and not domain._scalar():
        return Positions.create(domain.map)
    native = numeric_storage(domain)
    if native is not None:
        return native.positions
    return vars(domain).get("_repeated_positions")


def calculated(domain, owner, options, *, constant=False):
    """Retain the chosen operand's fixed selector and newly owned buffer."""
    positions = _calculation_positions(domain)
    if positions is None or (not constant and domain._scalar()):
        return None
    if isinstance(owner, list):
        owner = numerical_data(owner)
    storage = ParameterStorage(positions.freeze(), owner)
    if len(storage.handle) != len(positions):
        message = "Parameter values length must match its coordinates"
        raise ValueError(message)
    result = type(domain)(**options)
    result.index = domain.index
    if vars(domain).get("_implicit_coordinates"):
        result._implicit_coordinates = True
    if constant:
        result._set_numeric_case(storage.handle.get(0))
    storage.stage(result)
    return result


def calculate(left, right, sign):
    """Compute registered and staged operands with the same arithmetic."""
    native = import_module("gana._native")
    return native.parameter_values(_operand(left), _operand(right), sign)


def unary(values, sign):
    """Negate or take absolute values without exporting a native operand."""
    source = _operand(values)
    return import_module("gana._native").parameter_values(source, source, sign)


def compare(left, right, operation, some, shape=None):
    """Compare in selection order, stopping at the first decisive value."""
    native = import_module("gana._native")
    return native.parameter_test(
        _operand(left), _operand(right), operation.__name__, some, shape
    )
