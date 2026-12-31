"""Bulk native affine operations with explicit, deferred Python compatibility.

Native rows capture numeric values and V/T membership when built.
Legacy scalar objects are created only when an API needs them; no global
expression cache is maintained. Unsupported numeric domains retain Python's
existing exact arithmetic and reduction behavior.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import TYPE_CHECKING, cast
from weakref import WeakValueDictionary

from ...indexing.broadcast import (
    _cartesian,
    indexed,
    project,
    retained_ranks,
    shared_order,
    shared_projection,
)
from ...indexing.coordinates import (
    GroupedPositions,
    Positions,
    coordinate_positions,
)
from ...indexing.ordered import OrderedAxis
from ...indexing.selection import (
    SelectionValues,
    has_shift,
    output_axes,
    padded_selection,
    shifted_product,
)
from ...indexing.staging import Broadcast, CartesianMap, snapshot_values
from ...operators.sigma import sigma
from ...sets.cases import Elem, FCase
from ...sets.function import F
from ...sets.index import I
from ...sets.objective import O
from ...sets.parameter import P
from ...sets.rows import (
    _axis_position,
    check_row_count,
    reduction_coordinates,
    reduction_order,
    row_layout,
)
from ...sets.theta import T
from ...sets.variable import V
from ...storage.parameters import ParameterStorage, finite
from ...storage.symbols import SymbolMap
from ...symbolic.errors import require_numeric_operand
from .theta import anonymous_operand, bind_function, has_thetas
from .theta import restore_operands as restore_theta_operands
from .theta import snapshot as theta_snapshot

if TYPE_CHECKING:
    from ..._native import AffineRows
    from ...storage.symbols import SymbolStorage
    from .render import _Renderer
    from .theta import PendingTheta

_REPLAY_LIMIT = 24
_LEGACY = ContextVar("gana_legacy_affine", default=False)
_DISPLAY: ContextVar[_Renderer | None] = ContextVar(
    "gana_affine_display",
    default=None,
)
_REPLAY_STATE: ContextVar[tuple[list, list, list] | None] = ContextVar(
    "gana_replay_state",
    default=None,
)
SOLUTION_REPLAY: ContextVar[tuple[int, tuple] | None] = ContextVar(
    "gana_solution_replay",
    default=None,
)


def _native():
    """Resolve the explicit backend lazily, after package imports complete."""
    return import_module("gana._native")


def _parameter_snapshot(parameter):
    """
    Capture values without decoding native coordinates or exporting scalars.
    """
    result = object.__new__(type(parameter))
    result.__dict__ = parameter.__dict__.copy()
    storage = parameter.__dict__.get("_native_storage")
    if storage is None:
        mapping = parameter.map
        result._ = snapshot_values(parameter._)
        result.map = (
            mapping.snapshot()
            if isinstance(mapping, CartesianMap)
            else mapping.copy()
        )
        return result
    handle = storage.handle
    if isinstance(handle, _native().NumericPayload):
        handle = handle.span(0, 1, len(handle))
    ParameterStorage(storage.positions.freeze(), (), handle=handle).install(
        result,
    )
    return result


def _product_parameter(recipe):
    """Find the parameter that F normalizes to the left of a variable."""
    if recipe[0] != "binary" or not recipe[3].get("mul"):
        return None
    _, left, right, options = recipe
    if not options.get("consistent") and isinstance(right, P):
        left, right = right, left
    if not isinstance(left, P) or not isinstance(right, V):
        return None
    # A grouped selection needs the eager variable's complete member name.
    if any(isinstance(axis, (list, tuple, set)) for axis in right.index):
        return None
    return left


def _single_literal(source, other):
    """A repeated boundary may collapse several literal keys into one."""
    if not isinstance(source._, Broadcast):
        return False
    if isinstance(other, V) and padded_selection(other) is not None:
        return True
    return isinstance(other, (V, T, NativeRows)) and len(source) == len(other)


def _operand(value, other=None):
    """
    Compile supported owners in one binding call; return None for fallback.
    """
    if isinstance(value, NativeRows):
        return (
            value._native_batch,
            value._native_owners,
            capture(value),
            Elem.F,
        )
    if isinstance(value, P):
        # A missing parameter is not a numeric zero at a shifted boundary.
        if (
            "_native_storage" not in vars(value)
            and isinstance(value._, SelectionValues)
            and value._.selection.skipped
        ):
            return None
        source = _parameter_snapshot(value)
        if _single_literal(source, other):
            batch = _native().AffineRows.constants([source._.value])
            return batch, (), source, Elem.P
        storage = source.__dict__.get("_native_storage")
        batch = (
            _native().AffineRows.numeric(storage.handle)
            if storage
            else _native().AffineRows.constants(list(source._))
        )
        return batch, (), source, Elem.P
    return _symbol_operand(value)


def _window_operand(value):
    """Separate source tokens from the output labels used for reductions."""
    window = padded_selection(value)
    if window is None or not isinstance(window.source, SymbolMap):
        return None
    storage = window.source.storage
    if window.offsets is not None:
        batch = _native().AffineRows.window(
            storage.positions.handle, offsets=list(window.offsets)
        )
    else:
        batch = _explicit_window(window, storage)
    if batch is None:
        return None
    source = value.copy()
    source._ltx = value._ltx
    return batch, (storage.owner,), source, Elem.V


def _explicit_window(window, storage):
    """Translate supplied irregular keys into owner tokens."""
    table = storage.positions
    return _native().AffineRows.window(table.handle, window.tokens(table))


def _symbol_operand(value):
    """Capture stable symbol IDs; anonymous theta columns bind later."""
    if not isinstance(value, (V, T)):
        return None
    if isinstance(value, T) and not len(value):
        # Empty theta arithmetic retains its existing compatibility errors.
        return None
    if "_symbol_storage" not in value.__dict__:
        if isinstance(value, V):
            return _window_operand(value)
        owner = vars(value).get("_member_owner")
        if owner is not None:
            positions = owner.positions.take([value.pos])
            batch = _native().AffineRows.variables(positions.handle)
            return batch, (owner,), value, Elem.T
        pending = anonymous_operand(value, _native())
        return (*pending, Elem.T) if pending is not None else None
    if isinstance(value, V):
        source = value.copy()
        # This copy freezes membership, not display syntax. Replay performs
        # the ordinary F snapshot, which adds the public copy's font wrapper.
        source._ltx = value._ltx
    else:
        source = theta_snapshot(value)
    storage = source.__dict__["_symbol_storage"]
    return (
        _native().AffineRows.variables(storage.positions.handle),
        (storage.owner,),
        source,
        Elem.V if isinstance(value, V) else Elem.T,
    )


def _merge_owners(left, right):
    """Assign slots by identity, never invoking symbolic equality."""
    return _native().merge_owners(left, right)


def capture(source):
    """Freeze a selection's parent chain when it becomes an operand.

    A coordinate selection follows later named merges. The expression built
    from that selection still refers to its original rows, even when replayed
    for display or restored from a saved model.
    """
    if source._native_recipe[0] != "select":
        return source
    result = object.__new__(NativeRows)
    vars(result).update(vars(source))
    vars(result).pop("_native_dependents", None)
    operation, parent, key = source._native_recipe
    result._native_recipe = operation, capture(parent), key
    result._native_snapshot = True
    return result


def splice_rows(left, right, positions, layout, name, *, replace=False):
    """Merge intact batches without allocating Python variables or rows."""
    if not all(isinstance(f, NativeRows) for f in (left, right)):
        return None
    owners, _, slots = _merge_owners(left._native_owners, right._native_owners)
    source = left._native_batch
    combine = source.replace_at if replace else source.splice
    batch = combine(right._native_batch, positions, slots)
    return _make(batch, owners, ("packed", name), layout)


def _domain(left, right):
    """
    Match ordinary F's longest-operand domain and symbolic tie preference.
    """
    use_right = _native().target_right(
        len(left[0]), len(right[0]), left[3] == Elem.P
    )
    return right[2] if use_right else left[2]


def _make(batch, owners, recipe, domain):
    """
    Create an F-compatible handle without invoking the legacy constructor.
    """
    result = object.__new__(NativeRows)
    result._native_batch, result._native_owners = batch, owners
    depth = 1 + max(
        (
            vars(item).get("_native_depth", 0)
            for item in recipe[1:]
            if isinstance(item, NativeRows)
        ),
        default=0,
    )
    if depth >= _REPLAY_LIMIT and recipe[0] == "binary":
        # The batch already owns every term. Bound the depth of subsequent
        # Python formatting and row replay without merging columns.
        _, left, right, options = recipe
        sign = (
            "*" if options.get("mul") else "-" if options.get("sub") else "+"
        )
        recipe = ("packed", f"({left} {sign} {right})")
        domain = _layout(domain)
        depth = 0
    result._native_depth = depth
    result._native_recipe, result._native_domain = recipe, domain
    # Default row IDs depend on the replayed form (a root or a scalar row).
    # Registration can assign n directly without triggering compatibility.
    result.pname, result.category = "", ""
    result._register_selection()
    result._sealed = True
    return result


def try_build(one=None, two=None, **options):
    """
    Dispatch ordinary affine roots; incompatible domains use the old path.
    """
    require_numeric_operand(one, "Native affine construction")
    require_numeric_operand(two, "Native affine construction")
    renderer = _DISPLAY.get()
    if renderer is not None:
        return renderer.binary(one, two, **options)
    if _LEGACY.get() or options.get("parent") is not None:
        return None
    operations = [name for name in ("add", "sub", "mul") if options.get(name)]
    if len(operations) != 1 or options.get("div") or options.get("issumhow"):
        return None
    try:
        return _build(one, two, operations[0], options)
    except OverflowError:
        # i128 overflow and nonrepresentable integers preserve Python behavior.
        return None


def _build(one, two, operation, options):
    """
    Combine compatible native operands after validating explicit type hints.
    """
    left = _operand(one, two)
    if left is None or options.get("one_type") not in (None, left[3]):
        return None
    right = _operand(two, one)
    if right is None or options.get("two_type") not in (None, right[3]):
        return None
    if not left[1] and not right[1]:
        return None
    if operation == "mul" and Elem.P not in (left[3], right[3]):
        return None
    return _combine(left, right, operation, options)


def _families(axes):
    """Pass immutable family identities and extents for ordered products."""
    return [(id(getattr(axis, "family", axis)), len(axis)) for axis in axes]


def _expand(batch, small, large):
    """Send ordered family identities to Rust."""
    source = getattr(small[1], "ordered", None)
    output = getattr(large[1], "ordered", None)
    if source and output and all(isinstance(a, OrderedAxis) for a in source):
        return batch.expand_axes(_families(source), _families(output))
    projection = shared_projection(small, large)
    if projection is None:
        return None
    return batch.take(list(projection.digits[0][1]))


def _shared_rows(left, right, operation):
    """Expand shared operands in the target coordinate order."""
    if len(left[0]) <= 1 or len(right[0]) <= 1:
        return None
    first, second = _layout(left[2]), _layout(right[2])
    reverse = shared_order(
        first[0], second[0], parameter_first=left[3] == Elem.P
    )
    if reverse is None:
        return None
    small, large = (second, first) if reverse else (first, second)
    a, b = left[0], right[0]
    expanded = _expand(b if reverse else a, small, large)
    if expanded is None:
        return None
    a, b = (a, expanded) if reverse else (expanded, b)
    owners, ls, rs = _merge_owners(left[1], right[1])
    batch = a.combine(b, ls, rs, operation)
    op = "+" if operation == "add" else "-"
    name = f"{left[2]} {op} {right[2]}"
    return _make(batch, owners, ("packed", name), large)


def _combine(left, right, operation, options):
    """Project indexed factors before applying positional alignment."""
    if operation != "mul":
        projected = _shared_rows(left, right, operation)
        if projected is not None:
            return projected
    if operation == "mul":
        parameter, source = (
            (left, right) if left[3] == Elem.P else (right, left)
        )
        if indexed(parameter[2]):
            plan = project(parameter[2], _layout(source[2]))
            # Keep the original coordinate decision during replay, even
            # when a deep copy reconstructs ordered index families.
            options = dict(options, _projection=plan)
            if plan is not None:
                batch = source[0].scale_indexed(parameter[0], plan.digits)
                recipe = ("binary", left[2], right[2], options)
                return _make(batch, source[1], recipe, source[2])
    recipe = ("binary", left[2], right[2], options)
    left, right, operation = _theta_order(left, right, operation)
    owners, left_slots, right_slots = _merge_owners(left[1], right[1])
    batch = left[0].combine(right[0], left_slots, right_slots, operation)
    return _make(
        batch,
        owners,
        recipe,
        _domain(right, left) if operation == "rsub" else _domain(left, right),
    )


def _theta_order(left, right, operation):
    """Match F's theta normalization, including term encounter order."""
    swap, operation = _native().affine_order(
        operation, left[3] == Elem.T, right[3] == Elem.T
    )
    if swap:
        return right, left, operation
    return left, right, operation


def _layout(source):
    """
    Resolve reduction axes without constructing any scalar expression rows.
    """
    while isinstance(source, NativeRows):
        source = source._native_domain
    if isinstance(source, tuple):
        return source
    storage = source.__dict__.get("_symbol_storage") or source.__dict__.get(
        "_native_storage",
    )
    if isinstance(source, V) and isinstance(source._, SelectionValues):
        window = padded_selection(source)
        if window is not None and window.offsets is not None:
            return source.index, window.source.storage.positions
        axes, output = row_layout(source)
        return axes, _output_positions(output.axes, len(source))
    if storage is not None:
        shifted = shifted_product(source)
        if shifted is not None:
            return source.index, _output_positions(
                shifted, len(storage.positions)
            )
        return source.index, storage.positions
    return _staged_layout(source)


def _staged_layout(source):
    """Keep a staged numeric vector compact during relation assignment."""
    if isinstance(source, P) and isinstance(source.map, CartesianMap):
        if source.map.compact and len(source.map) == len(source):
            return source.index, source.map
    return row_layout(source)


def _output_positions(axes, size):
    """Keep one slot per occurrence even when output labels repeat."""
    keys = Positions.create(CartesianMap(axes))
    return keys if len(keys) == size else keys.product(axes)[0]


def _selection_layout(source):
    """Reuse frozen owner coordinates; intern derived domains only on demand.

    Reductions already produce unique output coordinates. Legacy parameter
    domains may contain repetitions, so retain their ordered occurrences when
    installing a native table. The cache belongs to this expression only.
    """
    axes, keys = _layout(source)
    if not isinstance(keys, Positions):
        keys = coordinate_positions(keys)
        source._native_domain = axes, keys
    return axes, keys


def _retained_ranks(axes, keys):
    """Keep the declared rank of each retained axis member."""
    if len(axes) != 1 or not isinstance(axes[0], I) or not keys:
        return None
    return retained_ranks(keys, output_axes(axes)[0])


def _reduce(source, over, position, *, ordered=False):
    """Keep coordinates in Rust between successive reductions."""
    batch = source._native_batch
    if over is None:
        if position is not None:
            message = "A reduction position requires an index"
            raise ValueError(message)
        return batch.sum_all(promote=True), ((), ((),))
    axes, keys = _layout(source)
    check_row_count(batch, keys)
    axis = _axis_position(axes, over, position)
    compact = _reduce_product(batch, axes, keys, axis)
    if compact is not None:
        return compact
    after = axis + 1
    if not isinstance(keys, Positions):
        keys = coordinate_positions(keys)
    remaining = axes[:axis] + axes[after:]
    ranks = _retained_ranks(remaining, keys) if ordered else None
    result, handle = batch.sum_sparse(keys.handle, axis, ranks)
    return result, (remaining, GroupedPositions.projected(keys, handle))


def reduction_product(keys, axis):
    """Keep unique Cartesian output coordinates compact through reduction.

    Repeated retained axes require coordinate grouping. A repeated reduced axis
    remains valid: its occurrences are summed in the original encounter order.
    """
    if not isinstance(keys, Positions) or not len(keys):
        return None
    if isinstance(keys, GroupedPositions):
        return None
    shape = keys.handle.reduction_shape(axis)
    if shape is None:
        return None
    product = _cartesian(keys)
    after = axis + 1
    remaining = product[:axis] + product[after:]
    return shape, Positions.create(CartesianMap(remaining))


def _reduce_product(batch, axes, keys, axis):
    """Reduce the same compact axes as a deferred sum."""
    plan = reduction_product(keys, axis)
    if plan is None:
        return None
    shape, output = plan
    after = axis + 1
    reduced = batch.sum_axis(shape, axis, promote=True)
    return reduced, (axes[:axis] + axes[after:], output)


def try_sum(source, over=None, position=None):
    """Return a native reduction when numeric semantics are fully preserved."""
    require_numeric_operand(source, "Native summation")
    renderer = _DISPLAY.get()
    if renderer is not None:
        return renderer.sum(source, over, position)
    if _LEGACY.get():
        return None
    # Anonymous theta maps collapse repeated coordinates before compilation.
    if isinstance(source, T) and len(source._) != len(source.map):
        return None
    operand = _operand(source)
    if operand is None or operand[3] == Elem.P:
        return None
    batch, owners, snapshot, _kind = operand
    holder = _make(batch, owners, (), snapshot)
    try:
        reduced, layout = _reduce(holder, over, position, ordered=True)
    except OverflowError:
        return None
    return _sum_result(reduced, owners, snapshot, over, position, layout)


def _group_keys(axes, output):
    """A rectangular subset may omit entire groups of the declared axis."""
    if isinstance(output, GroupedPositions):
        return output
    if (
        isinstance(output, Positions)
        and len(axes) == 1
        and isinstance(axes[0], I)
        and len(output) != len(axes[0])
    ):
        return tuple(output)
    return output


def _sum_result(reduced, owners, source, over, position, layout):
    """Keep projected sparse groups intact on later scalar access."""
    axes, keys = layout
    output = _group_keys(axes, keys)
    if not len(source) or (
        over is not None and isinstance(output, (tuple, GroupedPositions))
    ):
        # Retain the actual groups on replay. Re-expanding a rectangular
        # grid would add absent coordinates or duplicate sparse terms.
        take = (
            reduction_order(axes, output)
            if isinstance(output, tuple)
            else None
        )
        if take is not None:
            output = tuple(output[n] for n in take)
            reduced = reduced.take(take)
        result = _make(
            reduced,
            owners,
            ("packed", f"sigma({source},{over})"),
            (axes, output),
        )
        vars(result)["_subtotal_layout"] = axes, output
        return result
    return _make(reduced, owners, ("sum", source, over, position), layout)


def _data_operand(source):
    """Keep duplicate and shifted slots even when a map collapses keys."""
    if "_native_storage" not in vars(source) and (
        isinstance(source._, SelectionValues)
        or len(source._) != len(source.map)
    ):
        values = [0 if v is None else v for v in source._]
        _, keys = reduction_coordinates(source)
        check_row_count(values, keys)
        return _native().AffineRows.constants(values), (source.index, keys)
    batch, _, snapshot, _ = _operand(source)
    return batch, snapshot


def sum_parameter(source, over, position):
    """Use the same native grouping and compensated sums as affine offsets."""
    batch, domain = _data_operand(source)
    holder = _make(batch, (), (), domain)
    total, (axes, keys) = _reduce(holder, over, position)
    if not axes and len(total):
        return P(_=total.offset(0))
    result = P(name=f"sigma({source},{over})")
    result.index = axes
    if isinstance(keys, Positions):
        ParameterStorage(keys, total.parameter_offsets()).stage(result)
        return result
    values = total.offsets()
    result._ = [finite(v, i) for i, v in enumerate(values)]
    result.map = dict(zip(keys, result._, strict=True))
    return result


def detached_operand(value):
    """Supply exact scalar arithmetic with retained rows without replay."""
    if not isinstance(value, NativeRows) or _LEGACY.get() or _DISPLAY.get():
        return value
    if value._native_recipe[0] != "packed" or "_legacy_cache" in vars(value):
        return value
    return import_module("gana.backends.native.rows").unpack(value)


def _legacy(value):
    """
    Materialize nested native nodes only inside explicit compatibility work.
    """
    if not isinstance(value, NativeRows):
        return value
    renderer = _DISPLAY.get()
    return renderer.resolve(value) if renderer else value._materialize()


def _replay(recipe):
    """
    Reproduce legacy display, indexing and scalar identity from snapshots.
    """
    operation, source, *rest = recipe
    if operation == "sum":
        return sigma(_legacy(source), *rest)
    if operation == "scale":
        return _legacy(source)._scale_by(rest[0])
    if operation == "negate":
        return -_legacy(source)
    if operation == "objective":
        renderer = _DISPLAY.get()
        value = _legacy(source)
        return renderer.objective(value) if renderer else O(value).function
    if operation == "select":
        return _legacy(source)(*rest[0])
    other, options = rest
    return restore_theta_operands(
        F(one=_legacy(source), two=_legacy(other), **options),
    )


@contextmanager
def _replay_scope():
    """Finish dependency replay before restoring shared registration numbers.

    Selections share scalar rows, so the last registered collection owns their
    final row numbers. Replay order depends on which object is exposed first;
    restore numbered collections in registration order after all pending
    descendants have captured their values. Context isolation keeps nested
    replay in the same transaction without retaining a global expression graph.
    """
    state = _REPLAY_STATE.get()
    if state is not None:
        yield state
        return
    pending: list[NativeRows] = []
    numbered: list[NativeRows] = []
    factors: list[NativeRows] = []
    token = _REPLAY_STATE.set((pending, numbered, factors))
    try:
        yield pending, numbered, factors
        # A selection and its source share scalar identities and numbers.
        while pending:
            child = pending.pop()
            if not child.__dict__.get("_legacy_pending"):
                child._materialize()
        # Distributed products must finish reading the original coefficients.
        for source in factors:
            source._restore_factor()
        for collection in sorted(
            numbered,
            key=lambda item: item._native_number_start,
        ):
            collection._restore_row_metadata()
    finally:
        _REPLAY_STATE.reset(token)


class NativeRows(F):
    """An immutable compiled batch with legacy members available on demand."""

    _native_depth: int
    _native_batch: AffineRows
    _native_owners: tuple[SymbolStorage | PendingTheta, ...]
    _native_recipe: tuple
    _native_domain: object
    _native_dependents: WeakValueDictionary[int, NativeRows]
    _legacy_cache: F

    def __init__(self, *args, **kwargs):
        """The F factory already initialized the returned native instance."""

    def __getattr__(self, name):
        """
        Defer compatibility data; absent display protocols must stay read-only.
        """
        hidden = ("_native", "_legacy", "__", "_repr_", "_ipython_")
        if name.startswith(hidden):
            raise AttributeError(name)
        if name == "_row_layout" and self._is_lazy():
            return _layout(self)
        if name == "index" and self._empty_subtotal():
            return (_layout(self)[0],)
        if name in {"name", "n", "pname", "category"}:
            return getattr(self._display(), name)
        if name == "one" and self._is_lazy():
            factor = self._factor()
            if factor is not None:
                return factor
        return getattr(self._materialize(), name)

    def _empty_subtotal(self):
        """Keep an empty subtotal's index without expanding its terms."""
        return (
            self._is_lazy()
            and not len(self)
            and "_subtotal_layout" in vars(self)
        )

    def _factor(self):
        """Expose an editable P without changing the saved arithmetic."""
        if "_native_factor" not in self.__dict__:
            source = _product_parameter(self._native_recipe)
            if source is None:
                return None
            factor = _parameter_snapshot(source)
            if isinstance(factor._, Broadcast):
                factor._ = list(factor._)
            self._native_factor = factor, factor._, factor.map
        return self._native_factor[0]

    def _restore_factor(self):
        """Keep the public parameter and any aliases after row compilation."""
        factor, values, mapping = self.__dict__.pop("_native_factor")
        legacy = self._legacy_cache
        original = cast("P", legacy.one)
        if legacy._one is original._:
            legacy._one = values
        if legacy._one_map is original.map:
            legacy._one_map = mapping
        vars(legacy)["one"] = legacy.mul_parameters[0] = factor

    def _packed_label(self):
        """Format a bound formula on first display or scalar access only."""
        label = self._native_recipe[1]
        if isinstance(label, str):
            return label
        text = label.latex()
        self._native_recipe = ("packed", text)
        return text

    def _display(self):
        """
        Render private metadata, keeping exposed compatibility edits live.
        """
        if "_legacy_cache" in self.__dict__:
            return self._materialize()
        return import_module("gana.backends.native.render").render(self)

    def _materialize(self):
        """
        Retain scalar identities after the caller explicitly requests them.
        """
        if "_legacy_cache" not in self.__dict__:
            with _replay_scope() as (pending, numbered, factors):
                self._replay_rows()
                if "_native_factor" in self.__dict__:
                    factors.append(self)
                pending.extend(
                    self.__dict__.get("_native_dependents", {}).values(),
                )
                if "_native_number_start" in self.__dict__:
                    numbered.append(self)
        self._restore_root_metadata()
        return self._legacy_cache

    def _restore_rows(self):
        """Reconstruct reduced terms without expanding the weighted inputs."""
        operation, source, *rest = self._native_recipe
        if operation == "packed":
            return import_module("gana.backends.native.rows").unpack(self)
        if (
            operation == "sum"
            and isinstance(source, NativeRows)
            and source._native_batch.is_weighted_pattern()
            and not has_thetas(source)
        ):
            rows = import_module("gana.backends.native.rows")
            return rows.unpack_sum(self, source, *rest)
        return _replay(self._native_recipe)

    def _replay_rows(self):
        """Create compatibility rows once with native dispatch disabled."""
        token = _LEGACY.set(True)
        display = _DISPLAY.set(None)
        self._legacy_pending = True
        try:
            self._legacy_cache = self._restore_rows()
            if "_native_rows" in self.__dict__:
                import_module("gana.backends.native.rows").adopt(self)
            root = vars(self).get("_native_selection_root", self)
            if "_native_theta_bound" in vars(root):
                bind_function(self._legacy_cache)
            self._restore_row_metadata()
            self._restore_solution_values()
            for number, values in (
                vars(self).pop("_evaluated_rows", {}).items()
            ):
                for row, value in zip(self._legacy_cache, values, strict=True):
                    dict.__setitem__(cast("F", row).X, number, value)
        finally:
            self.__dict__.pop("_legacy_pending", None)
            _DISPLAY.reset(display)
            _LEGACY.reset(token)

    def _register_selection(self):
        """Number overlapping selections without retaining discarded views."""
        if (
            self._native_recipe
            and self._native_recipe[0] == "select"
            and "_native_snapshot" not in vars(self)
        ):
            source = self._native_recipe[1]
            selections = vars(source).setdefault(
                "_native_dependents", WeakValueDictionary()
            )
            selections[id(self)] = self

    def _restore_root_metadata(self):
        """Propagate registration labels, including changes after replay."""
        if self._native_recipe[0] == "objective":
            # The selected legacy root can be shared with a named expression.
            # Refresh its labels even when this objective was displayed before.
            self._native_recipe[1]._restore_root_metadata()
        for name in ("n", "pname", "category"):
            if name in self.__dict__:
                setattr(self._legacy_cache, name, self.__dict__[name])

    def _restore_solution_values(self):
        """Replay historical expression evaluation with captured solve values.

        Using the original expression tree preserves arithmetic order. Context
        isolation keeps later edits to scalar X dictionaries authoritative and
        prevents this historical replay from mutating their contents.
        """
        for number, values in self.__dict__.get(
            "_native_solution_values",
            {},
        ).items():
            token = SOLUTION_REPLAY.set((number, values))
            try:
                self._legacy_cache.solution(number)
            finally:
                SOLUTION_REPLAY.reset(token)

    def _restore_row_metadata(self):
        """Keep child-parent identity and row numbers after replay."""
        legacy = self._legacy_cache
        for position, row in enumerate(legacy):
            # Native batch materialization supplies populated scalar rows.
            row = cast("F", row)
            if row.parent is legacy:
                row.parent = self
            start = self.__dict__.get("_native_number_start")
            if start is not None:
                row.n = start + position

    def __len__(self):
        """
        Count rows without constructing any additional wrappers.
        """
        if "_legacy_cache" in self.__dict__:
            return len(self._legacy_cache)
        return len(self._native_batch)

    def __getitem__(self, position):
        """Read only requested scalar rows, retaining ordinary slice lists."""
        if "_legacy_cache" in self.__dict__:
            return self._materialize()[position]
        return import_module("gana.backends.native.rows").read(self, position)

    def solution(self, n_sol=0):
        """Evaluate current decisions from the stored coefficients."""
        if not self._is_lazy() or has_thetas(self):
            return self._materialize().solution(n_sol)
        return import_module("gana.sets.evaluation").solved(self, n_sol)

    def __iter__(self):
        """Construct scalar rows incrementally as the caller consumes them."""
        if "_legacy_cache" in self.__dict__:
            return iter(self._materialize())
        return import_module("gana.backends.native.rows").iterate(self)

    def latex(self):
        """
        Reuse row-class formatting without exposing untouched Python rows.
        """
        return self._display().latex()

    @property
    def longname(self):
        """Preserve compiled selection labels instead of empty F operands."""
        return self._display().longname

    def _is_lazy(self):
        """Report whether a selection and its root still defer row creation."""
        root = self.__dict__.get("_native_selection_root", self)
        return (
            "_legacy_cache" not in self.__dict__
            and "_legacy_cache" not in root.__dict__
        )

    def __call__(self, *key):
        """Select native rows without constructing scalar expression members.

        Flat public indices use shared Rust rows, including after replay.
        Historical grouped keys retain the original F dispatch.
        Native coordinate tables resolve axes into compact local selectors.
        """
        if not key:
            return self
        if not all(isinstance(axis, I) for axis in key):
            return F.__call__(self, *key)
        axes, coordinates = _selection_layout(self)
        if len(key) != len(axes):
            message = "Expression selection must match its output dimensions"
            raise ValueError(message)
        keys, positions = coordinates.product(key, last=True)
        if has_shift(key):
            keys = _output_positions(output_axes(key), len(keys))
        result = _make(
            self._native_batch.select(positions),
            self._native_owners,
            ("select", self, key),
            (key, keys),
        )
        result._native_selection_root = self.__dict__.get(
            "_native_selection_root",
            self,
        )
        result._native_row_selector = positions
        return result

    def _additive(self, other, subtract=False):
        """Capture identity operations without adding a spurious zero label."""
        if (
            isinstance(other, (int, float))
            and other == 0
            and self._is_lazy()
            and self._native_recipe[0] not in {"select", "objective"}
        ):
            return _make(
                self._native_batch,
                self._native_owners,
                self._native_recipe,
                self._native_domain,
            )
        return super()._additive(other, subtract)

    def _can_distribute(self):
        """Preserve the public parameter snapshot when scaling a product."""
        return "_native_factor" not in vars(self)

    def __neg__(self):
        """
        Negate compiled terms while retaining legacy display and
        simplification.
        """
        recipe = self._native_recipe
        if recipe[0] == "binary" and recipe[3].get("case") == FCase.NEGVAR:
            variable = recipe[2]
            if padded_selection(variable) is not None:
                return variable.copy()
            return variable
        result = F(one=P._negative_unit(), two=self, mul=True)
        if (
            isinstance(result, NativeRows)
            and result._native_recipe[0] != "packed"
            and self._can_distribute()
        ):
            result._native_recipe = ("negate", capture(self))
        return result

    def _scale_by(self, parameter):
        """
        Scale in Rust while replaying Python's distributed display on demand.
        """
        result = F(one=parameter, two=self, mul=True)
        # After operand access, legacy scaling retains the product as a unit.
        if (
            isinstance(result, NativeRows)
            and result._native_recipe[0] != "packed"
            and self._can_distribute()
        ):
            result._native_recipe = (
                "scale",
                capture(self),
                _parameter_snapshot(parameter),
            )
        return result

    def __getstate__(self):
        """
        Serialize immutable data and owner references, never native handles.
        """
        if self.__dict__.get("_native_rows"):
            self._materialize()
        state = self.__dict__.copy()
        state.pop("_native_dependents", None)
        state.pop("_legacy_pending", None)
        state.pop("_native_row_selector", None)
        state["_native_batch"] = self._native_batch.export()
        return state

    def __setstate__(self, state):
        """Restore rows against the deserialized shared Python owner graph."""
        state["_native_batch"] = _native().AffineRows(state["_native_batch"])
        self.__dict__.update(state)
        self._register_selection()


def constant(parameter):
    """Capture a numerical constant as one affine row with no dependencies."""
    batch, owners, source, _ = _operand(parameter)
    return _make(batch, owners, ("packed", str(source)), _layout(source))


def maximum_cost(function):
    """Capture a solver row directly from the ordered declaration."""
    source = _operand(function)
    if source is not None:
        batch, owners, declared, _ = source
        try:
            cost = batch.objective_cost(True)
        except OverflowError:
            pass  # A negated i128 minimum requires arbitrary precision.
        else:
            recipe = ("negate", declared)
            return _make(cost, owners, recipe, declared)
    # A regular parameter literal becomes -1.0. That rounds wide integer
    # occurrences before Rust gets a chance to combine repeated columns.
    return F(one=P._negative_unit(), two=function, mul=True)


def initialize_objective(objective, function):
    """
    Capture a scalar objective and defer Python's scalar-row selection.

    Ordinary O sometimes selects function[0] for numeric display. Keep that
    choice lazy and local to the objective so other uses of the original
    expression retain their collection syntax and registration metadata.
    """
    objective.function = _make(
        function._native_batch,
        function._native_owners,
        ("objective", capture(function)),
        function._native_domain,
    )
    if "_native_selection_root" in function.__dict__:
        objective.function._native_selection_root = (
            function._native_selection_root
        )
    # If O retains a named collection, its labels belong to that collection.
    for name in ("pname", "category"):
        del objective.function.__dict__[name]
    objective._native_batch = function._native_batch
    objective._native_owners = function._native_owners
    objective.constant = function._native_batch.offset(0)
    objective._, objective.X = objective.function, {}
    objective.n, objective.pname = None, None


def objective_links(objective, remove=False):
    """
    Register by owner; update only metadata that has already been created.
    """
    for slot, owner in enumerate(objective._native_owners):
        links = owner.__dict__.setdefault("objective_links", [])
        links[:] = [(item, n) for item, n in links if item is not objective]
        if not remove:
            links.append((objective, slot))
        _update_member_links(owner, objective, slot, remove)


def _update_member_links(owner, objective, slot, remove):
    """Refresh existing metadata without creating untouched member states."""
    for member_id, state in owner.states.items():
        state["min_by"][:] = [
            item for item in state["min_by"] if item is not objective
        ]
        if not remove and objective._native_batch.contains(slot, member_id):
            state["min_by"].append(objective)


def member_objectives(owner, member_id):
    """Initialize a newly requested member's active objective registrations."""
    return [
        objective
        for objective, slot in owner.__dict__.get("objective_links", ())
        if objective._native_batch.contains(slot, member_id)
    ]
