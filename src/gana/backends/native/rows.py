"""Project immutable scalar rows without expanding unrelated coordinates."""

from __future__ import annotations

from itertools import islice
from operator import index
from types import MappingProxyType

from ...indexing.coordinates import Positions
from ...indexing.selection import SelectionValues, padded_selection
from ...indexing.staging import Broadcast
from ...sets.cases import Elem, FCase
from ...sets.evaluation import columns
from ...sets.function import F
from ...sets.readonly import Labels, Values, freeze
from ...sets.rows import CompiledRows, _subtotal, collect_rows
from ...sets.theta import T
from ...sets.variable import V
from .algebra import (
    _DISPLAY,
    SOLUTION_REPLAY,
    NativeRows,
    _selection_layout,
)
from .render import _CompiledFormula, _Formula, _Renderer
from .theta import bind_scalar


class _Row(F):
    """Read live registration numbers without replaying the source graph."""

    def __getattribute__(self, name):
        """Resolve numbering across shared selections."""
        if name == "n":
            state = object.__getattribute__(self, "__dict__")
            return _number(state["_row_owner"], state["pos"])
        return object.__getattribute__(self, name)

    def __reduce_ex__(self, protocol):
        """Serialize the ordinary graph, preserving aliases held by callers."""
        self.__dict__["_row_owner"]._materialize()
        return object.__reduce_ex__(self, protocol)

    @property
    def matrix(self):
        """Aggregate one scalar's columns without promoting the whole graph."""
        result = self._matrix
        if not result:
            dict.update(result, columns(list(zip(self.P, self.A))))
        return MappingProxyType(result)


class _CompiledRow(_Row, CompiledRows):
    """
    A deferred reduction row retaining CompiledRows evaluation and display.
    """


def _selector(source):
    """
    Restore a compact selector after unpickling without caching row objects.
    """
    if "_native_row_selector" not in source.__dict__:
        _, parent, key = source._native_recipe
        _, coordinates = _selection_layout(parent)
        source._native_row_selector = coordinates.product(key, last=True)[1]
    return source._native_row_selector


def _number(source, position):
    """
    Find the last registered overlapping selection in compact coordinates.
    """
    pending, seen = [(source, position)], set()
    latest, number = -1, 0
    while pending:
        node, local = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        start = node.__dict__.get("_native_number_start", -1)
        if start > latest:
            latest, number = start, start + local
        pending.extend(_selected_children(node, local))
    return number


def _selected_children(source, position):
    """Visit only selection descendants that share this particular scalar."""
    for child in source.__dict__.get("_native_dependents", {}).values():
        if child._native_recipe[0] == "select":
            local = _selector(child).last(position)
            if local is not None:
                yield child, local


def _key(operand, position):
    """Read one coordinate from compact native storage or a staging mapping."""
    storage = operand.__dict__.get("_symbol_storage") or operand.__dict__.get(
        "_native_storage",
    )
    if storage is not None:
        return storage.positions.key(position)
    if isinstance(operand._, SelectionValues):
        return operand._.selection.key(position)
    return next(islice(operand.map, position, None))


def _alignment(operand, size, other, projection=None):
    """Resolve broadcast metadata once per temporary normalization shell."""
    length = len(operand)
    stride = size // length if length else 1
    expression = isinstance(operand, F)
    if (
        not expression
        and isinstance(operand._, Broadcast)
        and isinstance(other, V)
    ):
        window = padded_selection(other)
        if window is not None:
            return lambda position: (operand[0], window.key(position))

    def read(position):
        """Keep scalar reads live while reusing the fixed broadcast layout."""
        position = (
            projection.at(position) if projection else position // stride
        )
        value = operand[position]
        if not expression:
            return value, _key(operand, position)
        window = operand.__dict__.get("_row_window")
        if window is not None:
            return value, (window.output[position],)
        return value, value.index

    return read


class _Rows(_Formula):
    """Temporary normalized metadata capable of building one real F row."""

    _row_source: NativeRows
    _row_renderer: _RowRenderer

    def _build_rows(self):
        """Capture normalized operands before restoring theta identity."""
        super()._build_rows()
        self._row_operands = self.one, self.two
        if "_row_layout" in vars(self):
            for operand in self._row_operands:
                if isinstance(operand, V) and len(operand.map) != len(operand):
                    self._row_window = padded_selection(operand)
        self._row_one = _alignment(
            self.one, len(self), self.two, self._projection
        )
        self._row_two = _alignment(self.two, len(self), self.one)

    def __getitem__(self, position):
        """
        Reuse public rows for saved nodes; build transient intermediate rows.
        """
        source = self.__dict__.get("_row_source")
        if source is not None:
            return _read(source, position, self._row_renderer)
        return self.row(position)

    def row(self, position):
        """
        Reuse the existing scalar builder and compile only its two operands.
        """
        one, one_key = self._row_one(position)
        two, two_key = self._row_two(position)
        keys = (
            *(one_key if self.one_type == Elem.F else (one_key,)),
            *(two_key if self.two_type == Elem.F else (two_key,)),
        )
        self._attach_values(position, one, two, one_key, two_key)
        if two is None:
            index = tuple(one_key) if self.one_type == Elem.F else (one_key,)
            return self._remaining_row(one, index, position)
        if "_row_template" not in self.__dict__:
            self._row_template = self._scalar_template()
        return self._new_aligned_row(
            self._row_template,
            one,
            two,
            one_key,
            two_key,
            index=keys,
            position=position,
        )

    def _attach_values(self, position, one, two, one_key, two_key):
        """A transient formatting operand may have no retained batch."""
        source = vars(self).get("_row_source")
        if source is not None:
            a, b, terms, _ = _public_terms(source, position)
            self._row_values = a, b
            self._row_terms = terms
            return
        a, b, terms = self._combine_row([(one, two)])[0]
        self._row_values = a, b
        self._row_terms = self._theta_row(one, two, one_key, two_key, terms)

    def _inherit_compiled_row(self, child, _position):
        """Attach locally compiled values without allocating sibling arrays."""
        child.A, child.B = self._row_values
        child._theta_terms = self._row_terms if self.rhs_thetas else ()
        child.rhs_thetas = self.rhs_thetas


class _RowRenderer(_Renderer):
    """Share temporary normalization shells across a slice or row iterator."""

    def binary(self, one=None, two=None, **options):
        """
        Initialize F normalization with only scalar row construction changed.
        """
        result = object.__new__(_Rows)
        F.__init__(result, one, two, **options)
        return result

    def resolve(self, source):
        """
        Associate saved native nodes with their transient normalized shell.
        """
        result = super().resolve(source)
        if isinstance(result, _CompiledFormula):
            result.__class__ = _SavedRows
        elif type(result) is _Formula and source._native_recipe[0] == "sum":
            # Variable-sum display shells lack scalar coordinates.
            # Nested algebra needs the actual projected reduction member.
            result.__class__ = _SumRows
        if isinstance(result, _Rows):
            result.one, result.two = result._row_operands
            result._row_source, result._row_renderer = source, self
        elif isinstance(result, (_SavedRows, _SumRows)):
            result._row_source, result._row_renderer = source, self
        return result


class _SavedRows(_CompiledFormula):
    """Normalize compiled views while resolving their actual rows on demand."""

    _row_source: NativeRows
    _row_renderer: _RowRenderer

    def __getitem__(self, position):
        """Follow shared selections or build just one reduction output row."""
        return _read(self._row_source, position, self._row_renderer)


class _SumRows(_Formula):
    """Retain variable-sum formatting while supplying real scalar operands."""

    _row_source: NativeRows
    _row_renderer: _RowRenderer

    def __getitem__(self, position):
        """
        Project the reduction's coordinates and terms for enclosing
        algebra.
        """
        return _read(self._row_source, position, self._row_renderer)


def _selection(source, position):
    """Map one selected occurrence to the last matching source coordinate."""
    return source._native_recipe[1], _selector(source).at(position)


def _freeze(row, source):
    """Bind the projection to its source and seal its public vectors."""
    binary = isinstance(row.parent, _Rows)
    row.parent = source
    freeze(row)
    if "_native_theta_bound" in vars(source):
        bind_scalar(row)
    if binary:
        shared = vars(source).setdefault("_native_shared", {})
        vars(row)["rhs_thetas"] = shared.setdefault(
            "rhs_thetas", row.rhs_thetas
        )
    row.__dict__["_row_owner"] = source
    row.__class__ = _CompiledRow if isinstance(row, CompiledRows) else _Row
    return row


def _read(source, position, renderer):
    """Return a cached scalar or build only the requested operand path."""
    if "_legacy_cache" in source.__dict__:
        return source._materialize()[position]
    if source._native_recipe[0] == "select":
        parent, original = _selection(source, position)
        return _read(parent, original, renderer)
    if source._native_recipe[0] == "objective":
        return _read(source._native_recipe[1], position, renderer)
    cache = source.__dict__.setdefault("_native_rows", {})
    if position not in cache:
        row = _project(source, position, renderer)
        if "_legacy_cache" in source.__dict__:
            return row
        _restore_history(source, row)
        for number, values in vars(source).get("_evaluated_rows", {}).items():
            dict.__setitem__(row.X, number, values[position])
        cache[position] = _freeze(row, source)
    if len(cache) == len(source):
        # An enclosing expression can finish a previously partial operand.
        source.__dict__.pop("_native_row_renderer", None)
    return cache[position]


def _project(source, position, renderer):
    """Resolve one expression row from algebra or retained coefficients."""
    if source._native_recipe[0] == "packed":
        return _packed_row(source, position)
    shell = renderer.resolve(source)
    if source._native_recipe[0] == "sum" and not isinstance(shell, _Rows):
        return _sum_row(source, position, shell)
    if isinstance(shell, _Rows):
        return shell.row(position)
    return source._materialize()[position]


def _packed_row(source, position):
    """Bind one retained affine row to its independent decision owners."""
    row = CompiledRows()
    _sum_terms(source, position, row)
    row.one_type, row._ = Elem.F, [row]
    row.parent, row.pos = source, position
    _, keys = source._native_domain
    key = keys.key(position) if isinstance(keys, Positions) else keys[position]
    row.index, row.name = (key,), source._packed_label()
    row.map[row.index] = row
    return row


def unpack(source):
    """Restore a packed expression on explicit collection access."""
    axes, keys = source._native_domain
    rows = [_packed_row(source, i) for i in range(len(source))]
    return collect_rows(rows, axes, tuple(keys), source._packed_label())


def unpack_sum(source, operand, over, position):
    """Restore output groups and keep the input syntax for display."""
    axes, keys = source._native_domain
    rows = []
    for n in range(len(source)):
        row = CompiledRows()
        _sum_terms(source, n, row)
        row.one_type, row._ = Elem.F, [row]
        rows.append(row)
    return _subtotal(operand, rows, axes, tuple(keys), over, position)


def _evaluation_copy(row, memo):
    """
    Clone only scalar operands so existing evaluators cannot promote rows.
    """
    if id(row) in memo:
        return memo[id(row)][1]
    kind = CompiledRows if isinstance(row, CompiledRows) else F
    copy = object.__new__(kind)
    copy.__dict__ = row.__dict__.copy()
    copy.X, copy.parent = {}, copy
    memo[id(row)] = row, copy
    for name in ("one", "two"):
        value = getattr(row, name)
        if isinstance(value, F):
            vars(copy)[name] = _evaluation_copy(value, memo)
    return copy


def _restore_history(source, row):
    """
    Evaluate one row in its original arithmetic order at each saved solve.
    """
    history = source.__dict__.get("_native_solution_values", {})
    for number, values in history.items():
        memo: dict[int, tuple[F, F]] = {}
        copied = _evaluation_copy(row, memo)
        token = SOLUTION_REPLAY.set((number, values))
        try:
            copied.solution(number)
            for original, evaluated in memo.values():
                dict.update(original.X, evaluated.X)
        finally:
            SOLUTION_REPLAY.reset(token)


def _public_terms(source, position):
    """Attach Python identities to the native row without recalculating it."""
    owners = source._native_owners
    mask = [isinstance(owner.root, T) for owner in owners]
    terms, rhs = source._native_batch.public_row(position, mask)
    coefficients, parameters, members = [], [], []
    for slot, member, value in terms:
        owner = owners[slot]
        if mask[slot]:
            parameters.append((owner.root, owner.positions.key(member), value))
        else:
            members.append((owner, member))
            coefficients.append(value)
    return coefficients, rhs, parameters, members


def _sum_terms(source, position, row):
    """Expose one reduction without touching adjacent groups."""
    row.A, row.B, row._theta_terms, members = _public_terms(source, position)
    row.variables = [owner.member(i) for owner, i in members]
    row.P = [variable.n for variable in row.variables]
    row.rhs_thetas = list({id(t): t for t, _, _ in row._theta_terms}.values())


def _sum_row(source, position, shell):
    """Build one compact reduction row; its cost scales with its own terms."""
    _, operand, over, axis = source._native_recipe
    row = F() if isinstance(operand, V) else CompiledRows()
    _sum_terms(source, position, row)
    row.parent, row.pos, row.case = source, position, FCase.SUM
    row.one_type, row._ = Elem.F, [row]
    if isinstance(operand, V):
        _, over, axis = shell.issumhow
        length = len(operand) if axis is None else len(over)
        row.issumhow = (operand[length * position], over, axis)
        row.index = tuple(v.index for v in row.variables)
        row.one, row.B = row, []
        row.give_name()
    else:
        _, coordinates = _selection_layout(source)
        row.index = (coordinates.key(position),)
        row.issumhow, row.name = shell.issumhow, shell.name
    row.map[row.index] = row
    return row


def _projection_root(source):
    """Selections and objectives project their root's scalar owner."""
    while source._native_recipe[0] in {"select", "objective"}:
        source = source._native_recipe[1]
    return source


def projection_renderer(source):
    """Reuse normalization only for a partially consumed scalar owner."""
    root = _projection_root(source)
    renderer = root.__dict__.get("_native_row_renderer")
    return _RowRenderer() if renderer is None else renderer


def retain_projection(source, renderer):
    """Keep a repeated-read plan until consumption or replay finishes.

    Unexposed expressions and first scalar reads retain no extra plan. This
    cache contains normalization metadata, not a second coefficient store;
    all public rows still belong to their single native expression owner.
    """
    root = _projection_root(source)
    if root.__dict__.get("_native_row_renderer") is renderer:
        # Completed reads and replay remove this entry at their ownership
        # boundary; a retained identical plan is still partially consumed.
        return
    count = len(root.__dict__.get("_native_rows", ()))
    if renderer.memo and 1 < count < len(root):
        root.__dict__["_native_row_renderer"] = renderer
    else:
        root.__dict__.pop("_native_row_renderer", None)


def read(source, position):
    """
    Honor Python integer/slice indexing without constructing untouched rows.
    """
    positions = range(len(source))
    if not isinstance(position, slice):
        position = positions[index(position)]
        cache = source.__dict__.get("_native_rows")
        if cache is not None and position in cache:
            return cache[position]
    renderer = projection_renderer(source)
    token = _DISPLAY.set(renderer)
    try:
        if isinstance(position, slice):
            return [_read(source, p, renderer) for p in positions[position]]
        return _read(source, position, renderer)
    finally:
        _DISPLAY.reset(token)
        retain_projection(source, renderer)


def iterate(source):
    """
    Reuse normalization during iteration without leaking context on yield.
    """
    renderer = projection_renderer(source)
    position = 0
    while position < len(source):
        token = _DISPLAY.set(renderer)
        try:
            row = _read(source, position, renderer)
        finally:
            _DISPLAY.reset(token)
            retain_projection(source, renderer)
        yield row
        position += 1


def _adopt(row, replacement):
    """Retain exposed scalar identity, result history and immutable arrays."""
    saved = vars(row)
    # Keep aliases and any labels or scratch metadata assigned since the
    # projection. Only the compatibility constructor's new fields are needed.
    saved.pop("_row_owner")
    for name, value in vars(replacement).items():
        saved.setdefault(name, row if value is replacement else value)
    object.__setattr__(row, "__class__", type(replacement))


def adopt(source):
    """Preserve projected aliases when a full collection is requested."""
    vars(source).pop("_native_row_renderer", None)
    legacy = source._legacy_cache
    members = list(legacy._)
    coefficients, columns = list(legacy.A), list(legacy.P)
    replacements = {}
    for position, row in vars(source).pop("_native_rows", {}).items():
        replacement = members[position]
        replacements[id(replacement)] = row
        _adopt(row, replacement)
        members[position] = row
        coefficients[position], columns[position] = row.A, row.P
    mapping = {
        key: replacements.get(id(value), value)
        for key, value in legacy.map.items()
    }
    vars(legacy).update(
        _=Values(members),
        map=Labels(mapping),
        A=Values(coefficients),
        P=Values(columns),
    )
    for name, shared in vars(source).pop("_native_shared", {}).items():
        vars(legacy)[name] = shared
        for row in legacy:
            vars(row)[name] = shared
