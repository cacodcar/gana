"""Detached exports of one accepted native formulation.

The declaration matrix includes all rows. The solver projection supplies its
own selection, column labels and objective. A customized snapshot can replace
these fields without changing the revision or any earlier solution.
"""

from __future__ import annotations

from array import array as index_array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

import numpy as np

from ...storage.symbols import SymbolRegistry
from .constraints import _ordered_sets, projection
from .reuse import current

if TYPE_CHECKING:
    from ..._native import SparseRows
    from ...reduction.bounds import Bounds


def _domain_kind(state):
    """Binary takes precedence over the general-integer flag."""
    return "B" if state["bnr"] else ("I" if state["itg"] else "C")


def renumber(program):
    """Commit MPS row numbering only when export is actually requested."""
    program._require_numerical_formulation("native export")
    start = 0
    for constraint in _ordered_sets(program.constraint_sets):
        constraint._native_number_start = start
        start += len(constraint)


@dataclass(eq=False)
class ColumnLayout:
    """Keep one private copy of native costs and stable solver labels.

    The compilation clears this on every structural change. Mutable exports
    never own the stored dictionary. Compare their contents again before
    using the saved fingerprint header.
    """

    objective: dict
    domains: tuple[str, bytes, bool]
    prefixes: bytes
    header: tuple | None = None

    def matches(self, snapshot):
        """Detached exports can change both membership and solver order."""
        return (
            self.domains
            == _domain_key(
                snapshot.kinds, snapshot.nonnegative, snapshot.bounds
            )
            and self.objective == snapshot.objective
        )


def _domain_key(kinds, nonnegative, bounds):
    """Reduced bounds include every column, even unused declarations."""
    return "".join(kinds), bytes(nonnegative), bounds is not None


def _export_layout(program, projected):
    """Cache immutable labels independently of mutable export dictionaries."""
    kinds, flags, prefixes, rows, senses, costs, offset = projected.metadata()
    cache = current(program)
    bounds = vars(program).get("effective_bounds")
    if cache is not None and cache.matrix is projected.matrix:
        key = kinds, flags, bounds is not None
        saved = cache.columns
        if (
            saved is None
            or saved.domains != key
            or saved.objective != costs
            or saved.prefixes != prefixes
        ):
            cache.columns = ColumnLayout(costs, key, prefixes)
        else:
            prefixes = saved.prefixes
    return kinds, flags, prefixes, rows, senses, costs, offset, bounds


def build(program):
    """Read the solver projection once, without re-registering any inputs."""
    program._require_numerical_formulation("native export")
    projected = projection(program)
    if projected is None:
        if vars(program).get("_numerical_fallback") == "changed domain":
            message = "Rebuild from the source after changing the symbol space"
            raise ValueError(message)
        return None
    if projected.theta is not None and len(projected.theta.views()[0]):
        return None
    labels, flags, prefixes, rows, senses, costs, offset, bounds = (
        _export_layout(program, projected)
    )
    compiled = projected.matrix
    objective = program.active_objective
    selected = None if rows is None else index_array("Q", rows)
    data, indices, indptr, rhs = compiled.views()
    snapshot = ExportSnapshot(
        data,
        indices,
        indptr,
        rhs,
        range(compiled.shape[0]) if selected is None else selected[:],
        senses,
        list(labels),
        list(map(bool, flags)),
        costs.copy(),
        objective.mps() if objective is not None else "OBJ",
        offset,
        compiled,
        bounds,
    )
    signature = (
        compiled,
        (labels.encode(), flags, prefixes),
        selected,
        senses,
        costs,
        None if bounds is None else (bounds.lower, bounds.upper),
        offset,
    )
    vars(snapshot)["_committed"] = signature, projected.revision
    return snapshot


def parametric_inputs(program, prices=None):
    """Project both axes together before PPOPT can reorder or scale rows."""
    objective = program.active_objective
    if objective is None or not isinstance(program.variables, SymbolRegistry):
        return None
    projected = projection(program)
    if projected is None:
        return None
    domain = [(t.lb, t.ub) for t in program.thetas]
    try:
        lift = None if prices is None else prices.native_lift()
        buffers = projected.revision.project(
            projected.axis(True), domain, lift
        )
    except OverflowError:
        return None
    return _parametric_arrays(buffers, len(domain))


def _parametric_arrays(buffers, axes):
    """Expose detached, writable doubles with the shapes expected by PPOPT."""
    equalities = buffers.pop("equality_indices")
    values = {
        name: np.frombuffer(buf, dtype=float) for name, buf in buffers.items()
    }
    width = len(values["c"])
    height = len(values["b"])
    shapes = {
        "A": (height, width),
        "F": (height, axes),
        "H": (width, axes),
        "A_t": (len(values["b_t"]), axes),
    }
    result = {
        key: data.reshape(shapes.get(key, (-1, 1)))
        for key, data in values.items()
    }
    return dict(result, equality_indices=equalities)


def _solver_array(values, dtype):
    """Wrap one detached solver buffer, keeping wide indices exact."""
    if not hasattr(values, "solver_buffer"):
        return np.fromiter(values, dtype=dtype, count=len(values))
    buffer = values.solver_buffer(wide_indices=dtype is np.int64)
    return np.frombuffer(buffer, dtype=dtype)


def index_dtype(shape, entries):
    """Fit both dimensions and the last row pointer, including stored zeros."""
    size = max(*shape, entries)
    if size > np.iinfo(np.int64).max:
        message = "Sparse dimensions and offsets must fit signed int64"
        raise OverflowError(message)
    return np.int32 if size <= np.iinfo(np.int32).max else np.int64


def build_csr(factory, shape, data, indices, indptr):
    """Wrap fresh buffers without changing the exact compilation."""
    index = index_dtype(shape, len(data))
    return factory(
        (
            _solver_array(data, float),
            _solver_array(indices, index),
            _solver_array(indptr, index),
        ),
        shape=shape,
        dtype=float,
    )


_INDICES = frozenset(("columns", "integer", "start", "index"))


def _selection(snapshot):
    """Normalize row IDs and bounds before crossing the adapter boundary."""
    rows = snapshot.rows
    if isinstance(rows, range) and rows == range(len(snapshot.rhs)):
        rows = None
    bounds = snapshot.bounds
    if bounds is not None:
        bounds = bounds.lower, bounds.upper
        if any(len(side) != len(snapshot.kinds) for side in bounds):
            message = "Rebuild from the source after changing the symbol space"
            raise ValueError(message)
    return rows, bounds


def _revision(snapshot):
    """A customized export remains independent of the program's model."""
    rows, bounds = _selection(snapshot)
    senses = snapshot.senses
    if not isinstance(senses, str):
        senses = "".join(senses)
    domains = (
        "".join(snapshot.kinds).encode(),
        bytes(snapshot.nonnegative),
        snapshot.prefixes,
    )
    signature = (
        snapshot.compiled,
        domains,
        rows,
        senses,
        snapshot.objective,
        bounds,
        snapshot.constant,
    )
    previous = vars(snapshot).get("_committed")
    if previous is not None and previous[0] == signature:
        return previous[1]
    return snapshot.compiled.formulation(
        domains,
        rows,
        senses.encode(),
        snapshot.objective,
        bounds,
        snapshot.constant,
    )


def solver_arrays(snapshot, *, retain=False):
    """Use one native permutation for costs, domains and matrix columns."""
    revision = _revision(snapshot)
    buffers = revision.buffers()
    constant = buffers.pop("offset")
    data = {
        name: np.frombuffer(buf, dtype=np.int32 if name in _INDICES else float)
        for name, buf in buffers.items()
    }
    data["offset"] = np.asarray(constant, dtype=float)
    data["prefixes"] = np.frombuffer(snapshot.prefixes, dtype=np.uint8)
    return data, revision if retain else None


def _array(values, dtype):
    """Pack a native sequence without first materializing a Python list."""
    if isinstance(values, range):
        return np.arange(values.start, values.stop, values.step, dtype=dtype)
    return np.asarray(values, dtype=dtype)


def costs(snapshot, selected=None):
    """Include zeros for removed terms in the current solver order."""
    if selected is None:
        if snapshot.packed():
            buffers = snapshot.compiled.solver_costs(
                "".join(snapshot.kinds).encode(),
                snapshot.prefixes,
                snapshot.objective,
            )
            return np.frombuffer(buffers["cost"], dtype=float)
        selected = snapshot.selected
    if isinstance(selected, range) and selected == range(len(snapshot.kinds)):
        cost = np.zeros(len(selected))
        terms = snapshot.objective
        if terms:
            cost[np.fromiter(terms, dtype=np.intp)] = np.fromiter(
                terms.values(), dtype=float
            )
        return cost
    return np.fromiter(
        (snapshot.objective.get(i, 0) for i in selected), dtype=float
    )


def arrays(snapshot):
    """Pack the LP and original decision IDs in the same column order."""
    if snapshot.packed():
        return solver_arrays(snapshot)[0]
    selected = snapshot.selected
    matrix = snapshot.sparse_matrix(
        selected, import_module("scipy.sparse").csr_matrix
    )
    lower, upper = snapshot._endpoints(selected)
    rhs = snapshot.solver_rhs()
    senses = snapshot.senses
    if not isinstance(senses, str):
        senses = "".join(senses)
    equal = np.frombuffer(senses.encode(), dtype="u1") == ord("=")
    cost = costs(snapshot, selected)
    kinds = np.frombuffer("".join(snapshot.kinds).encode(), dtype="u1")
    if not isinstance(selected, range):
        kinds = kinds[selected]
    integer = (kinds != ord("C")).astype(np.int32)
    return {
        "cost": cost,
        "offset": np.asarray(snapshot.constant, dtype=float),
        "lower": np.asarray(lower, dtype=float),
        "upper": np.asarray(upper, dtype=float),
        "row_lower": np.where(equal, rhs, -np.inf),
        "row_upper": rhs,
        "start": matrix.indptr,
        "index": matrix.indices,
        "value": matrix.data,
        "integer": integer,
        "columns": _array(selected, np.int32),
        "prefixes": np.frombuffer(snapshot.prefixes, dtype=np.uint8),
    }


def _prefix(kind):
    """Binary and other columns have separate solver name prefixes."""
    return "X" if kind == "B" else "V"


@dataclass
class ExportSnapshot:
    """Immutable coefficients and ordered domain arrays for one export."""

    data: Sequence
    indices: Sequence[int]
    indptr: Sequence[int]
    rhs: Sequence
    rows: Sequence[int]
    senses: Sequence[str]
    kinds: list[str]
    nonnegative: list[bool]
    objective: dict
    objective_name: str
    constant: int | float
    compiled: SparseRows | None = None
    bounds: Bounds | None = None

    def packed(self):
        """A detached replacement of any view overrides the compilation."""
        return self.compiled is not None and self.compiled.owns_views(
            (self.data, self.indices, self.indptr, self.rhs)
        )

    @property
    def prefixes(self) -> bytes:
        """Share labels only when indices and column metadata still match."""
        previous = vars(self).get("_committed")
        if previous is not None and self.packed():
            key, _ = previous
            labels, flags, prefixes = key[1]
            if (
                self.compiled is key[0]
                and labels == "".join(self.kinds).encode()
                and flags == bytes(self.nonnegative)
                and self.objective == key[4]
                and (self.bounds is None) == (key[5] is None)
            ):
                return prefixes
        return self._prefixes()

    def _prefixes(self) -> bytes:
        """Keep one V or X per exported column and zero for omissions."""
        if self.bounds is None and self.compiled is not None and self.packed():
            return self.compiled.export_prefixes(
                "".join(self.kinds).encode(), list(self.objective)
            )
        used = bytearray(len(self.kinds))
        if self.bounds is None:
            for n in self.indices:
                used[n] = 1
            for n in self.objective:
                used[n] = 1
        for n, kind in enumerate(self.kinds):
            if self.bounds is not None or used[n]:
                used[n] = ord(_prefix(kind))
        return bytes(used)

    @property
    def referenced(self):
        """Iterate the used decision IDs without building an integer set."""
        return (n for n, prefix in enumerate(self.prefixes) if prefix)

    @property
    def ordered(self):
        """Place general integers last while retaining original global IDs."""
        regular = [n for n, kind in enumerate(self.kinds) if kind != "I"]
        return regular + [
            n for n, kind in enumerate(self.kinds) if kind == "I"
        ]

    @property
    def selected(self):
        """Keep the historical omission of completely unused declarations."""
        included = self.prefixes
        previous = vars(self).get("_committed")
        if previous is not None and self.packed():
            key, revision = previous
            labels, _, prefixes = key[1]
            if included == prefixes and "".join(self.kinds).encode() == labels:
                ids = revision.selected()
                return range(len(labels)) if ids is None else ids
        return self._custom_selection(included)

    def _custom_selection(self, included):
        """Order columns of a customized export with detached metadata."""
        # A trailing block of general integers is already in MPS order.
        if "I" not in self.kinds or self.kinds.index("I") + self.kinds.count(
            "I"
        ) == len(self.kinds):
            if 0 not in included:
                return range(len(self.kinds))
            return list(self.referenced)
        return [n for n in self.ordered if included[n]]

    def column_name(self, number):
        """Keep binary Xn and continuous/general-integer Vn identifiers."""
        return _prefix(self.kinds[number]) + str(number)

    def normalize(self, values):
        """
        Validate named or legacy positional values before any history changes.
        """
        if not isinstance(values, Mapping):
            columns = (
                self.ordered
                if len(values) == len(self.kinds)
                else self.selected
            )
            if len(values) != len(columns):
                message = "Solution length does not match exported columns"
                raise ValueError(message)
            result = [None] * len(self.kinds)
            for column, value in zip(columns, values):
                result[column] = value
            return result
        return self._named_values(values)

    def _named_values(self, values):
        """Avoid retaining a second copy of every name during import."""
        result = []
        matched = 0
        missing = set()
        for n, prefix in enumerate(self.prefixes):
            name = self.column_name(n)
            if name in values:
                matched += 1
            elif prefix:
                missing.add(name)
            result.append(values.get(name))
        if missing or matched != len(values):
            unknown = set(values).difference(
                self.column_name(n) for n in range(len(self.kinds))
            )
            message = (
                f"Invalid solution columns: unknown={unknown}, "
                f"missing={missing}"
            )
            raise ValueError(message)
        return result

    def _columns(self):
        """
        Transpose exact coefficients for column-oriented MPS text in O(nnz).
        """
        if self.compiled is not None and self.packed():
            if "_committed" in vars(self):
                return _revision(self).columns()
            return self.compiled.columns(self.rows)
        columns: list[list[tuple[int, int | float]]] = [[] for _ in self.kinds]
        for row in self.rows:
            for position in range(self.indptr[row], self.indptr[row + 1]):
                columns[self.indices[position]].append(
                    (row, self.data[position]),
                )
        return columns

    @staticmethod
    def _entry(stream, column, row, value):
        """Preserve fixed-field spacing and exact Python numeric formatting."""
        stream.write(f"    {column:<10}{row:<10}{value}\n")

    def _write_column(self, stream, number, entries):
        """
        Anchor columns with only redundant rows using a zero objective term.
        """
        name = self.column_name(number)
        for row, coefficient in entries:
            self._entry(stream, name, f"C{row}", coefficient)
        if number in self.objective or not entries:
            self._entry(
                stream,
                name,
                self.objective_name,
                self.objective.get(number, 0),
            )

    def _write_columns(self, stream, selected):
        """
        Emit the integer marker once, leaving continuous/binary columns first.
        """
        stream.write("COLUMNS\n")
        columns, marked = self._columns(), False
        for number in selected:
            if self.kinds[number] == "I" and not marked:
                stream.write(
                    "    MARK0000  'MARKER'                 'INTORG'\n",
                )
                marked = True
            self._write_column(stream, number, columns[number])
        if marked:
            stream.write("    MARK0000  'MARKER'                 'INTEND'\n")

    def _write_bounds(self, stream, selected):
        """Preserve binary, free and nonnegative continuous/integer domains."""
        stream.write("BOUNDS\n")
        for number in selected:
            if self.bounds is not None:
                self.bounds.emit(
                    stream,
                    number,
                    self.column_name(number),
                    self.kinds[number],
                    self.nonnegative[number],
                )
                continue
            if self.kinds[number] == "B":
                kind, value = "BV", ""
            elif not self.nonnegative[number]:
                kind, value = "FR", ""
            else:
                kind, value = (
                    ("LI" if self.kinds[number] == "I" else "LO"),
                    "0",
                )
            stream.write(
                f" {kind} BND1      {self.column_name(number):<10}{value}\n",
            )

    def write(self, stream, name):
        """
        Serialize native sparse data without consulting scalar bookkeeping.
        """
        stream.write(
            f"NAME          {name.upper()}\nROWS\n"
            f" N   {self.objective_name}\n",
        )
        for row, sense in zip(self.rows, self.senses):
            stream.write(f" {'E' if sense == '=' else 'L'}   C{row}\n")
        selected = self.selected
        self._write_columns(stream, selected)
        stream.write("RHS\n")
        if self.constant:
            self._entry(stream, "RHS1", self.objective_name, -self.constant)
        for row in self.rows:
            self._entry(stream, "RHS1", f"C{row}", self.rhs[row])
        self._write_bounds(stream, selected)
        stream.write("ENDATA")

    def solver_rhs(self):
        """Apply the row selection to the numerical right-hand side."""
        if isinstance(self.rows, range) and self.rows == range(len(self.rhs)):
            return _solver_array(self.rhs, float)
        return np.fromiter(
            (self.rhs[n] for n in self.rows), dtype=float, count=len(self.rows)
        )

    def sparse_matrix(self, selected, factory):
        """Slice CSR only for omitted rows or reordered columns."""
        shape = len(self.rhs), len(self.kinds)
        matrix = build_csr(
            factory, shape, self.data, self.indices, self.indptr
        )
        if len(self.rows) != shape[0]:
            matrix = matrix[self.rows]
        if not isinstance(selected, range):
            matrix = matrix[:, selected]
        return matrix

    def _endpoints(self, selected):
        """Return solver bounds in the same order as the exported columns."""
        if self.bounds is None:
            return self._declared(selected)
        lower = np.asarray(self.bounds.lower)
        upper = np.asarray(self.bounds.upper)
        if len(lower) != len(self.kinds) or len(upper) != len(lower):
            message = "Rebuild from the source after changing the symbol space"
            raise ValueError(message)
        if np.any(lower < 0):
            lower = np.where(self.nonnegative, np.maximum(0, lower), lower)
        if isinstance(selected, range):
            return lower, upper
        return lower[selected], upper[selected]

    def _declared(self, selected):
        """Generate bounds for the ordinary, unreduced variable domains."""
        kinds = np.frombuffer("".join(self.kinds).encode(), dtype="u1")
        binary = kinds == ord("B")
        positive = np.frombuffer(bytes(self.nonnegative), dtype=bool)
        if not isinstance(selected, range) or selected != range(len(kinds)):
            binary = binary[selected]
            positive = positive[selected]
        return np.where(positive | binary, 0.0, -np.inf), np.where(
            binary, 1.0, np.inf
        )

    def gurobi(self, name, model_factory, sparse_factory):
        """Build the same bulk model in process and in the isolated worker."""
        model = model_factory(name.upper())
        try:
            populate_gurobi(model, arrays(self), sparse_factory, self.rows)
        except Exception:
            model.dispose()
            raise
        return model


def populate_gurobi(model, data, sparse_factory, row_ids):
    """Interpret one Rust projection, including binary and original IDs."""
    columns = data["columns"]
    prefixes = data["prefixes"]
    selected = prefixes[columns]
    kinds = np.where(
        selected == ord("X"), "B", np.where(data["integer"], "I", "C")
    )
    variables = model.addMVar(
        len(columns),
        lb=data["lower"],
        ub=data["upper"],
        obj=data["cost"],
        vtype=kinds,
        name=np.fromiter(
            (chr(prefixes[n]) + str(n) for n in columns),
            dtype=f"U{1 + len(str(len(prefixes)))}",
            count=len(columns),
        ),
    )
    count = len(row_ids)
    if count:
        matrix = sparse_factory(
            (data["value"], data["index"], data["start"]),
            shape=(count, len(columns)),
            dtype=float,
        )
        rhs = data["row_upper"]
        model.addMConstr(
            matrix,
            variables,
            np.where(data["row_lower"] == rhs, "=", "<"),
            rhs,
            name=np.fromiter(
                (f"C{n}" for n in row_ids),
                dtype="U12",
                count=count,
            ),
        )
    model.ObjCon = float(data["offset"])
    model.update()
