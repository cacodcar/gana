"""Transient solver snapshots over native CSR batches and owner metadata.

Snapshots are rebuilt for each public operation. They contain no scalar V/F/C
objects and never become a program-wide cache. Unsupported or exposed legacy
rows continue through the existing adapters.
"""

from __future__ import annotations

from array import array as index_array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import repeat
from typing import TYPE_CHECKING

import numpy as np

from ...storage.symbols import SymbolRegistry
from .constraints import _negative_variable, _ordered_sets, compile_program
from .theta import has_thetas

if TYPE_CHECKING:
    from ..._native import SparseRows
    from ...reduction.bounds import Bounds


def _domain_spans(registry):
    """Yield captured domain metadata and its run length in column order."""
    previous = 0
    for (root, start), end in zip(registry.spans, registry.ends):
        owner = root.__dict__["_symbol_storage"].owner
        count = end - previous
        previous = end
        if not owner.states and len(owner.templates) == 1:
            yield owner.templates[0]["args"], count
            continue
        for position in range(start, start + count):
            state = owner.states.get(position)
            if state is None:
                state = owner.template(position)["args"]
            yield state, 1


def _supported(program):
    """Require native columns and an objective with known column identities."""
    # Parametric programs use the established solver adapters. Projecting A
    # alone here would silently discard their independent RHS theta matrix.
    if any(
        "_native_owners" in item.function.__dict__
        and has_thetas(item.function)
        for item in program.constraint_sets
    ):
        return False
    if not isinstance(program.variables, SymbolRegistry):
        return False
    if any(
        "_symbol_storage" not in root.__dict__
        for root, _ in program.variables.spans
    ):
        return False
    return _supported_objective(program.active_objective, program.variables)


def _supported_objective(objective, variables):
    """A single registered variable already identifies its cost column."""
    if objective is None:
        return True
    if "_native_owners" in objective.__dict__:
        return objective.function._is_lazy()
    member = objective.function
    return (
        "_member_owner" in vars(member)
        and len(objective.variables) == 1
        and objective.variables[0] is member
        and 0 <= member.n < len(variables)
        and variables[member.n] is member
    )


def _domains(registry):
    """Honor captured growth metadata and any explicit scalar domain edits."""
    kinds, nonnegative = [], []
    for state, count in _domain_spans(registry):
        kind = "B" if state["bnr"] else ("I" if state["itg"] else "C")
        if count == 1:
            kinds.append(kind)
            nonnegative.append(state["nn"])
        else:
            kinds.extend(repeat(kind, count))
            nonnegative.extend(repeat(state["nn"], count))
    return kinds, nonnegative


def _rows(program, indices, indptr, nonnegative):
    """Retain row IDs/order and omit only established redundant bound rows."""
    packed = "effective_bounds" in vars(program) and all(
        c.function._native_recipe[0] == "packed"
        for c in program.constraint_sets
    )
    if packed or not any(
        c.leq and _negative_variable(c.function)
        for c in program.constraint_sets
    ):
        labels = "".join(
            ("<" if c.leq else "=") * len(c)
            for c in _ordered_sets(program.constraint_sets)
        )
        return range(len(labels)), labels
    return _filtered_rows(program, indices, indptr, nonnegative)


def _filtered_rows(program, indices, indptr, nonnegative):
    """Filter redundant nonnegativity rows on unprocessed expressions."""
    kept, senses = index_array("Q"), []
    start = 0
    for constraint in _ordered_sets(program.constraint_sets):
        negative = constraint.leq and _negative_variable(constraint.function)
        for row in range(start, start + len(constraint)):
            begin, end = indptr[row], indptr[row + 1]
            columns = indices[begin:end]
            redundant = negative and all(
                nonnegative[column] for column in columns
            )
            if not redundant:
                kept.append(row)
                senses.append("<" if constraint.leq else "=")
        start += len(constraint)
    return kept, senses


def renumber(program):
    """Commit MPS row numbering only when export is actually requested."""
    program._require_numerical_formulation("native export")
    start = 0
    for constraint in _ordered_sets(program.constraint_sets):
        constraint._native_number_start = start
        start += len(constraint)


def build(program):
    """
    Capture one consistent sparse representation or request compatibility.
    """
    program._require_numerical_formulation("native export")
    if not _supported(program):
        return None
    compiled = compile_program(program)
    if compiled is None:
        return None
    objective = program.active_objective
    kinds, nonnegative = _domains(program.variables)
    data, indices, indptr, rhs = compiled.views()
    kept, senses = _rows(program, indices, indptr, nonnegative)
    coefficients = objective.matrix if objective is not None else {}
    return ExportSnapshot(
        data,
        indices,
        indptr,
        rhs,
        kept,
        senses,
        kinds,
        nonnegative,
        coefficients,
        objective.mps() if objective is not None else "OBJ",
        objective.constant if objective is not None else 0,
        compiled,
        program.__dict__.get("effective_bounds"),
    )


def _solver_array(values, dtype):
    """Wrap one detached solver buffer, keeping wide indices exact."""
    if dtype is not np.int64 and hasattr(values, "solver_buffer"):
        return np.frombuffer(values.solver_buffer(), dtype=dtype)
    return np.fromiter(values, dtype=dtype, count=len(values))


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

    @cached_property
    def prefixes(self) -> bytes:
        """Keep one V or X per exported column and zero for omissions."""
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
        if self.compiled is not None:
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
        size = max(*shape, len(self.data))
        index = np.int32 if size <= np.iinfo(np.int32).max else np.int64
        matrix = factory(
            (
                _solver_array(self.data, float),
                _solver_array(self.indices, index),
                _solver_array(self.indptr, index),
            ),
            shape=shape,
            dtype=float,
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
        lower = np.fromiter(
            (
                0 if self.nonnegative[n] or self.kinds[n] == "B" else -np.inf
                for n in selected
            ),
            dtype=float,
            count=len(selected),
        )
        upper = np.fromiter(
            (1 if self.kinds[n] == "B" else np.inf for n in selected),
            dtype=float,
            count=len(selected),
        )
        return lower, upper

    def _add_variables(self, model, selected):
        """Build solver columns in MPS order with domains and objective."""
        lower, upper = self._endpoints(selected)
        size = len(selected)
        return model.addMVar(
            size,
            lb=lower,
            ub=upper,
            obj=np.fromiter(
                (self.objective.get(n, 0) for n in selected),
                dtype=float,
                count=size,
            ),
            vtype=np.fromiter(
                (self.kinds[n] for n in selected), dtype="U1", count=size
            ),
            name=np.fromiter(
                (self.column_name(n) for n in selected),
                dtype=f"U{1 + len(str(len(self.kinds)))}",
                count=size,
            ),
        )

    def gurobi(self, name, model_factory, sparse_factory):
        """Build Gurobi's bulk model and release it on construction errors."""
        model = model_factory(name.upper())
        try:
            selected = self.selected
            variables = self._add_variables(model, selected)
            if self.rows:
                count = len(self.rows)
                model.addMConstr(
                    self.sparse_matrix(selected, sparse_factory),
                    variables,
                    np.fromiter(self.senses, dtype="U1", count=count),
                    self.solver_rhs(),
                    name=np.fromiter(
                        (f"C{n}" for n in self.rows),
                        dtype=f"U{1 + len(str(len(self.rhs)))}",
                        count=count,
                    ),
                )
            model.ObjCon = self.constant
            model.update()
        except Exception:
            model.dispose()
            raise
        else:
            return model
