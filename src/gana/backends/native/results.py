"""Bulk solution histories and lightweight output records for native owners."""

from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..._native import scatter_solution
from ...indexing.label_runs import LabelCapture
from ...indexing.ordered import OrderedAtoms
from ...sets.function import F
from ...sets.index import I
from ...sets.variable import V
from ...storage.symbols import SymbolRegistry

if TYPE_CHECKING:
    from ...block.result_identity import ResultIdentity
    from ...block.solution_file import SavedFingerprint


@dataclass(frozen=True, slots=True)
class DirectValues:
    """Keep solver IDs and primal values separate until validation."""

    columns: memoryview
    values: list[float | int]

    def __iter__(self):
        """Support callers that consume individual column-value pairs."""
        return zip(self.columns, self.values, strict=True)


@dataclass(frozen=True)
class SolutionColumns:
    """Keep just the expected solver names and the solved model identity."""

    prefixes: bytes
    fingerprint: "str | SavedFingerprint"
    identity: "ResultIdentity | None" = None

    @property
    def referenced(self):
        """Omitted decisions have no solver value."""
        return (n for n, prefix in enumerate(self.prefixes) if prefix)

    def scatter(self, pairs):
        """Validate solver IDs and restore declaration order before import."""
        if isinstance(pairs, DirectValues):
            return scatter_solution(self.prefixes, pairs.columns, pairs.values)
        size = len(self.prefixes)
        values: list[float | None] = [None] * size
        remaining = size - self.prefixes.count(0)
        for n, value in pairs:
            if (
                not 0 <= n < size
                or not self.prefixes[n]
                or values[n] is not None
                or type(value) not in (float, int)
            ):
                message = f"Invalid solution entry for column {n}"
                raise ValueError(message)
            values[n] = value
            remaining -= 1
        if remaining:
            message = "Solution length does not match exported columns"
            raise ValueError(message)
        return values

    def normalize(self, values):
        """Validate the solver's named result before changing any history."""
        if len(values) != len(self.prefixes) - self.prefixes.count(0):
            message = "Solution length does not match exported columns"
            raise ValueError(message)
        try:
            return [
                values[chr(prefix) + str(n)] if prefix else None
                for n, prefix in enumerate(self.prefixes)
            ]
        except KeyError as error:
            message = f"Missing exported column {error.args[0]}"
            raise ValueError(message) from error


def load(program, snapshot, values, objective):
    """
    Validate first, then share one immutable value snapshot across owners.
    """
    program._require_numerical_formulation("native solution import")
    solution = snapshot.normalize(values)
    if any(type(solution[n]) not in (int, float) for n in snapshot.referenced):
        return None
    return store(program, solution, objective)


@dataclass(slots=True)
class _History:
    """Only expose solves made while this expression was registered."""

    vectors: dict
    start: int
    prior: dict
    registrations: int = 1

    def items(self):
        yield from self.prior.items()
        for number, vector in self.vectors.items():
            if number >= self.start:
                yield number, vector


def attach_history(program, constraint):
    """Aliases share a single interval of successful solves."""
    state = vars(constraint.function)
    old = state.get("_native_solution_values")
    vectors = program._row_vectors
    if isinstance(old, _History) and old.vectors is vectors:
        old.registrations += 1
    else:
        if (
            isinstance(old, dict)
            and len(program.solutions) < program.n_solutions
        ):
            # A detached constraint can outlive the window and be registered
            # again. Its cached rows and deferred vectors must agree.
            expired = old.keys() - program.solutions.keys()
            if expired:
                discard_rows([constraint.function], expired)
        prior = {} if old is None else dict(old.items())
        state["_native_solution_values"] = _History(
            vectors, program.n_solutions, prior
        )


def detach_history(constraint):
    """A retired expression keeps its results but sees no later solves."""
    state = vars(constraint.function)
    history = state.get("_native_solution_values")
    if isinstance(history, _History):
        history.registrations -= 1
        if not history.registrations:
            state["_native_solution_values"] = dict(history.items())


def discard(values, expired):
    """An owner may have been introduced after some of these solves."""
    if values:
        for number in expired:
            values.pop(number, None)


def discard_variables(roots, expired):
    """Unobserved members will read the shortened vector history on demand."""
    for root in roots:
        owner = root._symbol_storage.owner
        discard(vars(owner).get("solution_values"), expired)
        for state in owner.states.values():
            for key in ("X", "evaluation", "eval_funcs"):
                discard(state.get(key), expired)


def discard_rows(pending, expired):
    """Visit only materialized rows, including operands shared by aliases."""
    seen = set()
    while pending:
        expression = pending.pop()
        if not isinstance(expression, F) or id(expression) in seen:
            continue
        seen.add(id(expression))
        state = vars(expression)
        discard(state.get("_evaluated_rows"), expired)
        discard(state.get("X"), expired)
        history = state.get("_native_solution_values")
        # Live vectors are shared with the program. A previously detached
        # expression also carries its own copy of earlier results.
        discard(
            history.prior if isinstance(history, _History) else history,
            expired,
        )
        pending.extend(state.get("_native_rows", {}).values())
        pending.extend(state.get("_native_recipe", ())[1:])
        pending.extend(state.get(k) for k in ("_legacy_cache", "one", "two"))
        rows = state.get("_")
        if isinstance(rows, (list, tuple)):
            pending.extend(rows)


def store(program, solution, objective):
    """Share a validated vector across variable and constraint histories."""
    number = program.n_solutions
    captured = tuple(solution)
    if "X" in vars(program):
        program.X[number] = solution
    else:
        program._saved_vectors[number] = captured
    owners = {
        id(root._symbol_storage.owner): root._symbol_storage.owner
        for root, _, _ in program.variables.records()
    }
    for owner in owners.values():
        _store_owner(owner, number, captured)
    program._row_vectors[number] = captured
    program._record_objective(objective)
    return captured


def _store_owner(owner, number, values):
    """
    Keep existing X dictionaries live while leaving unseen members unborn.
    """
    owner.__dict__.setdefault("solution_values", {})[number] = values
    for position, state in owner.states.items():
        state["X"][number] = values[owner.positions.handle.number(position)]


def member_history(owner, position):
    """
    Detach a scalar dictionary lazily, omitting solves before its declaration.
    """
    column = owner.positions.handle.number(position)
    return {
        number: values[column]
        for number, values in owner.__dict__.get("solution_values", {}).items()
        if column < len(values)
    }


@dataclass(frozen=True, slots=True)
class _Label:
    """Keep display text and parent positions independent of the live model."""

    ltx: str
    name: str
    parents: tuple | None


def _label(atom):
    """Freeze one distinct coordinate, including grouped and symbolic axes."""
    if isinstance(atom, (list, tuple)):
        return tuple(_label(item) for item in atom)
    parents = None
    if isinstance(atom, I):
        parents = tuple((p.name, n) for p, n in zip(atom.parent, atom.pos))
    return _Label(atom.ltx, atom.name, parents)


class _OrderedLabels:
    """Describe an ordered axis without creating its unobserved members."""

    def __init__(self, atoms):
        """Save family defaults and any edits to existing indices."""
        self.ends = tuple(atoms.ends)
        self.defaults = []
        self.edits = {}
        for family in atoms.families:
            root = family.root
            offset = atoms.offsets[family]
            self.defaults.append(
                (offset, family.name, family.start, root.name, root.ltx)
            )
            for position, member in family.cache.items():
                if not self._standard(family, position, member):
                    self.edits[offset + position] = _label(member)

    @staticmethod
    def _standard(family, position, member):
        """Recognize the defaults used by I._ordered_member."""
        return (
            member.ordered
            and member.parent == [family.root]
            and member.pos == [position]
            and member.name == f"{family.name}[{family.start + position}]"
        )

    def __getitem__(self, token):
        """Render just the requested ordered coordinate."""
        if token in self.edits:
            return self.edits[token]
        return _ordered_label(
            self.defaults[bisect_right(self.ends, token)], token
        )


def _ordered_label(default, token):
    """Reconstruct the same member text for compact and mixed domains."""
    offset, name, start, parent, latex = default
    pos = token - offset
    return _Label(
        "{" + I._ordered_ltx(latex, pos) + "}",
        f"{name}[{start + pos}]",
        ((parent, pos),),
    )


def _literal(atom, shared):
    """Share a frozen label without comparing symbolic keys."""
    if shared is None:
        return _label(atom)
    key = id(atom)
    if key not in shared:
        shared[key] = _label(atom)
    return shared[key]


def _labels(atoms, shared):
    """Freeze long runs as defaults and keep exceptions explicit."""
    if isinstance(atoms, OrderedAtoms):
        return _OrderedLabels(atoms)
    runs = list(shared.runs(atoms))
    if not runs:
        return tuple(_literal(atom, shared.literals) for atom in atoms)
    return _MixedLabels(atoms, shared.literals, runs)


class _MixedLabels:
    """Use token offsets to recover the original position of each run."""

    def __init__(self, atoms, shared, runs):
        """Retain frozen display text and positions only."""
        self.ends = []
        self.parts: list[tuple | list] = []
        cursor = 0
        for start, stop, family, first in runs:
            self._literals(atoms, shared, cursor, start)
            root = family.root
            self.ends.append(stop)
            self.parts.append(
                (start - first, family.name, family.start, root.name, root.ltx)
            )
            cursor = stop
        self._literals(atoms, shared, cursor, len(atoms))

    def _literals(self, atoms, shared, start, stop):
        """Keep the original order of grouped labels and edited positions."""
        if start < stop:
            self.ends.append(stop)
            self.parts.append(
                [_literal(atoms[i], shared) for i in range(start, stop)]
            )

    def __getitem__(self, token):
        """Recover a single label independent of later membership edits."""
        slot = bisect_right(self.ends, token)
        part = self.parts[slot]
        if isinstance(part, list):
            start = self.ends[slot - 1] if slot else 0
            return part[token - start]
        return _ordered_label(part, token)


class _SolutionColumn:
    """Apply the public variable formatters to detached solve-time labels."""

    def __init__(self, ltx, index):
        """Keep normalization of grouped coordinates local to this row."""
        self.ltx, self.index = ltx, index

    @property
    def index_ltx(self):
        """Reuse the public index formatter without constructing a V object."""
        descriptor = V.__dict__["index_ltx"]
        return descriptor.fget(self)

    def metadata(self):
        """Return the original formula, tick label and plotting coordinates."""
        latex = V.__dict__["latex"](self)
        index = {
            atom.name: dict(atom.parents)
            for atom in self.index
            if isinstance(atom, _Label) and atom.parents is not None
        }
        return latex, f"${self.index_ltx}$", index


@dataclass(frozen=True)
class _Product:
    """Read serialized product coordinates without expanding their rows."""

    axes: list

    def __getitem__(self, position):
        """Recover axis tokens in the original Cartesian order."""
        tokens = []
        for axis in reversed(self.axes):
            position, offset = divmod(position, len(axis))
            tokens.append(axis[offset])
        return reversed(tokens)


class _Coordinates:
    """Keep a fixed native selection until a solution is copied or saved."""

    def __init__(self, handle):
        """Capture membership before the declaration can grow."""
        self.handle = handle.freeze()

    def __getitem__(self, position):
        """Decode a single coordinate without touching the model."""
        return self.handle.key(position)

    def __reduce__(self):
        """Store product axes, or explicit keys for irregular domains."""
        axes = self.handle.cartesian_axes()
        if axes is not None:
            return _Product, (axes,)
        keys = tuple(self[n] for n in range(len(self.handle)))
        return tuple, (keys,)


class SolutionFamily:
    """A fixed view of one variable family and its shared solved vector."""

    def __init__(self, owner, number, values, shared):
        """Freeze coordinate membership and labels without retaining a Prg."""
        self.keys = _Coordinates(owner.positions.handle)
        self.size = len(owner.positions)
        self.labels = _labels(owner.positions.owner.atoms, shared)
        self.values = values
        self.starts: list[int] = []
        self.columns: list[range] = []
        self.symbols: list[str] = []
        self.edits = {}
        self.overrides = {}
        for pos, state in owner.states.items():
            symbol = owner.template(pos)["args"]["ltx"]
            index = state["index"]
            if state["_ltx"] != symbol or index != owner.positions.key(pos):
                # Preserve the original iteration order of grouped indices.
                labels = index if isinstance(index, set) else _label(index)
                column = _SolutionColumn(state["_ltx"], labels)
                self.edits[pos] = column.metadata()
            # Explicit Solution.update calls can follow user edits to X.
            value = state["X"][number] if state["X"] else None
            if value is not values[owner.positions.handle.number(pos)]:
                self.overrides[pos] = value

    def append(self, start, columns, symbol):
        """Keep interleaved growth in the original registration order."""
        self.starts.append(start)
        self.columns.append(columns)
        self.symbols.append(symbol)

    def numbers(self):
        """Read only this family's numerical values in local order."""
        result = [self.values[n] for span in self.columns for n in span]
        for pos, value in self.overrides.items():
            result[pos] = value
        return result

    def row(self, position):
        """Resolve a single member without constructing any symbolic state."""
        pos = range(self.size)[position]
        span = bisect_right(self.starts, pos) - 1
        n = self.columns[span][pos - self.starts[span]]
        if pos in self.edits:
            latex, tick, coordinates = self.edits[pos]
        else:
            index = tuple(self.labels[token] for token in self.keys[pos])
            column = _SolutionColumn(self.symbols[span], index)
            latex, tick, coordinates = column.metadata()
        return {
            "latex": latex,
            "index_latex": tick,
            "positions": pos,
            "n": n,
            "values": self.overrides.get(pos, self.values[n]),
            "index": coordinates,
        }


def solution_families(registry, number):
    """Capture native histories only when all members share bulk storage."""
    if not isinstance(registry, SymbolRegistry):
        return {}
    families = {}
    # Owners retain their atoms throughout capture. Never persist object IDs.
    layout = registry.records()
    shared = LabelCapture(share=len(layout) > 1)
    previous = 0
    for root, start, end in layout:
        storage = root.__dict__.get("_symbol_storage")
        if storage is None:
            return {}
        owner = storage.owner
        values = owner.__dict__.get("solution_values", {}).get(number)
        if values is None or len(values) < end:
            return {}
        if root.name not in families:
            families[root.name] = SolutionFamily(owner, number, values, shared)
        families[root.name].append(
            start, range(previous, end), owner.template(start)["args"]["ltx"]
        )
        previous = end
    return families
