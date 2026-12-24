"""Stable decision coordinates and declared costs for deterministic results."""

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from .. import _native
from .._native import fingerprint_labels
from ..indexing.label_runs import LabelCapture
from ..indexing.ordered import OrderedAtoms
from ..sets.index import I

_LABEL_LIMIT = 16_384


def _atom(member):
    """Use declared names and parent positions, independent of LaTeX."""
    if isinstance(member, (list, tuple)):
        return tuple(_atom(x) for x in member)
    if isinstance(member, I):
        return member.name, tuple(
            (a.name, i) for a, i in zip(member.parent, member.pos)
        )
    return type(member).__name__, member.name


def _ordered(atoms):
    """Encode lazy ordered axes without creating their individual members."""
    for family in atoms.families:
        edits = {}
        for n, member in family.cache.items():
            default = f"{family.name}[{family.start + n}]"
            if (
                member.name != default
                or member.pos != [n]
                or member.parent != [family.root]
            ):
                edits[n] = _atom(member)
        yield (
            family.root.name,
            family.name,
            family.start,
            family.size,
            sorted(edits.items()),
        )


def _axis(axis):
    """Preserve every component when registration concatenates domains."""
    if isinstance(axis, set):
        return sorted((_axis(item) for item in axis), key=repr)
    if isinstance(axis, (list, tuple)):
        return tuple(_axis(item) for item in axis)
    return axis.name


def _line(item):
    """Keep the exact delimiters of the version two coordinate stream."""
    return b"\n" + json.dumps(item, allow_nan=False).encode()


def _label(member, labels):
    """Reuse a label by identity only while its program owns the member."""
    identity = id(member)
    if identity not in labels:
        # Bound temporary storage even when a sparse domain has unique labels.
        if len(labels) >= _LABEL_LIMIT:
            labels.clear()
        labels[identity] = _line(_atom(member))
    return labels[identity]


def _explicit(atoms, labels):
    """Keep explicit label order, even for ordered runs in a mixed axis."""
    cursor = 0
    for start, stop, family, first in labels.runs(atoms):
        for token in range(cursor, start):
            yield _label(atoms[token], labels.literals)
        name = json.dumps(family.name)[1:-1]
        parent = json.dumps(family.root.name, allow_nan=False)
        for token in range(start, stop, 4096):
            pos = first + token - start
            yield fingerprint_labels(
                name, parent, family.start + pos, pos, min(4096, stop - token)
            )
        cursor = stop
    for token in range(cursor, len(atoms)):
        yield _label(atoms[token], labels.literals)


def _coordinates(root, labels):
    """Share encoded labels and stream sparse positions in batches."""
    positions = root._symbol_storage.owner.positions
    atoms = positions.owner.atoms
    yield _line((root.name, _axis(root.index), len(positions)))
    if isinstance(atoms, OrderedAtoms):
        yield _line(("ordered", list(_ordered(atoms))))
    else:
        yield _line("labels")
        yield from _explicit(atoms, labels)
    axes = positions.handle.cartesian_axes()
    if axes is None:
        yield _line("sparse")
        batch = 1024
        for start in range(0, len(positions), batch):
            yield positions.handle.key_bytes(
                start, min(start + batch, len(positions))
            )
    else:
        yield _line(("product", axes))


def _coordinate_hash(program):
    """Include the column ranges of families extended after registration."""
    digest = sha256(b"gana-coordinate-order-v2\n")
    # Keep the cache local. Axis names and parent positions can change.
    labels = LabelCapture()
    for root, start, stop in program.variables.records():
        digest.update(json.dumps((root.name, start, stop)).encode())
        if start == 0:
            for item in _coordinates(root, labels):
                digest.update(item)
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class ResultIdentity:
    """Carry only immutable declarations across the isolated solver process."""

    coordinates: str
    sense: Literal["min", "max"]
    vector: tuple | None

    @classmethod
    def capture(cls, program):
        """Snapshot the shape, sense and ordered columns of this model."""
        objective = program.active_objective
        if objective is None:
            return cls(_coordinate_hash(program), "min", None)
        return cls(
            _coordinate_hash(program), objective.sense, objective.vector
        )

    def declared(self, value):
        """Translate a raw solver cost to the value written in version two."""
        if self.vector is not None:
            return list(self.vector)
        return _native.orient_value(value, self.sense == "max")

    def solver_value(self, record):
        """Verify ordered identities and shape before touching any history."""
        if record["coordinate_fingerprint"] != self.coordinates:
            message = "Solution decision coordinates do not match the program"
            raise ValueError(message)
        if record["objective_sense"] != self.sense:
            message = "Solution objective sense does not match the program"
            raise ValueError(message)
        value = record["objective_value"]
        if self.vector is None and not isinstance(value, list):
            return _native.orient_value(value, self.sense == "max")
        if self.vector is not None and value == list(self.vector):
            return 0
        message = (
            "Solution objective shape or vector does not match the program"
        )
        raise ValueError(message)
