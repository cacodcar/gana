"""Version 1 of Gana's deterministic result file."""

import json
from array import array
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import batched
from math import isfinite
from pathlib import Path
from re import fullmatch
from sys import float_info
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal, TypedDict

from gana.types import Number

from .._native import fingerprint_columns, fingerprint_terms

if TYPE_CHECKING:
    from ..backends.native.export import ExportSnapshot


class SolutionRecord(TypedDict):
    """Store the fields needed to inspect or attach a deterministic result."""

    format_version: Literal[1]
    values: dict[str, Number]
    objective_value: Number
    objective_sense: Literal["min"]
    status: Literal["optimal", "incumbent"]
    formulation_fingerprint: str


@dataclass(frozen=True)
class StoredSolution:
    """Keep export metadata alongside the shared immutable solve vector."""

    prefixes: bytes
    values: tuple
    objective: Number
    status: Literal["optimal", "incumbent"]
    fingerprint: str

    def _columns(self):
        """Emit JSON keys with V before X and V10 before V2."""
        for prefix in b"VX":
            if prefix in self.prefixes:
                for n in _suffixes(0, len(self.prefixes)):
                    if self.prefixes[n] == prefix:
                        yield chr(prefix) + str(n), self.values[n]

    def write(self, stream):
        """Stream the exact version 1 layout with bounded temporary storage."""
        encode = json.JSONEncoder(allow_nan=False).encode
        header = {
            "format_version": 1,
            "formulation_fingerprint": self.fingerprint,
            "objective_sense": "min",
            "objective_value": self.objective,
            "status": self.status,
        }
        stream.write("{\n")
        for field, value in header.items():
            stream.write(f'  "{field}": {encode(value)},\n')
        stream.write('  "values": {')
        separator = ""
        for name, value in self._columns():
            stream.write(f'{separator}\n    "{name}": {encode(value)}')
            separator = ","
        if separator:
            stream.write("\n  ")
        stream.write("}\n}")


def _suffixes(start, stop):
    """Visit decimal strings in lexical order without sorting a name list."""
    for number in range(start, min(start + 10, stop)):
        yield number
        if number and number * 10 < stop:
            yield from _suffixes(number * 10, stop)


def _solver_number(value: Number) -> str:
    """Canonicalize solver doubles, including either sign of zero."""
    return (float(value) or 0.0).hex()


def _terms(coefficients: Mapping[int, Number]) -> list[tuple[int, str]]:
    """Encode sparse terms independently of dictionary insertion order."""
    return [
        (column, _solver_number(value))
        for column, value in sorted(coefficients.items())
        if value != 0
    ]


def formulation_fingerprint(
    columns: Iterable[tuple[str, str, bool]],
    objective: Mapping[int, Number],
    constant: Number,
    rows: Iterable[tuple[str, Number, Mapping[int, Number]]],
) -> str:
    """Hash the exported columns, minimization objective, and sparse rows."""
    encoded = (_encode_row(sense, rhs, terms) for sense, rhs, terms in rows)
    header = _header(
        _json_batches(columns), _json_batches(_terms(objective)), constant
    )
    return _finish(header, encoded)


def _encode_row(sense, rhs, coefficients):
    """Keep the version 1 encoding for arbitrary sparse rows."""
    return json.dumps(
        (sense, _solver_number(rhs), _terms(coefficients))
    ).encode()


def _json_batches(items):
    """Encode arbitrary tuples with the original JSON separators."""
    for batch in batched(items, 4096):
        yield json.dumps(batch)[1:-1].encode()


def _hash_list(digest, batches):
    """Empty batches, including all-zero cost terms, add no separator."""
    digest.update(b"[")
    separator = b""
    for batch in batches:
        if batch:
            digest.update(separator)
            digest.update(batch)
            separator = b", "
    digest.update(b"]")


def _header(columns, objective, constant):
    """Hash the version 1 column definitions, offset and objective."""
    digest = sha256(b"gana-deterministic-formulation-v1\n")
    _hash_list(digest, columns)
    digest.update(f'\n["{_solver_number(constant)}", '.encode())
    _hash_list(digest, objective)
    digest.update(b"]")
    return digest


def _finish(digest, encoded):
    """Append the ordered rows to the existing header."""
    for row in encoded:
        digest.update(b"\n")
        digest.update(row)
    return f"sha256:{digest.hexdigest()}"


def _short_terms(snapshot, start, stop, number):
    """Order one or two distinct nonzero terms for the version 1 encoding."""
    if stop - start not in (1, 2):
        return None
    indices, data = snapshot.indices, snapshot.data
    col, value = indices[start], data[start]
    if not value:
        return None
    if stop == start + 1:
        return f'[{col}, "{number(value)}"]'
    other, weight = indices[start + 1], data[start + 1]
    if col == other or not weight:
        return None
    if col > other:
        col, other, value, weight = other, col, weight, value
    return f'[{col}, "{number(value)}"], [{other}, "{number(weight)}"]'


def _packed(snapshot):
    """A detached replacement of any part overrides the original matrix."""
    return snapshot.compiled is not None and snapshot.compiled.owns_views(
        (snapshot.data, snapshot.indices, snapshot.indptr, snapshot.rhs)
    )


def _encoded_rows(snapshot):
    """Reuse common numeric text only for the lifetime of this export."""
    if _packed(snapshot):
        yield from _native_rows(snapshot, snapshot.compiled)
        return
    number = lru_cache(maxsize=256)(_solver_number)
    ptr = snapshot.indptr
    for row, sense in zip(snapshot.rows, snapshot.senses):
        start, stop = ptr[row], ptr[row + 1]
        rhs = snapshot.rhs[row]
        terms = _short_terms(snapshot, start, stop, number)
        if terms is not None and sense in ("<", "="):
            yield f'["{sense}", "{number(rhs)}", [{terms}]]'.encode()
        else:
            coefficients = {
                snapshot.indices[i]: snapshot.data[i]
                for i in range(start, stop)
            }
            yield _encode_row(sense, rhs, coefficients)


def _native_rows(snapshot, compiled):
    """Reduce batch size for wide rows to limit temporary string storage."""
    width = len(snapshot.data) // max(1, len(snapshot.rhs))
    step = min(4096, max(1, 65536 // max(1, width)))
    for start in range(0, len(snapshot.rows), step):
        batch = slice(start, start + step)
        yield compiled.fingerprint_rows(
            snapshot.rows[batch], "".join(snapshot.senses[batch])
        )


def _native_columns(snapshot):
    """Pass domain metadata once and stream the solver's column order."""
    kinds = "".join(snapshot.kinds).encode()
    flags = bytes(snapshot.nonnegative)
    for batch in batched(snapshot.selected, 4096):
        yield fingerprint_columns(batch, kinds, flags)


def _native_fingerprint(snapshot, cache):
    """Reuse a digest only for the same buffers, header and row selection."""
    terms = batched(sorted(snapshot.objective.items()), 4096)
    header = _header(
        _native_columns(snapshot),
        map(fingerprint_terms, terms),
        snapshot.constant,
    )
    if (
        cache is None
        or cache.matrix is not snapshot.compiled
        or not _packed(snapshot)
        or not isinstance(snapshot.rows, (range, array))
        or not isinstance(snapshot.senses, str)
    ):
        return _finish(header, _encoded_rows(snapshot))
    # Filtered row IDs are mutable. Copy them only when storing a new key.
    previous = cache.fingerprint
    key = (snapshot.compiled, header.digest(), snapshot.senses)
    if previous is not None and previous[:2] == (key, snapshot.rows):
        return previous[2]
    result = _finish(header, _native_rows(snapshot, snapshot.compiled))
    cache.fingerprint = (key, snapshot.rows[:], result)
    return result


def fingerprint_snapshot(snapshot: "ExportSnapshot", *, cache=None) -> str:
    """Read columns and rows from a native export snapshot."""
    if snapshot.compiled is not None:
        return _native_fingerprint(snapshot, cache)
    columns = (
        (
            snapshot.column_name(n),
            snapshot.kinds[n],
            snapshot.nonnegative[n] or snapshot.kinds[n] == "B",
        )
        for n in snapshot.selected
    )
    header = _header(
        _json_batches(columns),
        _json_batches(_terms(snapshot.objective)),
        snapshot.constant,
    )
    return _finish(header, _encoded_rows(snapshot))


def _finite_number(value: object) -> bool:
    """Accept JSON numbers that can be represented as finite solver values."""
    if type(value) is int:
        return abs(value) <= float_info.max
    return type(value) is float and isfinite(value)


def _validate_values(values: object, objective: object) -> None:
    """Validate result numbers before any values are loaded into a program."""
    if not isinstance(values, dict) or not all(
        _finite_number(value) for value in values.values()
    ):
        message = "Solution values must be an object of finite column values"
        raise ValueError(message)
    if not _finite_number(objective):
        message = "Solution objective value must be a finite number"
        raise ValueError(message)


def validate_record(data: dict) -> SolutionRecord:
    """Validate the version, result metadata, and values from a JSON object."""
    version = data.get("format_version")
    if type(version) is not int or version != 1:
        message = f"Unsupported solution format version: {version!r}"
        raise ValueError(message)
    if data.get("objective_sense") != "min":
        message = "Expected Gana's minimization objective sense"
        raise ValueError(message)
    if data.get("status") not in ("optimal", "incumbent"):
        message = "Expected an optimal or incumbent solution status"
        raise ValueError(message)
    fingerprint = data.get("formulation_fingerprint")
    if not isinstance(fingerprint, str) or not fullmatch(
        r"sha256:[0-9a-f]{64}",
        fingerprint,
    ):
        message = "Invalid solution formulation fingerprint"
        raise ValueError(message)
    _validate_values(data.get("values"), data.get("objective_value"))
    return SolutionRecord(
        format_version=1,
        values=data["values"],
        objective_value=data["objective_value"],
        objective_sense="min",
        status=data["status"],
        formulation_fingerprint=fingerprint,
    )


def write_record(path: Path, record: SolutionRecord | StoredSolution) -> None:
    """Replace a solution file only after writing the complete JSON payload."""
    stream = NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            if isinstance(record, StoredSolution):
                record.write(stream)
            else:
                json.dump(
                    record, stream, allow_nan=False, sort_keys=True, indent=2
                )
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
