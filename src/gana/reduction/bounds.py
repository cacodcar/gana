"""Numerical domains shared by reduced deterministic formulations."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from hashlib import sha256
from math import inf, isfinite

from ..backends.native.registration import commit


@dataclass(frozen=True, slots=True)
class Bounds:
    """Store endpoints in decision order, including bound-only columns."""

    _lower: array | bytes
    _upper: array | bytes

    @property
    def lower(self):
        """Return a fresh view so releasing it cannot invalidate the model."""
        return _read(self._lower)

    @property
    def upper(self):
        """Use immutable backing storage after publication."""
        return _read(self._upper)

    @classmethod
    def declared(cls, flags):
        """Decode original domains without removing any independent columns."""
        return cls(
            array("d", (0 if f & 5 else -inf for f in flags)),
            array("d", (1 if f & 4 else inf for f in flags)),
        )

    def select(self, retained):
        """Reindex after the final substitution."""
        return Bounds(
            array("d", (self.lower[j] for j in retained)),
            array("d", (self.upper[j] for j in retained)),
        )

    def fingerprint(self, base):
        """Distinguish matrices with identical rows but different domains."""
        digest = sha256(base.encode())
        for values in (self.lower, self.upper):
            digest.update(memoryview(values).cast("B"))
        return f"sha256:{digest.hexdigest()}"

    def write(self, stream, n, name, variable):
        """Use the same MPS representation for exposed symbolic rows."""
        kind = "B" if variable.bnr else ("I" if variable.itg else "C")
        self.emit(stream, n, name, kind, variable.nn)

    def emit(self, stream, n, name, kind, nonnegative):
        """Preserve signed lower bounds and general integer markers."""
        lo, hi = self.lower[n], self.upper[n]
        if nonnegative:
            lo = max(0, lo)
        if kind == "B":
            self._binary(stream, name, lo, hi)
            return
        if lo == hi:
            stream.write(f" FX BND1      {name:<10}{lo}\n")
            return
        if isfinite(lo):
            key = "LI" if kind == "I" else "LO"
            stream.write(f" {key} BND1      {name:<10}{lo}\n")
        else:
            key = "MI" if isfinite(hi) else "FR"
            stream.write(f" {key} BND1      {name}\n")
        if isfinite(hi):
            stream.write(f" UP BND1      {name:<10}{hi}\n")

    @staticmethod
    def _binary(stream, name, lo, hi):
        """Intersect retained bounds with {0, 1}. HiGHS ignores FX after BV."""
        zero, one = lo <= 0 <= hi, lo <= 1 <= hi
        if zero and one:
            stream.write(f" BV BND1      {name}\n")
        elif zero or one:
            stream.write(f" FX BND1      {name:<10}{int(one)}\n")
        else:
            # Conflicting integer bounds preserve an infeasible model.
            stream.write(f" LI BND1      {name:<10}1\n")
            stream.write(f" UI BND1      {name:<10}0\n")

    def rows(self):
        """Expose finite intervals as inequalities for row-based adapters."""
        for j, (lo, hi) in enumerate(zip(self.lower, self.upper)):
            if isfinite(lo):
                yield j, -1.0, -lo
            if isfinite(hi):
                yield j, 1.0, hi

    def matrix(self):
        """Materialize dense bound rows only on explicit request."""
        result = []
        for j, a, _ in self.rows():
            row = [0.0] * len(self.lower)
            row[j] = a
            result.append(row)
        return result


def _read(values):
    """A reduction draft owns arrays. A published program owns bytes."""
    if isinstance(values, bytes):
        return memoryview(values).cast("d")
    return values


def attach(program, bounds):
    """Publish a single immutable pair in the child's decision order."""
    vars(program)["effective_bounds"] = Bounds(
        bytes(bounds.lower), bytes(bounds.upper)
    )
    commit(program)
