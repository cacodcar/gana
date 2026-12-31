"""Numerical domains shared by reduced deterministic formulations."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from .. import _native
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
        lower, upper = _native.declared_limits(flags)
        return cls(array("d", lower), array("d", upper))

    def select(self, retained):
        """Reindex after the final substitution."""
        lower, upper = _native.select_limits(self.lower, self.upper, retained)
        return Bounds(array("d", lower), array("d", upper))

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
        lower, upper = _native.binary_interval(lo, hi)
        zero, one = lower == 0, upper == 1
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
        yield from _native.bound_rows(self.lower, self.upper)

    def matrix(self):
        """Materialize dense bound rows only on explicit request."""
        return _native.bound_matrix(b"", (self.lower, self.upper))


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
