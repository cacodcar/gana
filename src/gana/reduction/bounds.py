"""Numerical domains shared by reduced deterministic formulations."""

from array import array
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from math import inf, isfinite

from ..backends.native.registration import notify


class _Endpoints(array):
    """Retain buffer compatibility and commit indexed and slice writes."""

    token: object

    def __new__(cls, values, token):
        result = super().__new__(cls, "d", values)
        result.token = token
        return result

    def __reduce_ex__(self, protocol):
        return _Endpoints, (self[:], self.token)

    def __deepcopy__(self, memo):
        return _Endpoints(self, deepcopy(self.token, memo))

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        notify(self.token)

    def reverse(self):
        super().reverse()
        notify(self.token)


@dataclass
class Bounds:
    """Store endpoints in decision order, including bound-only columns."""

    lower: array
    upper: array

    def attach(self, program):
        """Connect the final projected bounds to the published child."""
        self.lower = _Endpoints(self.lower, program._owner_token)
        self.upper = _Endpoints(self.upper, program._owner_token)
        program.effective_bounds = self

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
            stream.write(f" BV BND1      {name}\n")
            if hi != lo:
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
