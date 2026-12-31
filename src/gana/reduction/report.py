"""Compact provenance and explicit reconstruction in original column order."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256

from .. import _native
from ..block.result_identity import ResultIdentity
from .families import Families
from .schema import flags

REASONS = (
    "retained",
    "constant",
    "upper_bound",
    "lower_bound",
    "implied_bound",
    "parallel",
    "dependent",
    "substitution",
    "lp_implied",
    "fixed",
)


@dataclass
class Report:
    """Use one byte per source row and one interval per indexed declaration."""

    source: str
    columns_before: int
    reasons: bytearray
    spans: list = field(default_factory=list)
    dependencies: dict = field(default_factory=dict)
    bound_sources: dict = field(default_factory=dict)
    substitutions: dict | Families = field(default_factory=dict)
    skipped: list = field(default_factory=list)
    checks: int = 0
    elapsed: float = 0
    nonzeros_before: int = 0
    nonzeros_after: int = 0
    fingerprint: str | None = None
    unresolved: dict = field(default_factory=dict)
    _tokens: list = field(default_factory=list, repr=False)
    labels: list = field(default_factory=list)
    previous: "Report | None" = None
    _declarations: ResultIdentity | None = field(default=None, repr=False)

    _plan: _native.RecoveryPlan | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def rows_before(self):
        """Count source rows before conversion to column bounds."""
        return len(self.reasons)

    @property
    def rows_after(self):
        """Count surviving rows in the derived model."""
        return self.reasons.count(0)

    @property
    def columns_after(self):
        """Count only independent and retained decisions."""
        return self.columns_before - len(self.substitutions)

    @property
    def counts(self):
        """Summarize proven reductions without allocating row dictionaries."""
        return {REASONS[k]: v for k, v in Counter(self.reasons).items()}

    def row(self, position):
        """Resolve the source name, coordinate, reason and supporting rows."""
        if position < 0 or position >= self.rows_before:
            raise IndexError(position)
        for start, end, name, keys in self.spans:
            if start <= position < end:
                local = position - start
                key = keys.key(local) if hasattr(keys, "key") else keys[local]
                return (
                    name,
                    key,
                    REASONS[self.reasons[position]],
                    self.dependencies.get(position),
                )
        raise IndexError(position)

    def retained(self):
        """Share declaration order for bounds, rebuilding and recovery."""
        return _native.retained_columns(
            self.columns_before, list(self.substitutions)
        )

    def restore(self, values):
        """Compose inverse substitutions from newest to oldest."""
        step: Report | None = self
        while step is not None:
            if len(values) != step.columns_after:
                message = "Expected one value per retained decision"
                raise ValueError(message)
            values = step._inverse(values)
            step = step.previous
        return values

    def _rules(self) -> tuple[list, list]:
        """Expose ordered public pivots or compact family intervals."""
        rules = self.substitutions
        if isinstance(rules, Families):
            return [], [
                (i, end, data) for i, (end, data) in rules.blocks.items()
            ]
        return [(j, b, terms) for j, (b, terms) in rules.items()], []

    def _check_rules(self):
        """A provenance edit cannot replace a certified inverse."""
        if self._plan is not None and not self._plan.matches(
            self.fingerprint, self.columns_before, *self._rules()
        ):
            message = (
                "Reduced formulation or reconstruction rules have changed"
            )
            raise ValueError(message)

    def _inverse(self, values):
        """Send compact fixed blocks or a short inverse graph to Rust."""
        if not self.substitutions:
            self._check_rules()
            return list(values)
        seal = None if self._plan is None else (self._plan, self.fingerprint)
        return _native.restore_decisions(
            self.columns_before, values, *self._rules(), seal=seal
        )

    def seal(self, program, packed):
        """Guard large immutable batches without a second matrix copy."""
        program._require_numerical_formulation("seal")
        if packed:
            for group in program.constraint_sets:
                token = object()
                group.function._reduction_token = token
                self._tokens.append(token)
        self._declarations = ResultIdentity.capture(program)
        self.fingerprint = self._identity(program)
        self._plan = _native.RecoveryPlan(
            self.fingerprint, self.columns_before, *self._rules()
        )

    def _identity(self, program):
        """Capture objective, domains and the retained row space."""
        if self._tokens:
            return self._packed_identity(program)
        if program.n_thetas:
            rows = ((c.leq, c.matrix, c.B, c.Z, c.F) for c in program.cons())
            digest = sha256(flags(program))
            for row in rows:
                digest.update(repr(row).encode())
            prices = program.__dict__.get("unit_prices", {})
            digest.update(repr((program.CrB, prices, program.C)).encode())
            return digest.hexdigest()
        return program._solution_fingerprint(program._native_export())

    def _packed_identity(self, program):
        """Reject replaced or edited batches before applying the inverse."""
        if len(self._tokens) != len(program.constraint_sets):
            return None
        digest = sha256(flags(program))
        for token, group in zip(self._tokens, program.constraint_sets):
            function = group.function
            if vars(function).get("_reduction_token") is not token:
                return None
            digest.update(repr((len(group), group.leq, group.nn)).encode())
        bounds = program.effective_bounds
        cost = program.active_objective
        if cost is None:
            return bounds.fingerprint(digest.hexdigest())
        return self._objective_identity(digest, bounds, cost)

    def _objective_identity(self, digest, bounds, cost):
        """Seal with integer zero and recognize older floating-zero seals."""
        matrix, offset = cost.matrix, cost.constant
        offsets = (0, 0.0, -0.0) if offset == 0 else (offset,)
        for value in offsets:
            candidate = digest.copy()
            candidate.update(repr((matrix, value)).encode())
            identity = bounds.fingerprint(candidate.hexdigest())
            if self.fingerprint is None or identity == self.fingerprint:
                return identity
        return None

    def validate(self, program):
        """Do not reuse the reconstruction after a model edit."""
        program._require_numerical_formulation("validate")
        self._check_rules()
        if (
            self.fingerprint is None
            or (
                self._declarations is not None
                and self._declarations != ResultIdentity.capture(program)
            )
            or self._identity(program) != self.fingerprint
        ):
            message = "Reduced formulation has changed"
            raise ValueError(message)

    def recover(self, program, values=None):
        """Return original named coordinates, leaving both histories intact."""
        program._require_numerical_formulation("recover")
        if program.__dict__.get("crumple_report") is not self:
            message = "Recovery requires the matching reduced formulation"
            raise ValueError(message)
        self.validate(program)
        if values is None:
            if not program.n_solutions:
                message = "Solve the reduced program or supply decision values"
                raise ValueError(message)
            values = program._decision_values(program.n_solutions - 1)
        result = self.restore(values)
        original = self
        while original.previous is not None:
            original = original.previous
        return {
            name: {
                keys.key(i): result[keys.handle.number(i)]
                for i in range(len(keys))
            }
            for name, keys in original.labels
        }
