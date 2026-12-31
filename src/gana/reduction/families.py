"""Exact, bounded-memory elimination of complete contiguous decisions."""

from array import array
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping

from .. import _native
from ..backends.native.constraints import _ordered_sets
from .bounds import Bounds


class Families(Mapping):
    """Store reconstruction by interval instead of a dictionary per column."""

    def __init__(self, blocks):
        """Each interval stores fixed values or a retained identity source."""
        self.blocks = dict(sorted(blocks.items()))
        self.starts = tuple(self.blocks)
        self.size = sum(end - i for i, (end, _) in self.blocks.items())

    def __len__(self):
        """Count eliminated columns."""
        return self.size

    def __iter__(self):
        """Iterate the original column numbers."""
        for i, (end, _) in self.blocks.items():
            yield from range(i, end)

    def __getitem__(self, column):
        """Resolve one exact inverse without expanding the family."""
        index = bisect_right(self.starts, column) - 1
        if index < 0:
            raise KeyError(column)
        start = self.starts[index]
        end, source = self.blocks[start]
        if column >= end:
            raise KeyError(column)
        if isinstance(source, int):
            return 0, {source + column - start: 1}
        return source[column - start], {}

    def restore(self, values, width):
        """Reconstruct fixed and copied intervals using the native inverse."""
        if len(values) + self.size != width:
            message = "Reconstruction length mismatch"
            raise ValueError(message)
        blocks = [(j, end, data) for j, (end, data) in self.blocks.items()]
        return _native.restore_decisions(width, values, [], blocks)


def _intervals(source):
    """Interleaved growth and irregular owners retain their bound rows."""
    result = {}
    start = 0
    for root in source.variable_sets:
        owner = root._symbol_storage
        handle = owner.positions.handle
        if not len(root) or handle.cartesian_axes() is None:
            return {}
        if handle.number(0) != start or len(owner.templates) != 1:
            return {}
        result[owner] = (start, start + len(root))
        start += len(root)
    return result


def _active(source, report):
    """Count retained family references, including the objective."""
    start = 0
    active = []
    uses: Counter = Counter()
    for group in _ordered_sets(source.constraint_sets):
        end = start + len(group)
        count = report.reasons.count(0, start, end)
        if count:
            uses.update(group.function._native_owners)
        if count == len(group) and not group.leq:
            active.append((start, end, group.function))
        start = end
    if source.active_objective is not None:
        uses.update(source.active_objective._native_owners)
    return active, uses


def _identity(function, spans, uses, plan):
    """Drop only a leaf copy whose whole domain contains its source."""
    owners = function._native_owners
    pair = 2
    if len(owners) != pair or owners[0] is owners[1]:
        return None
    first, second = sorted(owners, key=uses.get)
    if uses[first] == 1 and plan.alias(
        spans[first], spans[second], function._native_batch
    ):
        return *spans[first], spans[second][0]
    return None


def _select(plan, blocks):
    """Concatenate only the untouched column intervals."""
    _, lower, upper = plan.project(
        [(start, end) for start, (end, _) in sorted(blocks.items())]
    )
    return Bounds(array("d", lower), array("d", upper))


def project(source, report, domains, bounds):
    """Remove proved blocks without dense substitutions or fill-in."""
    source._require_numerical_formulation("project")
    objective = source.active_objective
    if objective is not None and "_native_batch" not in vars(objective):
        return bounds
    spans = _intervals(source)
    if not spans:
        return bounds
    plan = _native.FamilyDomains(domains, bounds.lower, bounds.upper)
    active, uses = _active(source, report)
    blocks = {}
    for owner, (i, end) in spans.items():
        if plan.fixed(i, end, bool(uses[owner])):
            blocks[i] = end, bounds.lower[i:end]
    _aliases(report, blocks, active, spans, uses, plan)
    if not blocks:
        return bounds
    report.substitutions = Families(blocks)
    return _select(plan, blocks)


def _aliases(report, blocks, active, spans, uses, plan):
    """Record pivot rows only when the retained endpoint stays independent."""
    for start, stop, function in active:
        link = _identity(function, spans, uses, plan)
        if link is not None:
            i, end, j = link
            if i not in blocks and j not in blocks:
                blocks[i] = end, j
                report.reasons[start:stop] = bytes([7]) * (stop - start)


def rebind(expression, batch, memo, report):
    """Retain shared rows when their owner positions are unchanged."""
    owners = expression._native_owners
    if not isinstance(report.substitutions, Families):
        return batch, tuple(memo[id(owner)] for owner in owners)
    shifts: list[int | None] = []
    retained = []
    for owner in owners:
        target = memo.get(id(owner))
        if target is None:
            shifts.append(None)
        else:
            shifts.append(
                owner.positions.handle.number(0)
                - target.positions.handle.number(0)
            )
            retained.append(target)
    if any(shift != 0 for shift in shifts):
        batch = batch.project(shifts)
    return batch, tuple(retained)
