"""Exact, bounded-memory elimination of complete contiguous decisions."""

from array import array
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping

import numpy as np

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
        """Restore fixed values first and then independent identity links."""
        result: list = []
        pos = 0
        for start, (end, source) in self.blocks.items():
            count = start - len(result)
            stop = pos + count
            result.extend(values[pos:stop])
            pos = stop
            if isinstance(source, int):
                result.extend([None] * (end - start))
            else:
                result.extend(source)
        result.extend(values[pos:])
        for start, (end, source) in self.blocks.items():
            if isinstance(source, int):
                stop = source + end - start
                result[start:end] = result[source:stop]
        if len(result) != width:
            message = "Reconstruction length mismatch"
            raise ValueError(message)
        return result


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


def _identity(function, spans, uses, domains, lo, hi):
    """Drop only a leaf copy whose whole domain contains its source."""
    owners = function._native_owners
    pair = 2
    if len(owners) != pair or owners[0] is owners[1]:
        return None
    first, second = sorted(owners, key=uses.get)
    i, end = spans[first]
    j, stop = spans[second]
    if (
        uses[first] != 1
        or end - i != len(function)
        or stop - j != len(function)
    ):
        return None
    if domains[i:end] != domains[j:stop]:
        return None
    if np.any(lo[i:end] > lo[j:stop]) or np.any(hi[i:end] < hi[j:stop]):
        return None
    if function._native_batch.identity(i, j):
        return i, end, j
    return None


def _select(bounds, blocks):
    """Concatenate only the untouched column intervals."""
    result = Bounds(array("d"), array("d"))
    pos = 0
    for start, (end, _) in sorted(blocks.items()):
        result.lower.extend(bounds.lower[pos:start])
        result.upper.extend(bounds.upper[pos:start])
        pos = end
    result.lower.extend(bounds.lower[pos:])
    result.upper.extend(bounds.upper[pos:])
    return result


def project(source, report, domains, bounds):
    """Remove proved blocks without dense substitutions or fill-in."""
    source._require_numerical_formulation("project")
    objective = source.active_objective
    if objective is not None and "_native_batch" not in vars(objective):
        return bounds
    spans = _intervals(source)
    if not spans:
        return bounds
    lo, hi = np.asarray(bounds.lower), np.asarray(bounds.upper)
    active, uses = _active(source, report)
    blocks = {}
    for owner, (i, end) in spans.items():
        if np.array_equal(lo[i:end], hi[i:end]) and (
            not uses[owner] or not np.any(lo[i:end])
        ):
            blocks[i] = end, bounds.lower[i:end]
    _aliases(report, blocks, active, spans, uses, domains, lo, hi)
    if not blocks:
        return bounds
    report.substitutions = Families(blocks)
    return _select(bounds, blocks)


def _aliases(report, blocks, active, spans, uses, domains, lo, hi):
    """Record pivot rows only when the retained endpoint stays independent."""
    for start, stop, function in active:
        link = _identity(function, spans, uses, domains, lo, hi)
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
