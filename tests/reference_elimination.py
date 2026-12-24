"""Frozen Python comparison for wide elimination from tree 8748cf9.

The original Fraction arithmetic is intentionally independent of the production
eliminator. Keep its checked certificate verifier and solver budget unchanged.
"""

from fractions import Fraction
from math import ceil, floor, isfinite

from scipy.optimize import linprog

from gana._native import verify_certificate

_MAX_PIVOTS = 128
_MAX_TERMS = 12
_MAX_CHECKS = 32
_LP_SIZE = 64
_MAX_INTEGER = 2**53


def _ratio(numerator, denominator):
    """Interpret floats as their exact stored dyadic values."""
    return Fraction(numerator) / Fraction(denominator)


def _number(value):
    """Do not introduce a rounded quotient into the reduced model."""
    if value.denominator == 1:
        if abs(value.numerator) > _MAX_INTEGER:
            raise ArithmeticError
        return value.numerator
    result = float(value)
    if result != value:
        raise ArithmeticError
    return result


def _canonical(row, equality):
    """Normalize by the first nonzero coefficient in global column order."""
    terms, rhs = row
    pivot = terms[min(terms)]
    if not equality:
        pivot = abs(pivot)
    key = tuple((j, _ratio(a, pivot)) for j, a in sorted(terms.items()))
    return key, _ratio(rhs, pivot)


def _parallel(rows, equalities, report):
    """Keep the tightest parallel inequality or one exact equality."""
    known: dict = {}
    for i, row in list(rows.items()):
        terms, rhs = row
        eq = i in equalities
        if not terms:
            if rhs == 0 or (not eq and rhs > 0):
                report.reasons[i] = 1
                del rows[i]
            continue
        coefficients, limit = _canonical(row, eq)
        key = coefficients, limit if eq else None
        if key in known:
            other, previous = known[key]
            drop, keep = (i, other) if limit >= previous else (other, i)
            report.reasons[drop] = 5
            report.dependencies[drop] = keep
            del rows[drop]
            if drop == i:
                continue
        known[key] = i, limit


def _singleton(row, bounds, domains, equality):
    """Intersect a scalar row with its existing closed interval."""
    terms, rhs = row
    j, a = next(iter(terms.items()))
    value = _ratio(rhs, a)
    return _intersect(bounds, domains, j, equality, a, value)


def _representable(lo, hi):
    """Keep any interval whose exact endpoints cannot be stored as doubles."""
    try:
        return float(hi) == hi and float(lo) == lo
    except OverflowError:
        return False


def _intersect(bounds, domains, j, equality, a, value):
    """Commit a new interval only when its endpoints are representable."""
    lower, upper = bounds.lower[j], bounds.upper[j]
    lo, hi = lower, upper
    if equality or a > 0:
        hi = min(hi, floor(value) if domains[j] & 6 else value)
    if equality or a < 0:
        lo = max(lo, ceil(value) if domains[j] & 6 else value)
    if hi < lo or not _representable(lo, hi):
        return 0
    if (lo, hi) == (lower, upper):
        return 4
    bounds.lower[j], bounds.upper[j] = lo, hi
    return _bound_code(equality, a)


def _bound_code(equality, a):
    """Separate fixed assignments from one-sided bound transfers."""
    if equality:
        return 9
    return 2 if a > 0 else 3


def _implied(row, bounds):
    """Maximize a linear form over a box using rational arithmetic."""
    terms, rhs = row
    if rhs == float("inf"):
        return True
    maximum = Fraction(0)
    for j, a in terms.items():
        bound = bounds.upper[j] if a > 0 else bounds.lower[j]
        if not isfinite(bound):
            return False
        maximum += Fraction(a) * Fraction(bound)
    return maximum <= rhs


def _minimum(terms, bounds, omitted):
    """Find the smallest contribution of all other columns in a row."""
    total = Fraction(0)
    for j, a in terms.items():
        if j == omitted:
            continue
        bound = bounds.lower[j] if a > 0 else bounds.upper[j]
        if not isfinite(bound):
            return None
        total += Fraction(a) * Fraction(bound)
    return total


def _infer(i, terms, rhs, bounds, domains, report):
    """Keep each inferred bound as a constraint in its own right."""
    for j, a in terms.items():
        minimum = _minimum(terms, bounds, j)
        if minimum is None:
            continue
        limit = (Fraction(rhs) - minimum) / Fraction(a)
        reason = _intersect(bounds, domains, j, False, a, limit)
        if reason in (2, 3):
            report.bound_sources[j, "upper" if a > 0 else "lower"] = i


def _tighten(rows, equalities, bounds, domains, report):
    """Propagate short rows in both directions before choosing pivots."""
    for i, (terms, rhs) in rows.items():
        if len(terms) > _MAX_TERMS:
            continue
        _infer(i, terms, rhs, bounds, domains, report)
        if i in equalities:
            reverse = {j: -v for j, v in terms.items()}
            _infer(i, reverse, -rhs, bounds, domains, report)


def _propagate(rows, equalities, report, bounds, domains):
    """Tightened intervals justify subsequent box implication proofs."""
    for i, (terms, rhs) in list(rows.items()):
        if len(terms) == 1:
            reason = _singleton((terms, rhs), bounds, domains, i in equalities)
            if reason:
                report.reasons[i] = reason
                del rows[i]
    _tighten(rows, equalities, bounds, domains, report)
    for i, row in list(rows.items()):
        if row[0] and i not in equalities and _implied(row, bounds):
            report.reasons[i] = 4
            del rows[i]


def _subtract(terms, weights, multiplier):
    """Accumulate one exact scaled sparse form without rounded cancellation."""
    result = terms.copy()
    for j, value in weights.items():
        item = Fraction(result.get(j, 0)) - multiplier * Fraction(value)
        if item:
            result[j] = item
        else:
            result.pop(j, None)
    return result


def _dependent(rows, equalities, report):
    """Certify membership in the augmented equality span, including RHS."""
    pivots: dict = {}
    for i in sorted(equalities.intersection(rows)):
        terms, rhs = rows[i]
        reduced, value, support = terms, Fraction(rhs), []
        while reduced and min(reduced) in pivots:
            j = min(reduced)
            other, weights, limit = pivots[j]
            scale = _ratio(reduced[j], weights[j])
            reduced = _subtract(reduced, weights, scale)
            value -= scale * limit
            support.append(other)
        if reduced:
            pivots[min(reduced)] = i, reduced, value
        elif value == 0:
            report.reasons[i] = 6
            report.dependencies[i] = tuple(support)
            del rows[i]


def _replace(row, j, offset, weights):
    """Apply a proposed substitution to one row, including its constant."""
    terms, rhs = row
    if j not in terms:
        return row
    updated = terms.copy()
    multiplier = Fraction(updated.pop(j))
    result = _subtract(updated, weights, -multiplier)
    return {k: _number(Fraction(a)) for k, a in result.items()}, _number(
        Fraction(rhs) - multiplier * offset
    )


def _relation(row, j, domains):
    """Require a lattice-preserving image for every integer substitution."""
    terms, rhs = row
    offset = _ratio(rhs, terms[j])
    weights = {k: _ratio(-a, terms[j]) for k, a in terms.items() if k != j}
    if domains[j] & 6 and (
        offset.denominator != 1
        or any(
            not domains[k] & 6 or a.denominator != 1
            for k, a in weights.items()
        )
    ):
        raise ArithmeticError
    return offset, weights


def _eliminate(rows, objective, pivot, j, definition, report):
    """Commit a reversible substitution only after all arithmetic succeeds."""
    offset, weights = definition
    recovery = _number(offset), {k: _number(a) for k, a in weights.items()}
    updates = {
        i: _replace(row, j, offset, weights)
        for i, row in rows.items()
        if i != pivot and j in row[0]
    }
    if (
        sum(len(row[0]) for row in updates.values())
        > sum(len(rows[i][0]) for i in updates) + len(weights) + 1
    ):
        raise ArithmeticError
    replacement = _replace(objective, j, offset, weights)
    if pivot is not None:
        del rows[pivot]
        report.reasons[pivot] = 7
        report.dependencies[pivot] = j
    rows.update(updates)
    report.substitutions[j] = recovery
    return replacement


def _gap(bound, offset):
    """Subtract offsets exactly for a finite endpoint."""
    return Fraction(bound) - offset if isfinite(bound) else bound


def _candidate(rows, domains, bounds, i):
    """Allow bounds to move across a pivot only if implied independently."""
    terms, _ = rows[i]
    if not terms or len(terms) > _MAX_TERMS:
        return
    for j in sorted(terms, reverse=True):
        try:
            offset, weights = _relation(rows[i], j, domains)
            if not _implied((weights, _gap(bounds.upper[j], offset)), bounds):
                continue
            negative = {k: -v for k, v in weights.items()}
            if _implied((negative, _gap(-bounds.lower[j], -offset)), bounds):
                yield j, (offset, weights)
        except ArithmeticError:
            continue


def _substitute(rows, objective, equalities, domains, bounds, report):
    """Retain an equality if eliminating a pivot could lose a bound."""
    for j, (lo, hi) in enumerate(zip(bounds.lower, bounds.upper)):
        if lo == hi and isfinite(lo):
            try:
                objective = _eliminate(
                    rows, objective, None, j, (Fraction(lo), {}), report
                )
            except ArithmeticError:
                continue
    for i in sorted(equalities.intersection(rows)):
        for j, definition in _candidate(rows, domains, bounds, i):
            try:
                objective = _eliminate(
                    rows, objective, i, j, definition, report
                )
            except ArithmeticError:
                continue
            break
    return objective


def _facts(rows, equalities, bounds, excluded):
    """Expose each equality in both directions for a dual certificate."""
    for i, (terms, rhs) in rows.items():
        if i != excluded:
            yield i, terms, rhs
            if i in equalities:
                yield i, {j: -v for j, v in terms.items()}, -rhs
    for j, (lo, hi) in enumerate(zip(bounds.lower, bounds.upper)):
        if isfinite(lo):
            yield ("lower", j), {j: -1}, -lo
        if isfinite(hi):
            yield ("upper", j), {j: 1}, hi


def _certificate(row, facts, width):
    """Find nonnegative multipliers, then verify every coefficient exactly."""
    target, limit = row
    if not facts:
        return None, "No supporting facts"
    matrix = [[terms.get(j, 0) for _, terms, _ in facts] for j in range(width)]
    result = linprog(
        [rhs for _, _, rhs in facts],
        A_eq=matrix,
        b_eq=[target.get(j, 0) for j in range(width)],
        method="highs",
        options={"time_limit": 0.25},
    )
    if not result.success or result.x is None:
        return None, result.message
    proof = _validate(target, limit, facts, result.x)
    return proof, None if proof else "No exact certificate"


def _binary_ratio(value):
    """Normalize external integer scalars without converting to a float."""
    if not hasattr(value, "as_integer_ratio"):
        value = Fraction(value)
    return value.as_integer_ratio()


def _inequality(terms, rhs):
    """Pass exact binary ratios, including the last bit of the RHS."""
    entries = [(j, _binary_ratio(value)) for j, value in terms.items()]
    return entries, _binary_ratio(rhs)


def _validate(target, limit, facts, weights):
    """Treat LP weights as proposals. Only a verified proof removes a row."""
    proof, rows = [], []
    for (key, terms, rhs), weight in zip(facts, weights, strict=True):
        if not isfinite(weight) or weight < 0:
            return None
        scale = Fraction(float(weight)).limit_denominator(10**6)
        if scale:
            rows.append((scale.as_integer_ratio(), _inequality(terms, rhs)))
            proof.append((key, scale))
    try:
        verified = verify_certificate(_inequality(target, limit), rows)
    except OverflowError:
        # A numerator or denominator exceeded the native proof budget.
        return None
    return tuple(proof) if verified else None


def over_budget(height, width):
    """Bound total auxiliary solves and the dimension of their duals."""
    return height > _MAX_CHECKS or width > _LP_SIZE


def _propose(rows, equalities, bounds, i):
    """Use only the original Python construction of supporting facts."""
    facts = list(_facts(rows, equalities, bounds, i))
    return _certificate(rows[i], facts, len(bounds.lower))


def verify_implication(rows, equalities, bounds, report):
    """An inconclusive LP never authorizes deletion."""
    if over_budget(len(rows), len(bounds.lower)):
        report.skipped.append("Auxiliary LP work budget")
        return
    for i, row in list(rows.items()):
        if i in equalities or not row[0]:
            continue
        report.checks += 1
        proof, reason = _propose(rows, equalities, bounds, i)
        if reason:
            report.unresolved[i] = reason
        if proof:
            report.reasons[i] = 8
            report.dependencies[i] = proof
            del rows[i]


def _wide(rows, objective, equalities, domains, bounds, report):
    """Preserve general parameter domains and arbitrary-precision proofs."""
    _parallel(rows, equalities, report)
    if len(rows) <= _MAX_PIVOTS:
        _dependent(rows, equalities, report)
    else:
        report.skipped.append("Equality span work budget")
    if bounds is None:
        report.skipped.append("Protected parametric domains and decisions")
        return objective
    _propagate(rows, equalities, report, bounds, domains)
    if len(rows) <= _MAX_PIVOTS and len(domains) <= _MAX_PIVOTS:
        objective = _substitute(
            rows, objective, equalities, domains, bounds, report
        )
        _parallel(rows, equalities, report)
        _propagate(rows, equalities, report, bounds, domains)
    else:
        report.skipped.append("Substitution work budget")
    verify_implication(rows, equalities, bounds, report)
    return objective
