"""Publish exact elimination plans and request auxiliary LP candidates."""

from array import array
from fractions import Fraction

from scipy.optimize import linprog

from .. import _native as core

_DEPENDENT = 6


def _validate(target, limit, facts, weights):
    """Check external multipliers against unrounded facts in Rust."""
    rows = [(terms, rhs) for _, terms, rhs in facts]
    proof = core.verify_multipliers((target, limit), rows, weights)
    if not proof:
        return None
    return tuple((facts[j][0], Fraction(*ratio)) for _, j, ratio in proof)


def over_budget(height, width):
    """Bound total auxiliary solves and the dimension of their duals."""
    return not core.auxiliary_budget(height, width)


def _solve(costs, matrix, target):
    """Request a candidate without deciding whether the row is implied."""
    if not costs:
        return None, "No supporting facts"
    result = linprog(
        costs,
        A_eq=matrix,
        b_eq=target,
        method="highs",
        options={"time_limit": 0.25},
    )
    if not result.success or result.x is None:
        return None, result.message
    return result.x, None


def _dependencies(proof):
    """Render exact row and endpoint multipliers in the public report."""
    labels = ("row", "lower", "upper")
    return tuple(
        (j if kind == 0 else (labels[kind], j), Fraction(*q))
        for kind, j, q in proof
    )


def verify_implication(rows, equalities, bounds, report):
    """An inconclusive LP never authorizes deletion."""
    if over_budget(len(rows), len(bounds.lower)):
        report.skipped.append("Auxiliary LP work budget")
        return
    plan = _proofs(
        report,
        core.certify_rows,
        rows,
        sorted(equalities),
        report.columns_before,
        bounds.lower,
        bounds.upper,
    )
    for i, (code, _) in plan["removed"].items():
        report.reasons[i] = code
        del rows[i]


def _native(rows, objective, equalities, domains, bounds):
    """Pass unrounded declarations with signed parameter column IDs."""
    endpoints = None if bounds is None else (bounds.lower, bounds.upper)
    return core.eliminate_rows(
        rows, objective, sorted(equalities), domains, endpoints
    )


def _apply(plan, rows, bounds, report):
    """Publish the native row and objective edits in declaration order."""
    for i, (code, proof) in plan["removed"].items():
        if rows is not None:
            del rows[i]
        report.reasons[i] = code
        if proof:
            report.dependencies[i] = (
                tuple(proof) if code == _DEPENDENT else proof[0]
            )
    if rows is not None:
        rows.update(plan["changed"])
    report.substitutions.update(plan["substitutions"])
    for (j, upper), i in plan["sources"].items():
        report.bound_sources[j, "upper" if upper else "lower"] = i
    _apply_limits(plan, bounds, report)


def _apply_limits(plan, bounds, report):
    """Update the draft bounds only for deterministic decisions."""
    if plan["skipped_span"]:
        report.skipped.append("Equality span work budget")
    if bounds is None:
        report.skipped.append("Protected parametric domains and decisions")
        return
    bounds.lower[:] = array("d", plan["lower"])
    bounds.upper[:] = array("d", plan["upper"])
    if plan["skipped_pivots"]:
        report.skipped.append("Substitution work budget")


def _proofs(report, operation, *inputs):
    """Let the native elimination plan own the changing set of active rows."""
    attempts = {}

    def propose(i, costs, matrix, target):
        """Record an inconclusive solve until exact validation succeeds."""
        values, reason = _solve(costs, matrix, target)
        attempts[i] = reason or "No exact certificate"
        return values

    plan = operation(*inputs, propose)
    if plan is None:
        return None
    for i in plan["inconclusive"]:
        attempts[i] = "No exact certificate"
    report.checks += len(attempts)
    for i, certificate in plan["certificates"].items():
        report.dependencies[i] = _dependencies(certificate)
        del attempts[i]
    report.unresolved.update(attempts)
    return plan


def retained_rows(revision, bounds, report, objective):
    """Keep packed coefficients in Rust through proof and rebuild."""
    plan = _proofs(
        report,
        revision.crumple_with,
        report.reasons,
        bounds.lower,
        bounds.upper,
    )
    if plan is None:
        return None
    _apply(plan, None, bounds, report)
    if plan["skipped_auxiliary"]:
        report.skipped.append("Auxiliary LP work budget")
    if report.substitutions:
        bounds = bounds.select(report.retained())
    rows = plan["survivors"]
    report.nonzeros_after = rows.nonzeros()
    return rows, bounds, plan["goal"] or objective


def simplify(rows, objective, equalities, domains, bounds, report):
    """Apply a complete native draft, retaining every inconclusive row."""
    plan = _native(rows, objective, equalities, domains, bounds)
    if plan is None:
        report.skipped.append("Inconclusive elimination")
        return objective
    _apply(plan, rows, bounds, report)
    if plan.get("skipped_auxiliary"):
        report.skipped.append("Auxiliary LP work budget")
    elif bounds is not None and "certificates" not in plan:
        verify_implication(rows, equalities, bounds, report)
    return plan["goal"] or objective
