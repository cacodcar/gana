"""Publish exact elimination plans and request auxiliary LP candidates."""

from array import array
from fractions import Fraction

from scipy.optimize import linprog

from .. import _native as core

_DEPENDENT = 6
_MAX_CHECKS = 32
_LP_SIZE = 64


def _validate(target, limit, facts, weights):
    """Check external multipliers against unrounded facts in Rust."""
    rows = [(terms, rhs) for _, terms, rhs in facts]
    proof = core.verify_multipliers((target, limit), rows, weights)
    if not proof:
        return None
    return tuple((facts[j][0], Fraction(*ratio)) for _, j, ratio in proof)


def over_budget(height, width):
    """Bound total auxiliary solves and the dimension of their duals."""
    return height > _MAX_CHECKS or width > _LP_SIZE


def _propose(rows, equalities, bounds, i):
    """Only the external optimizer proposes floating multipliers."""
    try:
        problem = core.Auxiliary(
            rows, sorted(equalities), bounds.lower, bounds.upper, i
        )
    except OverflowError:
        return None, "No exact certificate"
    weights, reason = _solve(*problem.inputs())
    if weights is None:
        return None, reason
    proof = problem.verify(weights)
    if not proof:
        return None, "No exact certificate"
    return _dependencies(proof), None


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


def _native(rows, objective, equalities, domains, bounds):
    """Pass unrounded declarations with signed parameter column IDs."""
    endpoints = None if bounds is None else (bounds.lower, bounds.upper)
    return core.eliminate_rows(
        rows, objective, sorted(equalities), domains, endpoints
    )


def _apply(plan, rows, bounds, report):
    """Publish the native row and objective edits in declaration order."""
    for i, (code, proof) in plan["removed"].items():
        del rows[i]
        report.reasons[i] = code
        if proof:
            report.dependencies[i] = (
                tuple(proof) if code == _DEPENDENT else proof[0]
            )
    rows.update(plan["changed"])
    report.substitutions.update(plan["substitutions"])
    for (j, upper), i in plan["sources"].items():
        report.bound_sources[j, "upper" if upper else "lower"] = i
    if plan["skipped_span"]:
        report.skipped.append("Equality span work budget")
    if bounds is None:
        report.skipped.append("Protected parametric domains and decisions")
        return
    bounds.lower[:] = array("d", plan["lower"])
    bounds.upper[:] = array("d", plan["upper"])
    if plan["skipped_pivots"]:
        report.skipped.append("Substitution work budget")


def _certify(revision, bounds, report):
    """Let the native elimination plan own the changing set of active rows."""
    attempts = {}

    def propose(i, costs, matrix, target):
        """Record an inconclusive solve until exact validation succeeds."""
        values, reason = _solve(costs, matrix, target)
        attempts[i] = reason or "No exact certificate"
        return values

    plan = revision.crumple_with(
        report.reasons, bounds.lower, bounds.upper, propose
    )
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


def simplify(
    rows, objective, equalities, domains, bounds, report, revision=None
):
    """Apply a complete native draft, retaining every inconclusive row."""
    plan = None
    if revision is not None:
        plan = _certify(revision, bounds, report)
    if plan is None:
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
