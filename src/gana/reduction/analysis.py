"""Extract authoritative coefficient rows without using float64 interchange."""

from array import array
from math import isfinite

from .. import _native
from ..backends.native.constraints import (
    _compilable,
    compile_program,
    numerical_model,
    projection,
    row_layout,
)
from .bounds import Bounds
from .exact import over_budget, retained_rows, simplify, verify_implication
from .families import project


def groups(program):
    """Capture stable source row intervals in solver order."""
    program._require_numerical_formulation("groups")
    collections = program.constraint_sets
    result, spans = [], []
    start = 0
    for index, end, leq in row_layout(program).groups():
        result.append((start, collections[index]))
        start = end
        spans.append((end, leq))
    if start != program.n_constraints or len(
        {id(g) for _, g in result}
    ) != len(result):
        message = "Unsupported constraint ordering"
        raise ValueError(message)
    return result, spans


def _equations(source, matrix, report):
    """Read the surviving joint decision and parameter equations."""
    if matrix is not None:
        theta = (
            compile_program(source, theta=True) if source.n_thetas else None
        )
        rows = matrix.equations(report.reasons, theta)
        if theta is not None:
            report.nonzeros_before += theta.nonzeros()
        return rows
    decisions = source._exact_rows()
    theta = source._exact_rows(theta=True) if source.n_thetas else None
    rows = decisions.equations(report.reasons, theta)
    report.nonzeros_before = sum(len(row[0]) for row in rows.values())
    return rows


def _bounded(source, matrix, spans, report, domains, revision):
    """Do not convert parametric rows to deterministic bounds."""
    existing = source.__dict__.get("effective_bounds")
    if existing is not None and (
        len(existing.lower) != source.n_variables or source.n_thetas
    ):
        message = "Rebuild from the source after changing the symbol space"
        raise ValueError(message)
    if source.n_thetas:
        return None, None
    if existing is not None:
        return existing.select(range(source.n_variables)), None
    if matrix is None:
        return Bounds.declared(domains), None
    if revision is not None:
        codes, lo, hi = revision.reduction()
    else:
        codes, lo, hi = matrix.reduce(spans, domains)
    report.reasons = bytearray(codes)
    return Bounds(array("d", lo), array("d", hi)), revision


def _large(matrix, report, source):
    """Avoid a second Python matrix at solver scale."""
    if matrix is None:
        return False
    report.nonzeros_before = matrix.nonzeros()
    return not _native.detailed_reduction(
        source.n_constraints, source.n_variables, report.nonzeros_before
    )


def _check(rows):
    """Reject nonfinite affine data before recording any model history."""
    if any(
        not isinstance(value, int) and not isfinite(value)
        for terms, rhs in rows
        for value in (*terms.values(), rhs)
    ):
        message = "Nonfinite affine data cannot certify a reduction"
        raise ValueError(message)


def _scan(source, domains, report):
    """Read large immutable families directly, including uniform bounds."""
    if (
        source.n_thetas
        or "effective_bounds" in vars(source)
        or _native.detailed_reduction(source.n_constraints, len(domains), 0)
        or not all(_compilable(c) for c in source.constraint_sets)
    ):
        return None
    try:
        result = numerical_model(source).scan()
    except OverflowError:
        return None
    if result is None:
        return None
    buffers, report.nonzeros_before = result
    codes, lower, upper = buffers
    report.reasons = bytearray(codes)
    bounds = Bounds(array("d", lower), array("d", upper))
    return project(source, report, domains, bounds)


def _goal(source, revision):
    """Keep the exact minimization equation through all substitutions."""
    if revision is not None:
        try:
            return revision.equation_goal()
        except OverflowError:
            pass
    obj = source.active_objective
    return ({}, 0) if obj is None else (obj.matrix, -obj.constant)


def analyze(source, spans, report, domains, *, aggressive: bool = False):
    """Use the committed declarations before any solver filtering."""
    source._require_numerical_formulation("analyze")
    bounds = _scan(source, domains, report) if aggressive else None
    if bounds is not None:
        return _summary(bounds, report, _goal(source, None))
    projected = projection(source)
    revision = None if projected is None else projected.revision
    objective = _goal(source, revision)
    _check([objective])
    matrix = None if projected is None else projected.matrix
    bounds, revision = _bounded(
        source, matrix, spans, report, domains, revision
    )
    if _large(matrix, report, source) and not source.n_thetas:
        return _summary(bounds, report, objective)
    if revision is not None and not vars(source).get("unit_prices"):
        result = retained_rows(revision, bounds, report, objective)
        if result is not None:
            return result
    return _details(source, matrix, report, domains, bounds, objective)


def _summary(bounds, report, objective):
    """Account for bound transfers without expanding a large matrix."""
    _check([objective])
    transferred = sum(report.reasons.count(code) for code in (2, 3, 4))
    report.nonzeros_after = report.nonzeros_before - transferred
    report.skipped.append("Detailed algebra work budget")
    return None, bounds, objective


def _details(source, matrix, report, domains, bounds, objective):
    """Expand only models eligible for detailed proof checks."""
    rows = _equations(source, matrix, report)
    _check(rows.values())
    if source.__dict__.get("unit_prices"):
        report.nonzeros_after = sum(len(row[0]) for row in rows.values())
        report.skipped.append("Protected price projection")
        return rows, bounds, objective
    return _simplify(source, rows, objective, domains, bounds, report)


def _simplify(source, rows, objective, domains, bounds, report):
    """Retain the source row indices until all proofs are complete."""
    equalities = set(range(*row_layout(source).window(True)))
    objective = simplify(rows, objective, equalities, domains, bounds, report)
    if source.n_thetas:
        _parametric(source, rows, domains, equalities, report)
    if report.substitutions:
        bounds = bounds.select(report.retained())
    report.nonzeros_after = sum(len(row[0]) for row in rows.values())
    return rows, bounds, objective


def _parametric(source, rows, domains, equalities, report):
    """Test implication on the joint domain without fixing theta."""
    width = len(domains)
    if over_budget(len(rows), width + source.n_thetas):
        report.skipped.append("Auxiliary LP work budget")
        return
    bounds = Bounds.declared(domains)
    for theta in source.thetas:
        if float(theta.lb) != theta.lb or float(theta.ub) != theta.ub:
            report.skipped.append("Inexact parameter endpoints")
            return
        bounds.lower.append(theta.lb)
        bounds.upper.append(theta.ub)
    verify_implication(rows, equalities, bounds, report)
