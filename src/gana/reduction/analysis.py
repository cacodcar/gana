"""Extract authoritative coefficient rows without using float64 interchange."""

from array import array
from math import isfinite

from .._native import SparseRows
from ..backends.native.constraints import (
    _compilable,
    _ordered_sets,
    compile_program,
)
from .bounds import Bounds
from .exact import over_budget, simplify, verify_implication
from .families import project

_INTEGER_BITS = 128
_ROW_BUDGET = 8192
_TERM_BUDGET = 65536
_KINDS = bytes.maketrans(bytes(range(8)), b"CCIIBBBB")
_SIGNS = bytes.maketrans(bytes(range(8)), bytes([0, 1, 0, 1, 1, 1, 1, 1]))


def groups(program):
    """Capture stable source row intervals in solver order."""
    program._require_numerical_formulation("groups")
    collections = program.constraint_sets
    result, spans = [], []
    start = 0
    for group in sorted(
        collections, key=lambda c: 2 if c.nn else int(not c.leq)
    ):
        result.append((start, group))
        start += len(group)
        spans.append((start, bool(group.leq)))
    if start != program.n_constraints or len(
        {id(g) for _, g in result}
    ) != len(result):
        message = "Unsupported constraint ordering"
        raise ValueError(message)
    return result, spans


def _columns(parts, i, theta=False):
    """Use negative keys for the independent RHS parameter space."""
    data, indices, indptr, _ = parts
    return {
        (-1 - indices[k] if theta else indices[k]): (
            -data[k] if theta else data[k]
        )
        for k in range(indptr[i], indptr[i + 1])
        if data[k]
    }


def _packed(matrix, theta, report):
    """Unpack only surviving rows within the exact arithmetic budget."""
    parts = matrix.views()
    parametric = theta.views() if theta is not None else None
    rows = {}
    for i, code in enumerate(report.reasons):
        if code:
            continue
        terms = _columns(parts, i)
        if parametric is not None:
            terms.update(_columns(parametric, i, True))
        rows[i] = terms, parts[3][i]
    return rows


def _scalar(source, report):
    """Read exposed compatibility rows with their original numeric types."""
    rows = {}
    members = source.cons()
    for i, row in enumerate(members):
        if row.leq != row.parent.leq or row.nn != row.parent.nn:
            message = "Individual row senses differ from their family"
            raise ValueError(message)
        terms: dict = {}
        for key, a in zip(row.P, row.A, strict=True):
            terms[key] = terms.get(key, 0) + a
        for key, a in zip(row.Z, row.F, strict=True):
            terms[-1 - key] = terms.get(-1 - key, 0) - a
        active = {j: a for j, a in terms.items() if a}
        report.nonzeros_before += len(active)
        rows[i] = active, row.B
    return rows


def _bound_rows(matrix, spans, domains, objective):
    """Use the declared column space before solver filtering or reordering."""
    size = len(domains)
    if size > _TERM_BUDGET or (spans and spans[-1][0] > _ROW_BUDGET):
        return matrix.reduce(spans, domains), None
    kinds = domains.translate(_KINDS)
    labels = bytearray()
    for end, leq in spans:
        labels.extend((b"<" if leq else b"=") * (end - len(labels)))
    revision = matrix.formulation(
        (kinds, domains.translate(_SIGNS), bytes([1]) * size),
        None,
        bytes(labels),
        objective[0],
        None,
        -objective[1],
    )
    # Solver export permits rounded doubles. Proofs must use exact operands.
    values = (*objective[0].values(), objective[1])
    exact = all(
        type(v) is float or (type(v) is int and v.bit_length() < _INTEGER_BITS)
        for v in values
    )
    return revision.reduction(), revision if exact else None


def _bounded(source, matrix, spans, report, domains, objective):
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
    (codes, lo, hi), revision = _bound_rows(matrix, spans, domains, objective)
    report.reasons = bytearray(codes)
    return Bounds(array("d", lo), array("d", hi)), revision


def _large(matrix, report, source):
    """Avoid a second Python matrix at solver scale."""
    if matrix is None:
        return False
    report.nonzeros_before = len(matrix.views()[0])
    return (
        source.n_constraints > _ROW_BUDGET
        or report.nonzeros_before > _TERM_BUDGET
        or source.n_variables > _TERM_BUDGET
    )


def _check(rows):
    """Reject nonfinite affine data before recording any model history."""
    if any(
        not isfinite(value)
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
        or (
            source.n_constraints <= _ROW_BUDGET
            and len(domains) <= _TERM_BUDGET
        )
        or not all(_compilable(c) for c in source.constraint_sets)
    ):
        return None
    groups = _ordered_sets(source.constraint_sets)
    try:
        buffers, report.nonzeros_before = SparseRows.scan(
            [c.function._native_batch for c in groups],
            [bool(c.leq) for c in groups],
            domains,
        )
    except OverflowError:
        return None
    codes, lower, upper = buffers
    report.reasons = bytearray(codes)
    bounds = Bounds(array("d", lower), array("d", upper))
    return project(source, report, domains, bounds)


def analyze(source, spans, report, domains, *, aggressive: bool = False):
    """Run inexpensive structural checks before optional certificate work."""
    source._require_numerical_formulation("analyze")
    obj = source.active_objective
    objective = ({}, 0) if obj is None else (obj.matrix, -obj.constant)
    _check([objective])
    bounds = _scan(source, domains, report) if aggressive else None
    streamed = bounds is not None
    matrix = revision = None
    if not streamed:
        matrix = compile_program(source, omit_zeros=True)
        bounds, revision = _bounded(
            source, matrix, spans, report, domains, objective
        )
    if streamed or (_large(matrix, report, source) and not source.n_thetas):
        transferred = sum(report.reasons.count(code) for code in (2, 3, 4))
        report.nonzeros_after = report.nonzeros_before - transferred
        report.skipped.append("Detailed algebra work budget")
        return None, bounds, objective
    return _details(
        source, matrix, report, domains, bounds, spans, objective, revision
    )


def _details(
    source, matrix, report, domains, bounds, spans, objective, revision
):
    """Expand only models eligible for detailed proof checks."""
    theta = compile_program(source, theta=True) if source.n_thetas else None
    rows = (
        _packed(matrix, theta, report)
        if matrix is not None
        else _scalar(source, report)
    )
    _check(rows.values())
    if theta is not None:
        report.nonzeros_before += len(theta.views()[0])
    if source.__dict__.get("unit_prices"):
        report.nonzeros_after = sum(len(row[0]) for row in rows.values())
        report.skipped.append("Protected price projection")
        return rows, bounds, objective
    return _simplify(
        source, rows, objective, spans, domains, bounds, report, revision
    )


def _simplify(
    source, rows, objective, spans, domains, bounds, report, revision
):
    """Retain the source row indices until all proofs are complete."""
    equalities: set[int] = set()
    first = 0
    for end, leq in spans:
        if not leq:
            equalities.update(range(first, end))
        first = end
    objective = simplify(
        rows, objective, equalities, domains, bounds, report, revision
    )
    if source.n_thetas:
        _parametric(source, rows, domains, equalities, report)
    if report.substitutions:
        retained = [
            j for j in range(len(domains)) if j not in report.substitutions
        ]
        bounds = bounds.select(retained)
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
    joint = {
        i: (
            {(j if j >= 0 else width - 1 - j): a for j, a in terms.items()},
            rhs,
        )
        for i, (terms, rhs) in rows.items()
    }
    verify_implication(joint, equalities, bounds, report)
    for i in rows.keys() - joint.keys():
        del rows[i]
