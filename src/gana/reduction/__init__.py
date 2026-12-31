"""Lossless reduction of affine Gana programs."""

from time import perf_counter

from .analysis import analyze, groups
from .bounds import attach
from .build import rebuild
from .report import Report
from .schema import declarations, flags


def reduce_program(source, model, *, aggressive: bool = False):
    """Build the child privately. Registration is the final commit point."""
    source._require_numerical_formulation("reduce_program")
    start = perf_counter()
    families, spans = groups(source)
    report = Report(
        source.name, source.n_variables, bytearray(source.n_constraints)
    )
    report.previous = source.__dict__.get("crumple_report")
    if report.previous is not None:
        report.previous.validate(source)
    domains = flags(source)
    owner = vars(source)["_numerical_model"]
    generation = owner.generation
    rows, bounds, objective = analyze(
        source, spans, report, domains, aggressive=aggressive
    )
    # An external certificate proposal may have re-entered the public API.
    if (
        owner is not vars(source).get("_numerical_model")
        or generation != owner.generation
    ):
        message = "Source formulation changed during reduction"
        raise ValueError(message)
    child = model(
        source.name + "_crumpled",
        source.tol,
        source.canonical,
        source.tag,
        history_limit=source.history_limit,
    )
    memo = declarations(source, child, report)
    if bounds is not None:
        attach(child, bounds)
    rebuild(source, child, report, memo, families, rows, objective)
    if (
        child.n_constraints != report.rows_after
        or child.n_variables != report.columns_after
    ):
        message = "Inconsistent reduction dimensions"
        raise ValueError(message)
    report.seal(child, rows is None)
    child.crumple_report = report
    report.elapsed = perf_counter() - start
    return child
