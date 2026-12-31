"""Check external solutions against the original rows before publishing."""

from ..backends.native.constraints import row_layout
from ..backends.native.export import _revision


def unique_fields(entries):
    """Reject duplicate JSON names before an earlier value is overwritten."""
    result = {}
    for name, value in entries:
        if name in result:
            message = f"Duplicate solution field {name}"
            raise ValueError(message)
        result[name] = value
    return result


def validate_legacy_json(data):
    """Check the two-field envelope before unpacking untrusted JSON."""
    fields = 2
    if not (
        isinstance(data, list)
        and len(data) == fields
        and isinstance(data[0], (list, dict))
    ):
        message = "Expected [column values, objective] in solution JSON"
        raise ValueError(message)


def validate_import(program, snapshot, values, objective):
    """Validate the original primal point, independent of solver optimality."""
    if program.n_thetas:
        message = "A deterministic solution requires a deterministic program"
        raise ValueError(message)
    if snapshot is not None:
        point = snapshot.normalize(values)
        _revision(snapshot).validate_point(point, objective)
        return point
    point = program._normalize_solution_values(values)
    program._exact_rows().validate_point(
        *exact_inputs(program), point, objective
    )
    return point


def exact_inputs(program):
    """Describe uncompressed domains and costs for original-row checks."""
    limits = vars(program).get("effective_bounds")
    bounds = None if limits is None else (limits.lower, limits.upper)
    goal = program.active_objective
    costs = ({}, 0) if goal is None else (goal.matrix, goal.constant)
    return row_layout(program), program._domain_flags(), bounds, costs
