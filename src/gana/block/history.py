"""Retain successful results by ID, independently of solver formulations."""

from bisect import bisect_right
from itertools import islice

from ..backends.native.results import discard, discard_rows, discard_variables


def set_limit(program, value):
    """Validate before changing a live program or dropping any result."""
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, int):
            message = "history_limit must be a positive integer or None"
            raise TypeError(message)
        if value < 1:
            message = "history_limit must be at least 1"
            raise ValueError(message)
    object.__setattr__(program, "history_limit", value)
    if "solutions" in vars(program):
        _trim(program)


def record(program, result, kind):
    """Commit one result and advance its lifetime ID exactly once."""
    number = program.n_solutions
    program.solutions[number] = result
    program.sol_types[kind].append(number)
    program.n_solutions += 1
    _trim(program)


def _trim(program):
    """Remove only excess IDs, keeping previously exposed containers live."""
    limit = program.history_limit
    if limit is None or len(program.solutions) <= limit:
        return
    expired = tuple(islice(program.solutions, len(program.solutions) - limit))
    for number in expired:
        objective = program._solved_objectives.pop(number, None)
        if objective is not None:
            objective.X.pop(number, None)
    for ids in program.sol_types.values():
        del ids[: bisect_right(ids, expired[-1])]
    for key in (
        "solutions",
        "_solution_records",
        "_saved_vectors",
        "_row_vectors",
        "X",
        "evaluation",
        "n_evaluation",
    ):
        discard(vars(program).get(key), expired)
    discard_variables(program.variable_sets, expired)
    expressions = list(program.function_sets)
    expressions.extend(c.function for c in program.constraint_sets)
    expressions.extend(o.function for o in program.objectives)
    discard_rows(expressions, expired)
