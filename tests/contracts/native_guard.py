"""Run all numbered contracts with the audited compatibility paths blocked.

Use python -m tests.contracts.native_guard -q --hypothesis-seed=20260928.
A green run covers these entry points only. Native calls are counted to
distinguish exercised paths from code never reached by the contracts.
"""

from collections import Counter
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

from gana import Prg, T, V, _native, inf
from gana.backends.native.algebra import NativeRows
from gana.backends.native.constraints import NativeConstraint
from gana.reduction import Report, exact
from gana.sets import evaluation
from tests import reference_elimination

from . import __main__ as contracts


def _observe(operation, counts):
    """Count successful calls without changing the binding's return type."""

    @wraps(operation)
    def measured(*args, **kwargs):
        result = operation(*args, **kwargs)
        counts[operation.__name__] += 1
        return result

    return measured


def _check_edits_and_query():
    """Require a live numerical edit and a policy query with replay blocked."""
    p = Prg()
    p.x = V()
    p.cap = 3 * p.x - p.x <= 12
    owner = p._numerical_model
    before = owner.generation
    p.cap[0].A[:1] = [4]
    assert owner.generation == before + 1
    assert list(memoryview(owner.latest().buffers()["value"]).cast("d")) == [3]
    assert p.cap.function.eval(2) == -6
    q = Prg()
    q.x = V()
    q.t = T(_=(0, 2))
    q.need = q.x >= q.t
    q.cost = inf(2 * q.x + 3)
    policy = q.solve()
    assert policy.at(1).objective == 5


def main():
    """Use the usual contract files, options, seeds and assertions."""
    paths = (
        (NativeRows, "_replay_rows"),
        (NativeConstraint, "_replay_rows"),
        (evaluation, "_custom"),
        (evaluation, "_custom_columns"),
        (Report, "_custom_values"),
        (reference_elimination, "_wide"),
        (reference_elimination, "_facts"),
        (exact, "_validate"),
    )
    counts = Counter()
    with ExitStack() as stack:
        for owner, name in paths:
            error = AssertionError(f"Unexpected {owner.__name__}.{name}")
            stack.enter_context(patch.object(owner, name, side_effect=error))
        for name in (
            "SavedPolicy",
            "binding_order",
            "combine_terms",
            "column_sums",
            "evaluate_rows",
            "eliminate_rows",
            "fixed_values",
            "orient_value",
        ):
            record = _observe(getattr(_native, name), counts)
            stack.enter_context(patch.object(_native, name, record))
        _check_edits_and_query()
        status = contracts.main()
    if not status:
        required = {"column_sums", "evaluate_rows", "SavedPolicy"}
        assert not required.difference(counts), required.difference(counts)
    print("Observed native calls", dict(counts))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
