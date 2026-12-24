"""Run the numbered contracts while blocking replay and checking native calls.

Use python -m tests.contracts.native_guard -q --hypothesis-seed=20260928.
Each named check needs its own successful native operations. An unrelated
solve, a fixture, or an earlier parameter choice cannot supply the evidence.
"""

from collections import Counter
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import pytest

from gana import Prg, T, V, _native, inf
from gana.backends.native.algebra import NativeRows
from gana.backends.native.constraints import NativeConstraint
from gana.reduction import exact
from tests import reference_elimination

from . import __main__ as contracts

# Anchor each requirement to an independent mathematical assertion. Python
# owns label identity, set membership, slicing and shifts of the labels. V05
# and S03 separately require native evaluation of the resulting windows.
ROUTES = {
    "i01_declared_order_and_scalar": ("MemberTable.numbered",),
    "i02_shared_members_and_slices": (),
    "i03_stable_set_algebra": (),
    "i04_shift_uses_selected_order": (),
    "i05_all_two_batch_extensions": (),
    "i06_ordered_products_and_atomic_decision_keys": ("MemberTable.key",),
    "p01_scalar_broadcast_and_collection": ("parameter_values",),
    "p02_cartesian_values": ("parameter_data", "MemberTable.lookup"),
    "p03_euclidean_identity_and_distributivity": ("parameter_values",),
    "p04_numerical_relations_and_quantifiers": ("parameter_test",),
    "p04_signs_follow_effective_values": ("NumericPayload.signs",),
    "p05_positional_pairing_and_nested_selection": (
        "NumericPayload.select",
        "NumericSnapshot.select",
    ),
    "p05_s03_s04_weighted_offsets_with_missing_sites": (
        "AffineRows.scale_indexed",
        "AffineRows.sum_sparse",
        "MemberTable.project",
    ),
    "p06_complete_instantiation_matches_numeric_model": ("Bindings.resolve",),
    "p07_sequence_and_map_writes_preserve_snapshots": (
        "NumericPayload.set_many",
        "NumericSnapshot.values",
    ),
    "v01_sparse_registration_keeps_only_requested_keys": ("MemberTable.key",),
    "v02_direct_bounds_match_separate_constraints": ("disabled_positions",),
    "v03_interleaved_growth_keeps_earlier_columns": ("MemberTable.append",),
    "v04_c02_zero_coefficient_keeps_infeasible_row": (
        "AffineRows.combine",
        "Formulation.buffers",
    ),
    "v05_shifted_stock_balance": ("AffineRows.window", "evaluate_rows"),
    "v06_historical_primal_values_are_addressed_by_solution": (
        "MemberTable.solution_list",
    ),
    "t01_exact_and_unbounded_endpoints": ("prepare_bounds",),
    "t02_overlap_preserves_interval_and_identity": (
        "MemberTable.append",
        "MemberTable.bounds",
    ),
    "t03_t04_shared_theta_and_independent_intervals": (
        "AffineRows.combine",
        "SparseRows.dense",
    ),
    "t05_priced_account_recovery": ("price_map", "SavedPolicy.at"),
    "t05_substitute_fixed_price_keep_varying_demand": (
        "fixed_values",
        "SavedPolicy.at",
    ),
    "f01_ordered_pair_closure": ("AffineRows.combine",),
    "f02_f03_f04_grouping_and_occurrences": (
        "AffineRows.combine",
        "column_sums",
    ),
    "f03_selection_follows_source_but_derivation_captures": (
        "AffineRows.select",
        "AffineRows.replace_at",
    ),
    "f03_m03_o03_accepted_scalar_edit": (
        "Model.set_relation",
        "Model.set_goal",
        "Model.projection",
        "Formulation.buffers",
        "evaluate_rows",
    ),
    "f04_deep_chain_preserves_all_occurrences": (
        "AffineRows.combine",
        "evaluate_rows",
    ),
    "f05_scalar_evaluation_needs_no_solution": (
        "combine_terms",
        "evaluate_rows",
    ),
    "s01_parameter_reduction_returns_data": ("AffineRows.parameter_offsets",),
    "s02_repeated_axis_binds_by_position": ("AffineRows.sum_axis",),
    "s03_sparse_optimum": ("AffineRows.sum_sparse",),
    "s03_padded_and_cancelled_groups_remain": (
        "AffineRows.window",
        "AffineRows.sum_axis",
    ),
    "s04_p05_factor_only_invariant_weights": ("AffineRows.scale_indexed",),
    "c01_normalized_residual": ("AffineRows.combine", "SparseRows.rhs"),
    "c02_cancelled_columns_can_be_infeasible": ("Formulation.buffers",),
    "c03_derived_relations_are_separate_restrictions": (
        "AffineRows.combine",
        "SparseRows.dense",
    ),
    "c04_positive_scaling": ("AffineRows.relation_factors",),
    "c05_m03_generated_merge_and_rollback_sequences": (
        "AffineRows.replace_at",
        "Formulation.buffers",
    ),
    "o01_capture_and_declared_sense": ("orient_value",),
    "o02_vector_snapshot_and_history": ("NumericSnapshot.values",),
    "o03_two_solves_one_objective": ("Formulation.buffers",),
    "m01_c05_alias_replacement_is_independent": ("Model.set_relation",),
    "m02_all_column_orders": (
        "Model.projection",
        "SparseRows.dense",
        "SparseRows.rhs",
    ),
    "m03_merge_warning_revision_is_local": ("Model.set_relation",),
    "m03_warning_as_error_preserves_every_view": ("evaluate_rows",),
    "m04_recover_fixed_and_integral_decisions": (
        "Formulation.reduction",
        "Formulation.crumple_with",
        "restore_decisions",
    ),
    "m05_o01_transfer_and_readback": ("Formulation.buffers",),
    "m06_policy_value_at_endpoints_and_kink": (
        "Formulation.project",
        "SavedPolicy.at",
    ),
}


def _case(item):
    return item.name.split("[", 1)[0].removeprefix("test_")


class Routes:
    """A pytest plugin that checks each marked case during its call phase."""

    def __init__(self):
        self.seen = set()
        self.checked = Counter()

    def observe(self, stack):
        """Wrap only the specified bindings, preserving static methods."""
        for path in sorted({p for paths in ROUTES.values() for p in paths}):
            cls, _, name = path.rpartition(".")
            owner = getattr(_native, cls) if cls else _native
            record = self._record(path, getattr(owner, name))
            if isinstance(vars(owner)[name], staticmethod):
                record = staticmethod(record)
            stack.enter_context(patch.object(owner, name, record))

    def _record(self, path, operation):
        @wraps(operation)
        def measured(*args, **kwargs):
            result = operation(*args, **kwargs)
            # Optional native operations can decline an unsupported input.
            if result is not None or path in (
                "NumericPayload.set_many",
                "MemberTable.append",
            ):
                self.seen.add(path)
            return result

        return measured

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items):
        """Fail on stale names before optional -k filtering."""
        missing = set(ROUTES).difference(map(_case, items))
        assert not missing, f"Missing route checks: {sorted(missing)}"
        covered = {c for name in ROUTES for c in contracts.contract_ids(name)}
        assert covered == set(contracts.CONTRACTS)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        """Count a route only if the matching mathematical check passes."""
        self.seen.clear()
        result = yield
        case = _case(item)
        if case in ROUTES:
            missing = set(ROUTES[case]) - self.seen
            assert not missing, f"{item.nodeid} missed {sorted(missing)}"
            self.checked[case] += 1
        return result

    def pytest_terminal_summary(self, terminalreporter):
        terminalreporter.write_sep("-", "Checked routes by pytest case")
        for name, expected in ROUTES.items():
            if name in self.checked:
                path = ", ".join(expected) or "Python labels"
                terminalreporter.write_line(
                    f"{name} ({self.checked[name]})  {path}"
                )


def _check_edits_and_query():
    """Require a live numerical edit and a policy query with replay blocked."""
    p = Prg()
    p.x = V()
    p.cap = 3 * p.x - p.x <= 12
    owner = p._numerical_model
    before = owner.generation
    with pytest.raises(TypeError):
        p.cap[0].A[:1] = [4]
    assert owner.generation == before
    p.cap |= 4 * p.x - p.x <= 12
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
        (reference_elimination, "_wide"),
        (reference_elimination, "_facts"),
        (exact, "_validate"),
    )
    routes = Routes()
    with ExitStack() as stack:
        for owner, name in paths:
            error = AssertionError(f"Unexpected {owner.__name__}.{name}")
            stack.enter_context(patch.object(owner, name, side_effect=error))
        routes.observe(stack)
        _check_edits_and_query()
        return contracts.main(plugins=[routes])


if __name__ == "__main__":
    raise SystemExit(main())
