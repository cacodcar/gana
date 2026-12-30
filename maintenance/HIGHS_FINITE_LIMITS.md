# Finite limits at the HiGHS infinity threshold

HiGHS may treat a finite row or column limit as infinite when its magnitude
reaches the configured `infinite_bound`. Gana rejects these inputs before
submitting a sparse model, changing bounds in a reusable model, or loading a
Gana MPS file. Intentionally unbounded endpoints remain valid. The threshold
comes from the active solver, including options supplied to isolated solves.

For example, maximizing x subject to 10¹⁰ x ≤ 10²⁰ and x ≤ 2 × 10¹⁰
can yield 2 × 10¹⁰ if the first limit disappears. Divide the first row by
10¹⁰ to obtain x ≤ 10¹⁰ and solve again. Scale every coefficient in the row
together with its right-hand side. Check the resulting coefficients against
the solver's small-coefficient threshold too.

Review earlier results with large finite limits against the original
constraints. A previous successful solution remains available in history
after a rejected solve. It belongs to its earlier formulation.

## Costs and matrix edits

The active `infinite_cost` applies to objective coefficients, independently
of `infinite_bound`. If maximizing `1e20 * x` reaches this threshold, divide
the entire objective by a positive scale factor and convert reported costs
back to the original units. The constant offset is separate from column
costs.

Before applying a batch of edits to a reusable model, Gana also checks
nonzero matrix entries against the active `small_matrix_value` and
`large_matrix_value`. The magnitude must lie strictly between the two.
An explicit zero can still remove an entry. Correct rejected edits and
solve again before relying on a current result.

## Verification

- `tests/solver_precision_test.py` checks objective and matrix cutoffs,
  rejected edits followed by a repair, and rounded objective imports.

- `tests/highs_finite_limits_test.py` checks both signs around the default
  and a custom threshold, retained files, solver reuse, reduced bounds and
  isolated solves.
- `tests/contracts/equivalence_binary_bounds_test.py` enumerates binary
  choices for 15 intervals and two cost directions in each reduction mode.
  Fixed decisions are eliminated. Reintroducing the same name requires a
  rebuild from the original program.
