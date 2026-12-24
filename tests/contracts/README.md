# Gana contract tests

Run the entire specification from the repository root in the development
environment.

```sh
python -m tests.contracts -q --tb=short
```

The command uses pytest, includes both sets of files below and returns
pytest's exit code. Each contract number in the terminal report links a
mathematical requirement to the tests that exercise it. A joint property
counts once for each contract in its name. Use pytest's last line for the
total. One parametrized case can run many Hypothesis examples.

| Command | Scope |
| --- | --- |
| `python -m pytest tests/contracts -q` | The regression checks collected by the normal repository suite in `*_test.py`. |
| `python -m tests.contracts -q -k v2_` | Acceptance cases in `v2_*.py`, including known failures and controls on the same inputs. |
| `python -m tests.contracts -q -k 'm01 or m03'` | Program registration, ownership and updates. |
| `python -m tests.contracts -q -k 's03_sparse_optimum' -x` | The sparse two-site optimum with one missing group. |
| `python -m tests.contracts -q -k f03 --hypothesis-show-statistics` | Read-only rows, selections and named edits, with generation statistics. |
| `python -m tests.contracts -q --hypothesis-seed=20260928 --junitxml=contracts.xml` | Reproducible comparison using the repository quality seed. |

The 2.0 cases run as ordinary assertions in the complete suite. A failure
is a development task. Some cases fail at the same missing API before
reaching their numerical checks. Use the first failed assertion and the
smallest input to identify the next change. Run the complete contract
again after the fix. Once a behavior passes across seeds, its cases can
join the regression files with the same oracle and inputs.

## Reading a counterexample

For a sparse variable with North in hours 0 and 1 and South only in hour
1, let each site's limit be the sum of `2*x + 1` over its retained hours.
At a limit of 7 the rows are `2a + 2b <= 5` and `2c <= 6`. The maximum of
`a` is 2.5. Check the retained keys and the two rows before investigating
the solver. The same inputs expressed with scalar parameters provide a
control. Both paths must agree with the independently counted terms.

The finite grids include 64 ordered arithmetic cells, 90 relation
scalings, 63 nonempty masks for each of seven sparse expressions, 392
shared-site constructions, 72 matrix permutations and 24 deterministic
models in two reduction modes. The two-batch index grid has 507
combinations. Each loop stops on its first failing assertion. Only a
completed loop verifies every combination.

Hypothesis explores additional sizes, values, shifts, sparse layouts,
expression groupings and edit sequences. Every generated example starts
with a new model. The procurement state machine also compares stored
answers after each action. Exact comparisons use small integers and
binary fractions. Solver checks allow numerical error where needed and
accept any optimum satisfying the original problem.

Use `GANA_EXAMPLES=100 python -m tests.contracts -k p05` for a deeper run.
The default budget is 24. Selected solver properties use smaller budgets
and the state machine takes up to 12 steps per example. Exhaustive grids
and explicit examples are independent of that budget. Keep the printed
reproduction blob for the installed Hypothesis version. Add a small
`@example` to preserve a new counterexample across versions.

## Contract map

| Group | Checks |
| --- | --- |
| I01–I06 | Declaration order, member identity, set algebra, shifts, idempotent growth, products and repeated axes. |
| P01–P07 | Data forms, dimensions, finite values, arithmetic, predicates, alignment, complete instantiation, updates and captured costs. |
| V01–V06 | Sparse columns, integrality, direct bounds, disabled members, selection, interleaved growth, algebra, shifted balances and primal history. |
| T01–T05 | Interval validation, owner identity, shared versus independent coordinates, affine rows, price accounts, fixed coordinates and export guards. |
| F01–F05 | Ordered operand pairs, grouping, cancellation, inspection, named edits, depth and evaluation by distinct member. |
| S01–S04 | Result types, axis identity, repeated roles, sparse groups, padding, empty sums, offsets and factoring. |
| C01–C05 | Normalized residuals, invalid relations, zero rows, derived restrictions, signed scaling, ownership and replacement. |
| O01–O03 | Captured objective, declared sense and offset, scalar or vector constants, unsuccessful attempts and reactivation. |
| M01–M06 | Protected names, ownership, dense and sparse matrices, atomic edits, reduction and recovery, exports, result identity and parametric regions. |

## Interface assumptions

The tests use the 2.0 edit rules. A plain reassignment requires program
overwrite permission. A merge uses `|=` and retains omitted entries.
F03 requires read-only model data. A coordinate selection follows a named
merge. Arithmetic and objective declarations retain the values captured
when built. For example, after `p.cap |= 4 * p.x + 3 <= 11`, the new
residual at 2 is zero. An attempted write to `p.cap[0].A[0]` must raise
`TypeError` before it affects a solve or a saved result.

Where behavior was specified before spelling, the tests exercise
`m.status` for the latest attempt, `p.instantiate(_=...)` and
`m.instantiate(...)` for instantiation, and the proposed `is_any_*` and
`is_all_*` names for numerical predicates. A different final spelling
requires adapting the call while retaining its mathematical checks.
The interchange test targets the successor to positional JSON version 1.
A newer reader must verify coordinate identity before attaching values.

The test extra already contains Hypothesis. Matrix transfer checks use
HiGHS and Gana's LP writer uses Gurobi. Multiparametric tests use the
repository's PPOPT stack. Run with the native extension built and a
working solver installation. For repository validation use
`python tools/quality.py all` in the development environment.
