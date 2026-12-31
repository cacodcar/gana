# Changelog

All notable changes to this project will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with major releases reserved for fundamental changes to the modeling approach.

## [2.3.0] - 2026-12-31

### Cyclic indexing

Use `p.hour.step(-1, cyclic=True)` to read the previous hour in a periodic
model. At hour zero, each site reads its own final stock. Production and
demand stay at the current hour.

```python
previous = p.stock(p.site, p.hour.step(-1, cyclic=True))
p.balance = p.stock == previous + p.made - p.demand
```

The selected hours define the period. Missing entries stay missing.
Ordinary shifts such as `p.hour - 1` still pad the boundary.

### Solver tolerances and diagnostics

Set `p.tol` to control primal feasibility in HiGHS or Gurobi. Set it to
`None` to restore the solver default. After a deterministic solve or
solution import, use `p.diagnostics()` to inspect row, bound, integrality
and objective discrepancies against the original model.

`NumericalWarning` flags large coefficient ranges and suspicious
residuals. Warnings leave the model and solver settings unchanged.

### Model construction and validation

The Rust core now handles indexed parameter alignment, incremental
registration, affine evaluation and solution validation. These changes
preserve small terms during cancellation and reject results from stale
model revisions.

`as_gana(value)` accepts bound Gana variables and expressions directly.
Other types can provide a `__gana__` hook. Use
`validate_same_program(*expressions)` to check that operands belong to
one program without adding rows.

### Plotting

Use `gana.plotting.interactive` to inspect line, step, bar and scatter
plots or grids in a notebook or a standalone HTML file. Supply named
figures to switch cases or pin a reference and inspect changes at a
shared coordinate. The interactive plotting tutorial compares two
orders after a price change. Existing static exports remain available.

Inspect a two-parameter solution with `interactive(solution.plot())`.
Select either parameter by entering a value or pick a point on the
hatched map. The view lists every region covering the point, including
shared boundaries, and identifies gaps in the plotted solution.

## [2.2.0] - 2026-12-30

### Solution history

Use `Prg(history_limit=2)` to keep the two most recent successful results.
The default keeps every result. Failed solves and rejected imports leave
the retained results unchanged.

Solution IDs stay fixed. After three successes with a limit of two,
`list(p.solutions)` returns `[1, 2]` and `p.n_solutions` is still `3`.
Export a result before it expires. Lowering `p.history_limit` takes effect
immediately. Setting it to `None` keeps future results without restoring
expired ones. Use `p.reuse(solver=True)` separately to share a HiGHS model
across compatible solves.

### Building indexed models

Adding a variable family now registers its domain without revisiting
earlier families. Existing column numbers and saved results stay intact.
Multiplying a shifted variable by a scalar, as in
`0.9 * p.stock(p.hour - 1)`, leaves individual hours unconstructed until
you inspect them.

### Startup and first use

Importing Gana and solving with HiGHS no longer loads the other solvers,
pandas, SciPy, Matplotlib or IPython. The first table, plot or notebook
display now includes the time to load the libraries it uses.

## [2.1.1] - 2026-12-30

### Indexed limits

Comparisons now match variables and parameters by their shared axes even
when the axes appear in a different order. This also applies when you bind
symbolic parameters. If you compared a site-by-hour variable with an
hour-by-site table, solve the model again and check individual sites.
For example, the first site's limits can be 1, 3 and 5, giving a maximum
of 9 where earlier versions gave 6. Both tables total 21.

### HiGHS and reduced models

Gana detects dropped matrix coefficients and rejects finite bounds or
objective coefficients that HiGHS would treat as infinite. Rescale the
affected row or objective and solve again. Rejected coefficient changes
leave the previous reusable model intact. Replacing a variable with a
binary variable after reduction now preserves the original bounds.

### Solutions and history

After an edit or unsuccessful solve, use `current_solution_id` to check
whether the current model has a solution. Earlier results remain available
through `obj(n_sol=i)`, `X[i]` and `export_solution(..., n_sol=i)`.

Gana checks imported decisions against domains, bounds, constraints and
the objective before adding them to history. A large constant offset can
round a saved objective. Gana accounts for that rounding without increasing
the tolerance based on the offset. An imported optimality claim still
comes from the solver that produced the file.

### Release checks

Installed wheels are checked against coordinate and solver regressions.
The Linux release checks also verify nine optimization runs using Linopy
examples, OR-Library warehouse instances and NETLIB linear programs.

## [2.1.0] - 2026-12-25

### Indexed expressions

An hourly input shared by several sites keeps its current hour when you
combine it with the previous hour's stock. Summing over sites counts the
input once per site. If you shift an expression twice, positions lost at
either boundary stay empty.

The Rust engine now matches shared axes, expands lower-rank terms and
groups shifted rows for summation. It also applies the same pairing rule
to packed and individual rows. The Python indexing syntax is unchanged.


## [2.0.0] - 2026-12-23

### Rust modeling engine

Gana 2.0 uses one Rust model to evaluate expressions, export matrices and
prepare solver inputs. You write the program in Python. The Rust engine,
`gana-core`, stores the numerical declarations, binds symbolic inputs and
compiles the sparse matrices. You can also use `gana-core` independently
of Python.

When you edit a constraint, the next evaluation, export and solve all use
the same accepted version of the model. If Gana rejects the edit, the
previous model and its solutions remain available.

For example, doubling the coefficient of `x` in `2 * x <= 8` halves the
maximum. The `|=` operator updates the named constraint. Gana warns before
replacing the row and keeps both results.

```python
from gana import Prg, V, sup

p = Prg()
p.x = V()
p.cap = 2 * p.x <= 8
p.goal = sup(p.x)

with p.reuse(solver=True):
    p.opt()
    p.cap |= 4 * p.x <= 8
    p.opt()

print(p.obj(n_sol=0), p.obj())  # 4.0 2.0
```

### Performance improvements

- **Solver transfer.** Rust packs sparse coefficients, bounds and costs.
  Gana passes eligible models directly to HiGHS in memory, including
  objectives that minimize a single registered variable. Other HiGHS
  models use a temporary MPS file.
- **Repeated solves.** `with p.reuse():` reuses the compiled constraint
  matrix while reading the current objective and bounds for each solve.
  Each solve gets its own solver model.
- **Incremental updates.** `with p.reuse(solver=True):` also lets Gana
  update costs, objective offsets, bounds and small batches of coefficients
  in place on a compatible HiGHS model. Structural changes can require a
  reload. The block keeps every successful solution and the latest solver
  model. Set `keep_formulations=True` to retain separate solver models
  and disable in-place updates.
- **Indexed expressions.** Rust retains intermediate coordinates in nested
  sparse sums. Scalar operations on nonconsecutive selections reuse member
  IDs and solver columns. Indexed products read parameter factors without
  building an expression per coordinate. Solutions share repeated labels.

In `benchmarks/highs_updates.py`, all six single-site edits reused one
HiGHS model. The benchmark checks all 24,000 decisions after each solve
and verifies the objective history.

### New capabilities

#### Parameters and variables

- Build a numerical copy of a symbolic program with `m.instantiate(p=3)`.
  Gana binds the parameter in the expressions that use it and leaves the
  original program symbolic.
- Declare bounds on a shared axis. In
  `m.x = V(m.day, m.h, ub=m.hourly_limit)`, Gana matches each limit by hour
  and records the captured values in `m.x_ub`. Lower bounds use `lb` and
  `m.x_lb`. Update these rows explicitly after growing a family or changing
  the data.
- Use a registered symbolic parameter as a bound. With
  `m.flow = V(m.h, ub=m.cap)`, Gana checks the numerical domain when
  you call `m.instantiate(cap=[4, 0, 7])`.
- Keep an inactive period in a balance with
  `m.flow = V(m.h, enabled=[True, False, True])`. The second column stays
  in place and `m.flow_disabled` fixes it to zero. A disabled decision must
  admit zero. Use `False` to disable the whole family or `m.flow[1].enabled`
  to inspect a switch. Growth preserves existing switches and enables new
  members.

#### Expressions, constraints and objectives

- Sum numerical or symbolic parameters with `sigma(price, hour)`. The
  result keeps the remaining coordinates. You can bind symbolic results
  later. Summing theta values retains their original model columns.
- Pass grouped or named values to `f.eval()` and theta values through
  `mp_values`. Gana supplies fixed theta values automatically.
  `f.simplify()` combines repeated decision columns in a new expression.
- Merge indexed functions and constraints by coordinate with `|=`.
  Existing keys keep their positions. New keys follow in input order.
  Gana warns before replacing an existing value or row.
- Use a number or parameter as a feasibility objective.
  `p.goal = inf(P(_=[2, 5]))` reports `[2, 5]` after a feasible solve.
  Use `sigma` to request a scalar total.

### Property-based testing with Hypothesis

Gana 2.0 defines **47 modeling contracts** across nine areas of the
language, from indexing to solution recovery. Each contract states a
property that future changes must preserve. Hypothesis generates models
and sequences of operations to test those properties.

- **Sparse sums.** In `sigma(2 * x + 1, hour) <= 7`, how many times
  should Gana count the constant? A site with two active hours has
  `2*a + 2*b <= 5`. A site with one has `2*c <= 6`. The tests vary
  which hours are present and check both dense and sparse matrices
  against independently computed rows.
- **Edits and solution history.** A stateful test changes supplier
  prices, creates objectives and places orders in different sequences.
  After each step, it checks that every objective retains the prices
  it captured and every saved order retains its original quantities.
- **Solution recovery.** For small mixed-integer programs, the tests
  enumerate candidate optima and check that a solution recovered after
  `crumple()` satisfies the original constraints and attains that optimum.

When a property fails, Hypothesis tries to reduce the failure to a small
counterexample. Contributors can keep it as an `@example` regression and
extend the property as the language evolves.

Standard pytest runs the regression cases. From the repository root,
run `python -m tests.contracts -q` to include the acceptance cases, or
add `-k s03` to focus on sparse sums.

### Breaking changes

#### Imports

- Removed the empty `gana.shapes` package and `gana.operators.convolution`
  module. Remove any imports of these placeholders.

#### Solving and reading results

- **Maximization.** Read the declared maximum directly with `p.obj()`.
  Remove any sign reversal previously used for `sup`. Solver matrices
  and MPS files still use minimization. Objectives capture coefficients
  when you build them.
- **Solution history.** Each objective's `X` maps successful solution
  numbers to declared values. Use `p.obj(n_sol=0)` for the first result
  and `p.obj()` for the latest successful one. A failed solve updates
  `p.status` and preserves the last result. Unknown solver names raise
  `ValueError`.
- **Solution files.** New JSON files use version 2. Imports check ordered
  decision coordinates, objective sense and vector values. Version 1
  remains positional and requires matching declarations.
- **MPS files.** HiGHS no longer saves an MPS file by default. Use
  `p.opt(mps=True)` to keep the file and the row and column names in
  HiGHS. Explicit `p.mps()` exports and Gurobi solves are unchanged.
- **Parametric models.** Deterministic exports reject unresolved theta
  dependence. Use `solve()` for policies. Fixed parameters keep their
  positions in point queries.

#### Declaring and editing a program

- Gana rejects duplicate family declarations by default. Use
  `m.x |= V(m.east)` to add coordinates, even without `mutable=True`.
  Use `Prg(overwrite=True)` to replace a whole family of the same kind.
  Rebuild dependencies after replacing a variable or theta. Gana rejects
  a shrink that would move another family's columns.
- Declaration names and generated index members cannot shadow program
  methods, properties or counters. For example, use `m.production` for a
  variable and keep `m.output()` available to display solutions.
- Coefficients, column IDs, right-hand sides, objective values, relation
  flags and reduced bounds are read-only. Change a single site's cap with
  `p.cap |= 4 * p.x(p.north) <= 11`. Edit a declared upper bound with
  `p.x_ub |= p.x <= 4`. Assign `p.cost = inf(3 * p.x + 1)` to activate a
  new objective. Earlier solutions retain their values.
- Selections follow a named coordinate merge. Derived expressions and
  objectives keep their captured inputs. Exported SciPy matrices are
  independent copies.

#### Parameters, domains and bounds

- Declare an abstract parameter with `m.price = P(m.hour, sym=True)`.
  Supply the full set of values later with
  `m.price.instantiate(_=[2, 3])` in place or
  `copy = m.instantiate(price=[2, 3])` for a separate program. Expressions
  that depend on other symbols remain pending until you bind them.
- Numerical parameters reject strings and nonfinite values. A failed
  batch leaves all values intact. Arithmetic retains the coordinates of
  constant results, including cancellations and powers of zero.
- Parameter comparisons broadcast scalars and require equal lengths for
  collections. Use `p != q` to detect any difference, `p.is_all_ne(q)`
  to require every pair to differ, or `p.is_any_neg()` to check signs.
- Pass one Boolean to each of `nn`, `itg` and `bnr`. Omit `nn` to let a
  lower bound replace the default zero. Gana checks that each interval
  admits a value of the declared kind before assigning columns.
- Use shared axes for indexed parameter bounds. A positional vector must
  cover every retained member. Only a scalar broadcasts without an axis.
  Gana rejects integer endpoints that would round during conversion to
  solver coefficients.
- Scaling, dividing or negating a theta retains its original columns.
  Use `t.scaled_bounds(k)`, `t.scaled_bounds(k, divide=True)` or
  `t.negated_bounds()` to create independent intervals.

#### Expressions and constraints

- When an axis occurs twice, specify which occurrence to sum. For a flow
  indexed by origin and destination on the same set, use
  `sigma(flow, site, position=0)` for incoming flow and `position=1` for
  outgoing flow. A missing or ambiguous axis raises `ValueError`.
- For sparse subtotals, select the same members for the parameter or theta
  bound. Gana matches reordered members by coordinate and rejects missing
  or extra named groups before registering rows.
- Bind a repeated decision once in `row.eval()`. Affine evaluation accepts
  integers, floats, fractions and real NumPy scalars. Custom arithmetic
  overrides raise `TypeError`. Affine scales reject missing, Boolean and
  nonfinite values.
- Write separate constraints with `<=`, `>=` or `==`. Strict inequalities,
  comparisons with `None` and truth tests such as `0 <= x <= 5` raise an
  error. Omit an unwanted bound.
- Multiplying or dividing a relation by a negative number preserves the
  feasible set. For example, `(x <= 3) * -2` means `-2*x >= -6`. To scale
  the residual without reversing the comparison, write `-2*c.function <= 0`.
  Whole-constraint scales must be finite and nonzero. Gana checks symbolic
  factors on instantiation. A zero coefficient inside an expression remains
  valid, so `0*x >= 1` now correctly makes the program infeasible.

### Fixes

- Copying a program after inspecting a sparse subtotal preserves the
  remaining rows even when they share the same decision family.
- Literal factors and offsets in sparse sums apply once per retained
  coordinate. Shared axes match the intended owner even when transposed.
  A missing group generates no row and a complete empty sum equals zero.
- Set algebra uses registered names for numeric and string index members.
  An expression derived with a unit factor or zero shift keeps its original
  coefficients when the source changes.
- Replacing one name of a shared constraint or function preserves the
  other declaration. Reading a coefficient matrix before an edit no
  longer leaves stale coefficients on the next solve.
- `recover()` accepts a restored objective when its zero offset changes
  between `0`, `0.0` and `-0.0`. Changes to coefficients, nonzero offsets
  or bounds still invalidate recovery.

### Citation

Use [CITATION.cff](https://github.com/cacodcar/gana/blob/2.0.0/CITATION.cff) to cite Gana 2.0.0 in your research.

### License

Gana 2.0.0 uses the Mozilla Public License 2.0 (MPL-2.0).
Earlier MIT releases retain their original terms.

## [1.9.0] - 2026-12-18

### Breaking changes
- Replace `row(a, b)` with `grid([a, b])` and `column(a, b)` with
  `grid([a], [b])`. For a list of rows, replace `grid(rows)` with
  `grid(*rows)`.
- Replace `fig.show()` with `fig.display()` for plots and grids.
  Mathematical `show()` is unchanged.
- Use Energia 2.4.0 with Gana 1.9.0. If you use Energia 2.3.0, pin
  `gana==1.8.0` until you upgrade Energia.
- Use the original model variables to look up point values, functions and
  equations. These results are mutable mappings keyed by variable identity.
  A same-named variable from another model no longer retrieves a value.

### Added
- Support CPython 3.15 on Linux, Windows and Apple silicon with the existing
  stable-ABI wheels. Intel Macs still require Python 3.12 or 3.13.
- Inspect critical region constraints, decision functions and equations in
  Gana. Use `solution.at(*theta)` to evaluate without recording history.
- Plot one-parameter responses and two-parameter maps with patterned fills.
  A final plot expression displays once in a notebook.

### Changed
- Register index sets and their members without repeatedly scanning earlier
  names. Shared members retain their identity and declaration order.
- Reuse frozen ordered axes when taking parameter snapshots. Scaling an
  affine sum no longer creates every member of an untouched ordered axis.
- Compare model construction time, peak memory and formulation results
  against the base branch on pull requests.

### Fixed
- Group subtracted expressions in region text and recover unique decisions
  from full-rank equalities when the feasible parameter domain is nonempty.
- Evaluate solved critical regions in Gana. Flat, row and column parameter
  vectors now yield the same decision column and objective. Preserve the
  full precision of region inequalities and decision functions.
- Evaluate and plot programs saved with raw PPOPT regions using their
  original objective and parameter domain.
- Multiply, divide by a scalar or negate a shifted variable in an inventory
  balance. For example, `stock(day - 2) / 2` and `0.5 * stock(day - 2)`
  now give the same rows. Missing neighbors contribute zero while other
  terms keep their period values.
- Record each multiparametric formulation once. Reject integer and binary
  decisions before converting a continuous multiparametric LP.
- Keep all output positions when shifting and summing indexed expressions,
  including shifts as long as the index or longer.
- Recover solved values for balances with missing neighbors and generate
  labels for `sigma()` rows in `make_df(longname=True)` without recursion.
- Include constants in affine evaluation and return solution histories for
  compact sums. Reject mismatched row and term counts.

## [1.8.0] - 2026-12-17

### Added
- Write and display symbolic formulations with `P(sym=True)`, `gana.syms`, `show()` and `latex()`. To solve a model, build it with numerical parameters. Assigning values to symbolic parameters keeps the formulation display-only.
- `Prg.crumple(aggressive=True)` can eliminate fixed and redundant decision families in large deterministic models. `crumple()` keeps the 1.7.0 reduction rules. Both modes use compact model construction.
- `gana.isolated.solve_gurobi(factory, path)` runs model construction and optimization in separate processes. Load the resulting JSON file into a matching program with `import_solution()`.

### Changed
- Store uniform bounds and repeated affine rows compactly. Release temporary sparse data before Gurobi starts optimization.

### Fixed
- Apply indexed numerical weights to the corresponding coordinates after summation or selection. For example, in `w * sigma(x, hour)` with `x` indexed by arc, day and hour, each arc now receives the same sequence of day weights. Recheck results from earlier versions if you used compact weights across multiple axes.
- Keep comparisons of individual variable members with zero on the native export path. Adding these bounds to a native model no longer forces the entire program through the Python MPS writer.

## [1.7.0] - 2026-12-12

### Added
- `Prg.crumple()` returns a reduced affine program and stores it in the original program's formulation history. Inspect `crumple_report` to see which rows, bounds and variables changed. After solving, call `recover()` on the reduced program to restore the original decision values.
- `gana.isolated.solve_highs(factory, path)` runs model construction and optimization in separate processes so the builder releases its memory before HiGHS starts. Import the resulting JSON file into a matching program with `import_solution()`.

### Changed
- Reduce memory use during model construction and MPS export by packing affine expressions and compiling directly into compressed sparse rows.
- Release sparse export buffers before HiGHS reads the MPS file in `opt()`. Isolated solves can pass sparse numeric data directly to HiGHS and restore decision names after solving.
- Share stored solution values across native histories, build labels and plotting coordinates on demand, and stream version 1 JSON exports.

## [1.6.0] - 2026-11-22

### Added
- Expose read-only indexed snapshots and accept detached `Series` records from downstream domain adapters. Preserve coordinate identities, selected results and unit compatibility in composed figures.
- Add reusable line, scatter, grouped/stacked bar, band, error-bar and area plots through element methods, program methods and numerical-array functions in `gana.plotting`.
- Compose plot descriptions with `+`, arrange explicit panels, inspect plotted data and export PDF/SVG/PNG with bundled typography and patterned profiles.
- Preserve index identities with right-to-left axis defaults and default-on `gana.plotting.CHECK_INDICES` validation. Select variable histories explicitly with `n_sol`.

### Changed
- Validate the stable-ABI wheels on CPython 3.14 in addition to 3.12 and 3.13
  wherever the runtime dependency stack supplies compatible binary wheels.
- Preserve explicit export settings, including editable SVG text.
- Use open top/right axes, borderless translucent legends and distinct line styles for grayscale readability. Patterned keys retain their individual boxes; interval keys show a path without connecting the observations.
- Element `line()` and `bar()` return plot descriptions for explicit `.show()` or `.render()` calls. Legacy `draw()` entry points retain immediate rendering through the common renderer, without resetting global Matplotlib settings.

## [1.5.0] - 2026-11-20

### Changed
- Use HiGHS by default for deterministic `program.opt()` calls and include `highspy>=1.11` in the base installation. Select Gurobi explicitly with `program.opt(using="gurobi")`; multiparametric `program.solve()` is unchanged.
- Retain the named `.mps` export when optimizing with HiGHS, preserving the previous default solver's file output.

## [1.4.0] - 2026-11-20

### Added
- Install `gana[highs]` and select `program.opt(using="highs")` for deterministic LP and MILP models. HiGHS results support the existing solution history and JSON export.

## [1.3.1] - 2026-11-19

### Fixed
- Use absolute image URLs so the Gana logo loads on PyPI.

## [1.3.0] - 2026-11-19

### Added
- `Prg.export_solution(path, *, n_sol=None)` writes a stored deterministic result to a versioned JSON file. It exports the latest result by default and accepts a zero-based index for earlier results.
- `Prg.import_solution(path)` reads the new format and verifies that the formulation matches before loading the result. Existing JSON and pickle imports remain supported.

### Changed
- The API docs now show modeling operators and runnable examples. The docs theme follows the reader's system setting until they choose Light or Dark.

## [1.2.0] - 2026-11-18

### Added
- `Prg.add_price(account, quantity, price)` defines a unit-price calculation for a continuous multiparametric LP. PPOPT receives parameter-dependent objective coefficients and returns critical regions over the price domain. `Prg.eval()` recovers individual and aggregated accounts at the supplied prices.
- Scalar prices can be shared across quantities, and indexed prices can vary by coordinate. Deterministic export and unsupported price-dependent constraint matrices raise an explicit error.

## [1.1.0] - 2026-10-25

### Added
- Rust-backed model storage, affine expression handling, and sparse matrix compilation.
- Native MPS export, bulk Gurobi model construction, and shared solution histories.
- Reproducible Python and Rust quality checks, coverage reports, and profiling tools.
- Light and dark documentation themes.

### Changed
- Require the native extension, `gana._native`, while preserving the Python modeling API.
- Build Python distributions with Maturin. Compatible wheels include the extension;
  source installations require Rust/Cargo 1.88 or newer and a platform linker.
- Remove Python backend selection. Leave `GANA_BACKEND` unset; the legacy
  `rust-parameters` value remains an alias.
- Update installation instructions and native implementation documentation.

### Fixed
- Preserve mutable model identities and relationships during lazy projection,
  compatibility replay, and serialization.
- Repair runtime type-alias introspection for documentation generation.
- Fix Windows portability in profiling and native quality tools.

## [1.0.14] - 2026-07-11

### Fixed:
- Dummy indices for parameter sets create maps now

## [1.0.13] - 2026-04-17

### Fixed 
- Indexing of variables with stepped indexes, e.g. i, j-1

### Changed
- Any object with a __str__ implemented can be used as element in I


## [1.0.12] - 2026-05-13

### Fixed
- Length of variable set

## [1.0.11] - 2026-05-13

### Changed 
- Create a base element object

## [1.0.10] - 2026-03-11

### Fixed
- .mps generation scheme, formulates larger problems

### New 
- .import_solution() allows importing JSON or pickle solution files


## [1.0.9] - 2025-11-12
### Fixed
- Printing errors


## [1.0.8] - 2025-11-4
### Changed
- Made a common plotting utility

### New 
- .line(), .bar() for bar plots and line plots
- Parameter sets can be plotted as well.


## [1.0.7] - 2025-11-1
### Fixed 
- Printing error with function indices

## [1.0.6] - 2025-10-29
### Changed
- Cleaner sigma and birth functions

## [1.0.5] - 2025-10-27
### Changed
- .latex (and .show()) to make variables upright bold and parameters upright
- Improved logging using decorators 

### Fixed 
- Printing errors when element names have underscores 


## [1.0.4] - 2025-10-22
### Changed
- sol() to output() to avoid conflict with solution
- made Prg hashing inheritable 

## [1.0.3] - 2025-10-20
### Changed
- Use logging instead of print
- X | None instead of Optional[X] 

