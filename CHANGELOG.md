# Changelog

All notable changes to this project will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with major releases reserved for fundamental changes to the modeling approach.

## [Unreleased]

## [2.0.0] - Unreleased

### Breaking changes
- HiGHS solves no longer save an MPS file by default. Use `p.opt(mps=True)`
  to retain the file and the row and column names in the HiGHS model.
  Explicit `p.mps()` exports and Gurobi solves keep their existing behavior.

### Added
- Exercise all 47 modeling contracts with Hypothesis. Run
  `python -m tests.contracts -q` to include the 2.0 acceptance cases.
  These track work in progress. Standard pytest runs the regression cases.
- Use `with p.reuse():` to reuse the compiled constraint matrix across
  solves. Each solve reads the current objective and variable bounds and
  keeps its own solver model.
- Use `with p.reuse(solver=True):` to update costs and objective offsets
  in place for compatible HiGHS models. The block keeps every successful
  solution and only its latest solver model. Set `keep_formulations=True`
  to keep separate models and disable in-place updates.

### Changed
- Pass eligible programs directly to HiGHS in memory. This includes
  objectives that minimize one registered variable, such as total spending.
  Other programs use a temporary MPS file.
- Pack sparse solver inputs and encode formulation data in Rust for
  faster model preparation. The version 1 solution file format is unchanged.
- Read parameter factors in indexed products without building an expression
  for each coordinate. Share repeated coordinate labels within a solution.

### Fixed
- `recover()` now accepts a restored objective when its zero offset changes
  between `0`, `0.0` and `-0.0`. Changes to coefficients, nonzero offsets
  or bounds still invalidate recovery.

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

