# Native owner foundation

The current development checkout requires Rust storage for registered P values
and V/T membership. Leave `GANA_BACKEND` unset. The historical value
`rust-parameters` remains an accepted alias; `python`, unknown values and an
explicitly empty setting are rejected. A missing `gana._native` extension gives
installation guidance; dependency and binary-loader errors remain distinct.
Published releases may predate this retirement.

Supported affine batches, Cartesian axis reductions and sparse compilation
run in Rust. Python retains axis identities and irregular coordinate grouping. Public
`sigma`, `inf`, and `sup` calls are unchanged.

## Layout and ownership

```text
crates/gana-core       safe Rust, no Python dependency
  Affine              immutable sparse row batches and bulk arithmetic/reduction
  Membership          optional member-to-row index for a queried constraint batch
  Owner<T>            stable root; replaces its current Payload<T>
  Payload<T>          shared lock + immutable vector version; atomic batch writes
  Snapshot<T>         retained vector version + fixed Selector
  Selector            spans O(1); Cartesian axes O(rank); irregular IDs O(k)
  Coordinates<T>      append-only coordinates and records; fixed shared views
crates/gana-python     PyO3 numeric and symbolic record bindings
src/gana/
  __init__.py              public modeling API
  types.py                 public type aliases
  _native.pyi / _native.*  compiled PyO3 module and its typing interface
  backends/native/
    algebra.py             affine dispatch and captured operands
    constraints.py         registration and sparse compilation
    constraint_rows.py     individual constraint rows and stable identities
    rows.py                individual expression rows and guarded edits
    membership.py          selective variable/constraint bookkeeping
    registry.py            compact constraint replacement and numbering
    render.py              formula display without scalar row construction
    export.py              sparse solver and MPS snapshots
    results.py             result loading and solution history
    theta.py               parametric binding and captured intervals
  indexing/
    coordinates.py         Python axis interning and native coordinate IDs
    ordered.py             ordered axis/member/token collections
    selection.py           skipped, missing and repeated-coordinate containers
    staging.py             constructor Cartesian maps
  storage/
    parameters.py          numeric payloads and sequence/mapping facades
    symbols.py             V/T ownership and program registry spans
    members.py             temporary scalar wrappers and persistent state
  sets/                    public I/P/V/T/F/C/O classes
  block/                   programs and solutions
  operators/               sigma, inf and sup
  utils/                   display, timing and drawing helpers
  shapes/, value/          existing geometry and scalar-value modules
```

The root-level `_native` module remains the compiled extension boundary used by
Maturin. The implementation packages have lightweight initializers so moving
modules does not eagerly load backend adapters or introduce new import cycles.
Public imports such as `from gana import Prg, I, P, V, T, sigma, inf, sup` and the
existing `gana.sets` class paths are unchanged. The internal development modules
formerly named `gana.native_*`, `gana.coordinates`, and `gana.symbol_*` now live
in the subpackages shown above; internal numeric storage is
`gana.storage.parameters`. Persisted objects that name those old internal module
paths require migration; this layout change does not provide a legacy unpickler.

No addresses into growable vectors escape. Snapshots keep data alive through
`Arc`; writes copy the vector only when a snapshot shares it. Each payload has a
local version counter. Python inputs are converted before Rust acquires a lock.
The core forbids unsafe Rust. Dependency unsafe code is outside that guarantee.
Bindings currently retain the GIL; free-threaded Python is not a validated target.

The Python facades share one authoritative numeric payload. `._` positional
writes and `.map.update()` validate entire batches before changing either view.
Length-changing edits, deletion, raw reordering and container replacement raise
an actionable error. Supported program assignment still handles growth and
replacement; old retained facades remain detached and editable. Partial P
selections keep their captured values and detach on their first local write.
`list`, `dict`, `.copy()`, and NumPy conversions explicitly materialize copies.
Direct `._` and `.map` display uses list/dictionary formatting in both Python
and notebooks. Native previews show at most ten entries, followed by `...` when
entries remain. Previewing does not export the full numeric buffer or create
all symbolic children; only the displayed symbolic members may gain metadata.
The preview follows the view's order and current values without caching its text.
Unregistered P declarations retain the permissive staging containers needed for
legacy validation. Program tokens remain Python objects with no owning backref.

P/V/T share native coordinate lookup and selector machinery. Python retains one
intern table of axis objects per owner, rather than a tuple dictionary per
selection. Full V copies freeze membership in O(1). Public selections freeze and
encode each requested axis, then cross the native boundary once. Rectangular
owners are recognized at registration; their selections retain separate axis
selectors instead of expanding Cartesian coordinates. Regular strides, reversal
and compatible nested products retain O(rank) native selector storage. Irregular
axis orders retain O(sum of axis lengths) IDs. Python axis normalization still
takes O(sum of axis lengths), and constructing an `I` slice retains its existing
Python index list. This does **not** make all public slicing constant-time.

Unions of products and grown domains use native coordinate lookup, preserving
registration order and fixed view membership. This fallback still enumerates
the requested product in Rust, with O(k) temporary IDs; irregular selections
retain an O(k) inverse lookup to avoid quadratic nested mapping access. Parameter
snapshots compose the same selectors against their captured value version, and
detach on local writes without changing their owner or earlier snapshots.

Skipped, missing and repeated coordinates use lazy compatibility containers.
V retains missing tuple keys with None values; P collapses skipped keys to None
and raises for other missing keys; T omits skipped keys from its map and raises
for other missing keys. Their lists keep all requested slots. Construction and
membership checks do not instantiate scalar symbols. Explicit reads create only
the requested members; a container edit materializes that legacy list or dict,
preserving their historically independent mutation semantics. These exceptional
containers use the compatibility algebra path when consumed by operations.

A tiny snapshot may retain a large underlying version. Native
`reserved_bytes` counts vector capacity only, excluding locks, selectors and
allocator overhead. Do not treat tracemalloc alone as native memory usage.

V/T registration and supported growth create native records without scalar
Python children. Ordinary T interval tuples now validate and encode in batches
through Rust.
Exact Python integer ordering and integer endpoint text are preserved; NaN and
overflow errors retain their validation order. Tuple/numeric subclasses and
existing T members use the Python fallback in row order. T subclasses retain
their validation overrides. Validation runs again after declaration edits;
neither validation results nor encoded batches are cached across operations.
All conversion finishes before native coordinate mutation or locking.
Built-in endpoints now enter a short-lived immutable native buffer directly,
without Python endpoint/row encoding tuples. Coordinate records share those
native intervals until the temporary buffer is released; later bound writes
replace records and cannot change another owner's shared interval. Legacy
encoded inputs remain accepted for serialization and existing native callers.
Within an exact staging list, consecutive occurrences of the same built-in
interval tuple share one native allocation. Reuse keeps only the previous
tuple alive during preparation and leaves no Python references in the result.
It borrows the last stored native interval and increments its reference count
only when another row actually shares it.
Distinct tuples retain their own encodings, including endpoint types and
signed zero. Custom conversions clear reuse and run for every row; arbitrary
iterators keep per-row conversion because their steps can change conversion
settings. The sharing state disappears at the end of each preparation call.

Program registries retain owner spans in global column order,
including interleaved growth. Root facades remain live; selections have fixed
membership. A weak cache reuses every live scalar wrapper. IDs from `id()` are
only comparable while those wrappers are alive; stable model IDs remain `.n`
and owner-local `.pos`. Mutable Python metadata (including solution dictionaries)
is allocated on first access and retained separately so wrapper collection does
not discard it. Explicit full materialization therefore still has a real cost.

Theta endpoints use integer decimal text or floating-point records, preserving
arbitrary integer precision. Endpoint writes validate the whole interval before
commit. Bounds transformations can read native intervals without filling scalar
wrappers. Raw symbolic container replacement, reordering and structural edits
are rejected; mutable program assignment remains the growth interface.

## Bulk affine operations

Registered native variables/selections and numerical parameters support batch
addition, subtraction, scaling and `sigma` reductions. Expressions capture
parameter values and fixed variable membership, so later writes or growth do
not change previously constructed rows. Duplicate columns accumulate in
encounter order. Legacy scalar expressions and unsupported numeric cases use
the existing Python path.

Multiplication by an indexed numerical parameter follows the surviving
coordinates of a variable or affine expression. For example, if `x` has axes
`(arc, day, hour)`, then `w * sigma(x, hour)` with `w` indexed by `day` uses
the same day weights for each arc. With two arcs and day weights `[3, 1]`,
the four rows receive `[3, 1, 3, 1]`. This applies to both the coefficients
and the constant of each row, including selected or reordered rows.

A one-value parameter scales all rows. An extra singleton parameter axis
contributes one fixed coordinate. Unrelated domains keep consecutive
repetition. A positional replacement such as `(row, day)` for `(arc, day)`
must preserve the shared day coordinates in order. Missing coordinates,
ambiguous repeated axes and permutations of partially matched axes raise
`ValueError`. Identical repeated axes pair by slot.

Full Cartesian products use per-axis strides and offsets in the native
compiler. Sparse selections map the actual retained keys. Scalar inspection
and compatibility replay use the same captured correspondence.

Native expressions remain instances of `F`. Named expression registration and
scalar objectives retain native rows without filling variable or expression
children. Integer indexing constructs only the requested scalar expression
and its scalar operands. Slices return ordinary lists of the requested rows;
iteration constructs rows as they are consumed. Selections share the source's
row objects, including repeated coordinates and registration numbers. Each
expression retains the rows already requested; untouched siblings remain in
native storage. A reduction row constructs its own terms, whose count may be
large even when the reduction has only one output row.

For a direct product such as `cost * flow`, reading `expression.one`
returns the captured parameter without constructing the variable's scalar
members. Repeated reads return the same editable parameter. Its values are
separate from the coefficients used to replay earlier arithmetic. Grouped
variable selections and expressions that need a different first operand
retain ordinary compatibility replay.

Projected rows remain instances of `F`. Their mutable list and dictionary
fields use subclasses that promote the graph to its ordinary compatibility
representation before a mutation. This preserves existing dependent snapshots,
escaped row/container identities, and shared selection edits. Attribute writes,
explicit full-container access (`._`, `.map`, collection matrices), and
serialization of exposed rows also use compatibility replay. This change
optimizes reads; the first mutable edit can still allocate the complete graph.
Saved solution values are restored for the requested row in the original
arithmetic order, using captured solve-time values.
Plain text, ordinary notebook display, LaTeX and long names use transient
formula metadata instead of reconstructing every scalar expression row. They
reuse the existing normalization and formatters. Already exposed Python rows
remain authoritative. Display retains no persistent expression or text cache;
repeated display rebuilds the small metadata tree. Cost depends on the formula
and requested output, and coefficient distribution can still process numeric
arrays. Explicit descriptive display continues to visit every requested row.
Deferred display preserves the historical scalar objective selection and font
nesting. Objective formatting expands captured numeric coefficients
where Python does, preserves signs and row IDs, and does not relabel an expression
reused elsewhere. Membership snapshots do not add a display wrapper of their own.
Replacing named expressions also uses that compatibility path. There is no
program-wide expression cache. Objective membership is registered per owner;
only already-materialized member metadata is updated eagerly.

Rust retains integer coefficient arithmetic up to checked i128 limits; larger
values or results fall back to Python. This does not change `P`'s existing float
input conversion. Reductions of nonzero floating offsets retain Python's
compensated `sum` through a numeric-only fallback; sparse term reduction stays
native. Native column accumulation never silently wraps integer overflow.
Serialization stores detached numeric rows and shared Python owner references,
not native pointers. Unsupported grouped selections retain compatibility
fallbacks.

## Constraint registration and sparse compilation

Supported native affine comparisons retain one constraint batch through program
registration. `p.A` and `p.B` compile from native rows without creating scalar
variables, expressions or constraints. `p.A_sparse` returns a detached SciPy CSR
matrix with float64 coefficients; native compilation and its compatibility
fallback avoid a dense intermediary. Row order remains inequalities, equalities, then nonnegativity
constraints. Repeated columns accumulate in occurrence order; explicit zeros
may remain stored. Public `P` input conversion remains floating point.

Registration keeps owner-level pending links. Integer constraint reads, slices
and iteration project only requested rows and their scalar expressions. Row
identities, categories, export numbers and registered theta columns remain live;
read-only exposure keeps native compilation available. Slice and iteration
share normalization metadata without retaining a global cache. Repeated scalar
reads also reuse a per-expression projection plan once more than one row has
been exposed. Untouched expressions and first-row reads retain no plan. The
plan is released when all rows have been projected or mutable compatibility
replay takes over, including when an enclosing expression finishes an operand.
Partially consumed expressions can retain normalization metadata until then;
allocation benchmarks report that tradeoff separately from timing.
Repeated integer reads of already exposed rows return their existing objects
without setting up a projection context. Existing protected row containers also
reuse their guards; shared theta lists continue to resolve through their owner.
Iteration reuses broadcast alignment metadata. Scalar variable construction
reuses validated defaults while giving each member its own mutable metadata.
Scalar expression construction also prepares invariant metadata once per
collection, including during first-write replay. Each exposed row still owns
independent mutable containers. Already aligned variables retain their scalar
identity and snapshot flag without repeating coordinate selection; overridden
selection methods keep their existing dispatch.

A variable's `cons_by` projects only rows containing that member. The first
lookup builds an optional Rust index for each affected constraint batch, mapping
owner/member IDs to ordered row positions. Building this index visits stored
terms and uses additional native memory; later lookups reuse it. Repeated terms
within a row generate one membership, including explicit zero coefficients.
A registered row's `cons_by_pos` resolves memberships for that row's variables.
Previously returned lists keep their identity and observe later registrations.
These reads retain native compilation. There is no program-wide index cache.

An exposed membership list is already complete for its member. Local list
edits preserve that list's identity without expanding unrelated rows. Later
registration updates it, and full replay preserves the edit rather than
reinstating removed links. These edits retain native compilation. Replacing
the list still completes compatibility bookkeeping. A resolved registered row's
position dictionary also supports local edits: later replay preserves the same
dictionary and does not recreate its completed links. Explicit copying finishes
the graph and memoizes the copied dictionary before traversing its variable keys.
Read-and-edit benchmarks include both the lookup and the edit.
Constraint edits and changes to projected function fields complete compatibility
replay and theta binding before applying the mutation. Escaped coefficient
arrays and constraint rows retain identity even when operand replay promotes
their owner during projection. Serialization completes exposed memberships
before copying constraint or owner states, including queries with no matches.
Derived Rust membership indexes are omitted from serialized state. Replacement
and explicit full-container access still use compatibility rows; reducing these
remaining replay costs is subsequent work.

Native sparse buffers have checked column IDs and checked integer arithmetic.
Overflow requests the Python compatibility compiler. Their capacity accounting
excludes allocator overhead, Python wrappers and other model storage; it is not
a complete native heap measurement. Dense `p.A` still needs quadratic memory
for a square model, even when its construction is compiled in Rust.

## Construction memory

Affine batches pack row boundaries, owner/member/column identities and numeric
values separately. Uniform values share one scalar; homogeneous numeric buffers
retain their integer or floating type. Mixed buffers keep exact integer payloads
and float bits with separate type tags. Packing preserves term encounter order,
repeated and cancelled occurrences, signed zeros and NaN payloads. Arithmetic
still performs the same checked operations. Intermediate rows enter packed
storage incrementally rather than accumulating a second collection of rows.
Explicit Rust row reads retain stable references across shared selections;
internal arithmetic reconstructs temporary rows without keeping them alive.

Reductions over proven Cartesian domains carry axis lengths into Rust and keep
output coordinates compact. Repeated retained coordinates and irregular views
use the established grouping path. Repeated occurrences on the reduced axis
remain in the sum. Singleton reductions share immutable rows only when their
integer offsets preserve the existing reduction result. Nonzero floating offsets
still use the active Python interpreter's compensated sum. Capturing a staged
parameter detaches its values and compact map without opening dictionary views.

The native solver compiler decodes each selected row once. It resolves owner
masks and late column assignments, accumulates duplicate terms in encounter
order, and writes the result directly into compressed sparse row (CSR) storage.
Coefficients and right-hand sides are packed independently in blocks of 4,096
values. A change of numeric type only expands the affected block. Exact integers,
floating-point bits and explicit zeros survive packing.

CSR column IDs and row pointers start as separate unsigned 32-bit arrays.
If an index exceeds that range, the affected array widens to the platform's
native index width. The same rule applies to row IDs and coefficient positions
in the MPS transpose. Solver snapshots share these read-only buffers.
Public matrix exports still return detached Python values, and compatibility
row mutations retain their replay boundary.
Explicit buffer comparisons retain list comparison semantics and allocate
detached Python values only for that comparison.
The model, expression history, solver snapshot, MPS parser and solver can each
own substantial memory. Measure peak RSS per completed phase and profile native
allocations as well as Python allocations; construction RSS alone does not
establish that the complete solve fits in memory.

## Repeated solves

Use `with p.reuse():` when solving one deterministic program several times.
For example, compare plans under two cost schedules with the same demand.

```python
from gana import Prg, V, inf

p = Prg()
p.x, p.y = V(), V()
p.demand = p.x + p.y >= 10
with p.reuse():
    p.cost = inf(p.x + 2 * p.y)
    p.opt()
    p.cost = inf(2 * p.x + p.y)
    p.opt()
```

The first compilation retains one packed matrix for the block. Reuse requires
the same immutable affine batches in solver order, column count and zero
policy. Replacing a constraint, even with another of the same size, rebuilds
the matrix. Parametric projections and mutable compatibility rows follow
their existing paths. Public matrices and solver arrays remain detached.

Each solve reads the current objective and domains. The version 1 fingerprint
can skip row encoding only when the packed buffers, selected row IDs, senses
and encoded column and objective header still match. Effective bounds are
always applied separately. The default block retains independent solver
models. Nested blocks inherit the outer policy. Conflicting requests for
the same program raise an error.

### Reuse a HiGHS model

For a sequence of objective changes, request a live solver explicitly.

```python
with p.reuse(solver=True):
    for weight in (1, 2, 3):
        p.cost = inf(weight * p.x + 2 * p.y)
        p.opt()
```

A compatible direct HiGHS solve updates changed column costs in solver
order and the objective offset. Dropped terms have cost zero. A change to
the matrix, selected rows or columns, senses, domains or reduced bounds
requires a new model. A nonoptimal previous status or rejected update
also triggers a fresh transfer. MPS, legacy and Gurobi solves use fresh
models. Each solve still calls the optimizer.

Every successful solve records an independent solution. The block keeps
one entry for its latest solver in `p.formulations`, including unsuccessful
solves. Earlier entries and reduced programs stay intact. The latest
model remains available through `p.formulation` on exit. A reference to
a live model reflects subsequent changes. Treat it as read-only while
the block is active. Solver settings and available warm starts can persist,
so alternate optima may differ from a fresh solve.

Use `p.reuse(solver=True, keep_formulations=True)` to inspect every
solver model independently. This retains matrix reuse and disables
in-place solver updates. Ordinary `p.opt()` calls outside the block keep
their existing behavior.

The outermost block releases its cached matrix and update data on exit,
including exceptions. Models built in separate worker processes do not
share a compilation or a live solver.

## Solver adapters and solution histories

Untouched native affine models export MPS directly from sparse coefficients and
owner metadata. Gurobi construction uses its bulk matrix API and retains the
existing `.mps` file side effect. Row names, integer-last column ordering,
binary/free bounds, objective offsets and omission of unused columns follow
the compatibility exporter. Redundant nonnegativity rows remain omitted while
their columns retain bound/objective anchors. Each operation creates a transient
snapshot; no global expression or solver snapshot cache is retained.

Native result loading validates column names or legacy positional order before
storing values. One immutable history vector is shared across owners. Existing
scalar `X` dictionaries update in place; unseen members obtain their history
when accessed.

A native solution captures its variable families, column ranges and index
labels at solve time. Families using the same coordinate object share one
frozen label within that solution, even when their axis orders differ.
A later solve takes fresh labels. Ordered axes keep their compact representation.
The solution shares the immutable values with expression history
and keeps a byte per declared column for versioned export. Solver column
names are reconstructed when writing JSON. A file with explicit values for
unused columns keeps its original mapping so those values survive export.

- `p.solution.asdict()` returns the ordinary value lists without building
  plotting coordinates or LaTeX labels.
- `p.solution(p.x[0])` and `p.solution(p.x(p.i[:3]))` format only the
  requested positions, in selection order.
- `p.solution["x"]` builds and caches the complete dictionary of lists for
  that family. Use `p.solution.asdict()["x"]` for a values-only read.
  Editing the returned values changes that display, independently of
  `p.X`, scalar histories and future JSON exports of the saved result.

Constraint expression histories replay the original arithmetic tree
against captured solve-time values when requested, preserving arithmetic order
and subsequent user edits to variable histories. Explicit scalar access, mixed
theta expressions, unsupported result value types and modified compatibility
rows retain their established paths. The ppopt adapter remains on that path.

Serialization stores values and coordinates, rebuilding native handles without
serializing locks or addresses. It does not preserve the optimization of sharing
an immutable vector between independently serialized snapshots.
Symbolic selections, captured expression members and live scalar identities
share their reconstructed owner after whole-program serialization.

## Build and check

Use Rust/Cargo **1.88.0**, the committed Cargo.lock and pinned native tools.
Do not install build tools into the preserved Python reference environment.

```sh
python3 -m venv .native-venv
.native-venv/bin/python -m pip install -r requirements/native.txt
export CARGO_HOME="$PWD/.cache/cargo"
cargo fetch --locked
.native-venv/bin/maturin build --release --locked --offline --out .cache/wheels
```

Install the wheel into an isolated environment with Gana's dependencies. For
source development, `maturin develop` builds the extension into the source tree;
run it only from a disposable development environment. Existing reference
environments must not be modified.

```sh
# Compiler-matched LLVM tools are needed for the separate native coverage report.
rustup component add llvm-tools-preview --toolchain 1.88.0
python tools/native_quality.py --output quality/reports/native
python tools/quality.py all \
  --output quality/reports/python
```

`NATIVE_LLVM_BIN` can point to an isolated compiler-matched LLVM tools directory.
Each explicit output directory must be new; omitting `--output` chooses a fresh
timestamped directory, including from the VS Code task. The native gate runs fmt, core tests, Clippy
with warnings as errors, and pinned Lizard with a per-function CCN ceiling of 10.
Core LLVM line/region coverage is separate from Python statement/branch coverage;
it currently includes the core's inline unit-test module. Binding code receives
Python integration tests, but binding-region coverage is still pending. Miri,
sanitizers, platform wheels and Python 3.12–3.15 execution on supported
platform combinations remain release checks.

Pytest records function profiles, the loaded extension implementation identity
and extension hashes. The accepted backend alias does not create a different
profile workload. Older profile metadata remains unchanged and is compared only
when all required inputs match; missing implementation identity is a mismatch.
CI's Quality workflow runs the full Python suite once per Python version.
The Native backend workflow retains core tests, fmt, Clippy, complexity and core
coverage under its existing job names. The normal VS Code test task covers native
owners; the separate Native Quality task covers the Rust gates.
Hypothesis's lazy constant-pool scan is initialized after collection and recorded
separately in `hypothesis-startup.prof` and `hypothesis-startup.json`. This uses
the detected internal hook in the pinned Hypothesis 6.142.3; availability is
recorded explicitly. Strategies, sample counts, assertions and health checks
remain unchanged. Parameter property tests no longer execute during import;
pytest runs them with its configured seed and profiler.
Use separate, uninstrumented workers for speed measurements. CI retains failed
test and native gate artifacts, rather than treating a missing tool as a pass.

References: [PyO3 thread safety](https://pyo3.rs/v0.27.2/class/thread-safety.html),
[Maturin mixed projects](https://www.maturin.rs/project_layout.html),
[Rust coverage](https://doc.rust-lang.org/rustc/instrument-coverage.html),
[Lizard's Rust support and CCN](https://github.com/terryyin/lizard).

## Reducing an affine program

Call `crumple()` to build a separate Gana program before export or solution.
Each successful call appends one result to the source formulation history.
The result owns its declarations and solution history. It can share immutable
native row batches with the source.

```python
from gana import Prg, V, inf

m = Prg("dispatch")
m.x = V()
m.y = V(nn=False)
m.balance = m.y == 2 * m.x + 3
m.limit = m.y <= 11
m.cost = inf(m.y + 1)

r = m.crumple()
assert r is m.formulation
assert r.effective_bounds.upper[0] == 4
assert r.crumple_report.restore([4]) == [4, 11]
r.opt()
original = r.recover()
assert r.obj() == 4
```

Here the equality determines `y`. The reduced program keeps `0 <= x <= 4`
and minimizes `2*x + 4`. Call `r.recover()` after solving or pass a vector
in reduced column order. The result maps original names to coordinate tuples
and primal values. The source keeps its own solutions. Dual variables and
shadow prices are outside the recovery contract. Rebuild from the source
after changing the formulation.

Inspect `r.crumple_report.counts`, `row(i)`, `substitutions`, `checks`,
`unresolved`, and `skipped` for the result of each pass. Row positions use
the original `cons()` order. The dense `A_with_NN` and `B_with_NN` views
include finite effective bounds. Ordinary `A` and `B` contain retained rows.
Deterministic exports keep every surviving decision, including unused and
bound-only columns. Solution files describe the reduced formulation.

For a regular Cartesian declaration, Gana generates consecutive column
numbers in native storage. A uniform numeric limit shares one scalar across
the selection. Contiguous affine rows can share a prototype until a caller
needs individual rows. Irregular terms use independent index widths and
retain the original numeric types and order.

`crumple()` and `crumple(aggressive=False)` use the 1.7.0 reduction rules.
For large deterministic models, the default removes constant tautologies
and converts exact unit inequalities into bounds while retaining the
decision columns. Both modes use the compact storage described above.

Use `m.crumple(aggressive=True)` to try further reductions on an untouched
deterministic native model with more than 8,192 rows or 65,536 decisions.
The extra scan reads affine batches before assembling a sparse matrix.
It recognizes unit equalities and sums whose terms must each vanish.
It can eliminate complete contiguous families fixed at zero, unused fixed
families, and componentwise copies used only in their defining equality
when domains and bounds permit. Other fixed values remain as bounds.
The report keeps reconstruction rules by column interval.

The choice applies to one call. A smaller formulation can change solver
presolve and search, so compare peak memory and total solve time on your
model. When importing a saved solution, rebuild with the same mode to
reproduce the formulation fingerprint. Both modes support `recover()`.

Models above either limit or 65,536 coefficients skip detailed algebra.
The detailed pass compares scaled rows using exact ratios and propagates
short rows. Equality
span checks cover up to 128 remaining rows. Substitution also requires at
most 128 decisions and preserves integrality and finite bounds. Implication
checks use at most 32 remaining rows and 64 combined decision and parameter
columns. Each auxiliary LP has a 0.25 second solver limit. A deletion needs
an exactly verified certificate. Inconclusive cases retain their rows.

Parametric programs preserve theta domains and decision columns. Their
implication checks use the joint domain. Price projection keeps its account
rows. Reduction is optional and can add overhead on small programs.

## Memory during a HiGHS solve

For a native deterministic program, `opt()` passes sparse arrays directly
to HiGHS. A scalar objective such as `inf(p.spend)` uses its registered
decision column. The adapter releases the numerical arrays before solving.
It retains the fingerprint, one prefix byte per decision and a mapping from
solver columns to original decision IDs. Gana checks each ID and writes its
value into declaration order before updating solution history. The direct
path creates variable names only when needed for export. An omitted
variable keeps its `None` entry.
A bound-only variable in a reduced program keeps its solver value.

Use `opt(mps=True)` for a named MPS file and solver labels. The default
call uses a temporary MPS when direct transfer cannot represent the model,
including exposed constraint rows or incompatible binary bounds. It leaves
any previous export untouched. A failed transfer raises an error before
Gana registers a formulation.

Rust fills detached buffers for the sparse coefficients, 32-bit indices
and unfiltered right-hand side. NumPy views those buffers directly. Solver
edits cannot change Gana's packed rows. Wide indices and filtered right-hand
sides retain the elementwise conversion.

Rust encodes batches of selected columns, objective terms and packed rows
for the version 1 fingerprint. Python streams the original JSON separators
and encoded batches into the same digest. If a sparse view has been
replaced, Python reads the supplied arrays and orders short rows directly.
Even unsuccessful solves pay the cost of hashing the native export. Both the original declarations and the solver formulation
remain available for inspection after the solve.

## Memory during a Gurobi solve

Use `r = m.crumple()`, then `r.opt(using="gurobi")`. After a successful
solve, `r.recover()` returns values in the original coordinates. Gana
retains the ordinary MPS and Gurobi model. The adapter skips redundant
sparse slices, reads ordered reduced bounds from their existing arrays and
releases the export snapshot before optimization. Calling `r.gurobi()`
alone builds the solver model without attaching a solution to Gana.

## Solve a large model in separate processes

Use `gana.isolated.solve_highs` when the combined memory of model construction
and HiGHS presolve is too high. Pass a module-level function that builds the
program from scratch. Run the following as a Python script.

```python
from gana import Prg, V, inf
from gana.isolated import solve_highs


def build():
    model = Prg("supply")
    model.x, model.y = V(), V()
    model.demand = model.x + model.y >= 3
    model.limit = model.x <= 2
    model.cost = inf(model.x + 2 * model.y)
    return model.crumple()


if __name__ == "__main__":
    status = solve_highs(build, "result.json", options={"threads": 4})
    if status is not None:
        solved = build()
        solved.import_solution("result.json")
        assert solved.obj() == 4
        original_values = solved.recover()
```

The builder writes a private NumPy archive and exits before HiGHS starts.
For native models, HiGHS receives the sparse rows, bounds, objective and
integrality flags directly. The solver releases the transfer arrays before
presolve. A separate column map restores the original Gana labels only when
a feasible solution is available. HiGHS still runs its usual presolve.

Legacy models, exports with no selected columns, indices outside the 32-bit
range and options involving files or MPS use the named MPS path. This keeps
labels in solver output files. The in-process `opt()` path is unchanged.

Allow temporary disk space for the model and primal values. The solver
exits before Gana writes the version 1 JSON result. The calling process
stays alive throughout. Keep large inputs and program objects inside the
builder to avoid retaining a second copy.

The function must be importable in a spawned Python process. Use a guarded
script entry point as shown above. A factory can return an ordinary
deterministic program or a crumpled one. Rebuild the same formulation for
import. Gana checks its fingerprint before attaching values.

HiGHS uses its default options unless you supply overrides. A successful call
returns `"optimal"` or `"incumbent"`. When there is no usable solution, the
function returns `None`. Worker errors raise an exception. In both cases an
existing result file remains untouched, so check the status before reading it.

For Gurobi use the same factory and guarded entry point with
`from gana.isolated import solve_gurobi` and
`status = solve_gurobi(build, "result.json", options={"Threads": 4})`.
The builder writes a private named MPS and exits. The next process requires
a working Gurobi license and accepts Gurobi parameter names. The return
status, result import, recovery and failure behavior match `solve_highs`.

Use `opt()` for the live solver formulation and an immediate update to a
program's solution history. Use `opt(mps=True)` to keep the MPS file. Process startup and
temporary file I/O can make isolated solves slower for small models.
