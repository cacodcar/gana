# Native owner foundation

The current development checkout requires Rust storage for registered P values
and V/T membership. Leave `GANA_BACKEND` unset. The historical value
`rust-parameters` remains an accepted alias; `python`, unknown values and an
explicitly empty setting are rejected. A missing `gana._native` extension gives
installation guidance; dependency and binary-loader errors remain distinct.
Published releases may predate this retirement.

Rust builds affine batches, groups native coordinates and compiles sparse
matrices. Python retains axis identities and supplies the order of a single
retained axis. Staged inputs with Python-only coordinates still use the
compatibility grouping path. Public `sigma`, `inf` and `sup` calls are unchanged.

## A standalone numerical model

Run `cargo test --locked -p gana-core --test two_sites` without a Python
interpreter or an optimizer. The example binds local affine owners to typed
decision handles. Each declaration has a unique token. A relation handle,
row and term identify an occurrence even when several terms share a column.

`Model::edit` stages the batch and compiles the affected rows before publishing
the revision. A failed edit preserves the earlier formulation. The compiled
model retains explicit zero coefficients and the original objective sense.
The solver projection filters implied bounds and places general integers
last. Its inverse restores the declaration order with gaps for omitted
variables. The test supplies known primal vectors to check recovery.

Use `Model::transaction` to change membership, bounds, coefficients,
right-hand sides, costs and offsets together. A closure that returns an
error discards the draft. Successful growth appends physical columns, even
when another family has grown in between. Old handles retain their original
members. A same-width redeclaration keeps references in existing rows and
revokes previous handles. Each new declaration of a repeated selection
gets independent occurrences. Read through `Model::rows` again to see the
latest values. A retained affine batch keeps the values it captured.

`Model::parametric` captures a formulation with separate interval columns.
`Effect::Rhs` uses the sign in `b + F theta`. `Effect::Price` changes one
decision cost and `Effect::Offset` changes the constant in the objective.
Repeated entries in each column accumulate before multiplication by the
coordinate. Call `at` with one point in the declared box to obtain a
solver formulation. The projection rechecks implied bounds and activates
price-only columns. Run `cargo test --locked -p gana-core --test revisions`
for direct and fixed-point declarations, failed transactions and recovery
of the previous revision.

### Publishing a numerical revision from Python

A deterministic program acquires a private Rust model on its first native
compilation. The next packed export stages the registered column spans,
ordered row batches, retained row IDs, domain flags, effective bounds,
costs and offset. `RegisteredModel::publish` checks that the target width
and matrix identity agree and commits the draft through `Model::transaction`.
The model retains the last accepted plan and formulation. A failed publication
leaves that pair available. It does not undo earlier Python assignments.

The next compilation can refresh compatible coefficient edits using the
retained plan. Interleaved family growth, changes to right-hand sides and
other incompatible replacements can require a fresh matrix. Use
`p.reuse(solver=True)` to retain a live solver as well. Copying or pickling
a program keeps the declarations and omits its numerical handle. A detached
export can have its own labels, bounds or costs. The adapter checks these
against the captured metadata before borrowing the committed revision.

Python normalizes costs for minimization. Standalone Rust declarations retain
the declared objective sense. Both use `Formulation::inputs` to create solver
arrays. Direct and isolated HiGHS and Gurobi consume those arrays. The
Gurobi adapter adds names and variable types. MPS takes the original row IDs
and exact coefficients from the same revision. Python formats the text.

`Formulation::crumple` in the standalone core transfers proven bounds and
keeps declaration IDs. Its recovery map checks the exact reduced revision.
`Prg.crumple()` also invokes the core elimination pass for supported
deterministic models within the work budget. Python reconstructs the public
declarations, aliases and reports. Rust packs transformed rows into native
affine batches using the retained owner and member IDs. A scalar edit can
be incremental for HiGHS while invalidating a recovery map.

Run `cargo test --locked -p gana-core --test registered` for growth, rejected
publications and paired parameter projections. Run
`python -m pytest tests/native_ownership_test.py` for the Python boundaries.

## Layout and ownership

```text
crates/gana-core       safe Rust, no Python dependency
  Model               registered decision families, relations and an objective
  RegisteredModel     bulk updates from the Python declaration registry
  Formulation         immutable sparse matrix, domains, senses and objective
  SolverSession       accepted revision and both directions of the solver maps
  Affine              immutable sparse row batches and bulk arithmetic/reduction
  Membership          optional member-to-row index for a queried constraint batch
  Registry            ordered spans for variables, intervals and constraints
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

A variable used as an axis contributes a single family identity. Mixed
Cartesian products capture these axes at declaration and intern the first
coordinate followed by the axis tails in reverse order. An explicit union
or later growth keeps hashable domain tuples and visits member keys in
insertion order. Expression rows use object identity for matrix lookup
because distinct hours can have the same displayed equation.

Version 2 solution records encode coordinate labels with their original
JSON spelling. A capture reuses up to 16,384 encoded labels at a time.
This cache expires before the next capture so edits to names and parents
remain visible. The native table writes sparse numeric keys in batches of
1,024 rows. Run `python benchmarks/coordinate_construction.py` on installed
wheels to compare construction and capture separately. Verify that the
column counts and fingerprints match across builds first.

Each of `Prg.variables`, `Prg.thetas` and `Prg.constraints` has one
`SymbolRegistry` handle. The Rust registry maps a global position to an
owner slot and a position within that family. Growing a family appends a
span, even if another family intervenes. The binding keeps one strong
reference per distinct root and exposes those references to Python's cycle
collector. Declaration names, program tokens, aliases, row relations and
the public family objects still live in Python.

A replacement first plans the new spans and physical column runs. A single
run can use a range. Interleaved runs use explicit column numbers. Shrinking
a family fails if it would move an unrelated column. A successful replacement
of a variable or interval clears compiled state in `p.reuse()` even if the
width stays the same. An earlier registry still resolves its original roots.
Native expressions merge dependencies by identity. Unknown roots go through
the Python binding checks for anonymous intervals and retired or foreign
owners.

`records()` returns a list of (root, local start, exclusive global end)
triples. The compatibility views `spans` and `ends` also return detached
lists. Editing these lists leaves the registry unchanged. Pickles store
roots and offsets and reconstruct process-local slots on load.
Run `python benchmarks/registry_ownership.py` against each installed wheel
to compare replacement of a 100,000-column family and 10,000 scalar lookups.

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

## Numerical parameters

Arithmetic on registered parameters reads immutable snapshots in selection
order. A scalar broadcasts after Python checks the declared axes. An
indexed vector with one member still has a domain. A reversed selection
retains its original values when its source changes.

Rust gives each result its own numerical buffer and reuses the chosen
operand's fixed coordinate selector. Chained arithmetic reads that buffer
directly. Positional pairing preserves occurrences, including repeated keys.
The mapping counts each distinct key once. Registration requires a unique
key for every value. Grouped parameter sums with native coordinates pass
their output buffer directly to the next operation.

```python
from gana import I, P, Prg

p = Prg()
p.hour = I(size=3)
p.price = P(p.hour, _=[2, 5, 9])
quoted = p.price(p.hour[::-1])
p.price._[0] = 4
assert list(quoted * 2 + p.price) == [22, 15, 13]
assert quoted.is_any_lt(3)
p.mean = (quoted + p.price) / 2
p.price._[1] = 10
assert list(p.mean) == [6.5, 5, 5.5]
```

Plain numeric lists are validated in bulk. Access to a calculated
declaration's raw `._` or `.map` before registration creates independently
editable staging buffers. Registration checks those buffers for agreement.
If neither has been exposed, registration installs the Rust owner directly.
A position in a numerical error refers to the selected sequence. Custom
numeric conversions, missing values and exceptional powers still use Python
dispatch where needed.
Floor division and remainder follow the divisor sign, including signed
zeros. Run `python benchmarks/numerical_backend.py` with each installed
wheel. Compare the output digests before comparing the timings.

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

For a sparse `x(site, hour, unit)`, `sigma(sigma(x, unit), hour)` groups
only the registered coordinates at each step. The intermediate table shares
the original axis tokens. The final site order omits sites with no terms.
A reversed view or a variable extended after another declaration keeps its
member IDs and solver columns in separate integer arrays. Scalar arithmetic
shares both arrays. Each selected occurrence still contributes a term.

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
fields guard writes to preserve dependent snapshots, escaped identities and
shared selections. Single coefficient edits on independent numerical rows
use the local path below. Attribute writes, structural changes, explicit
full-container access (`._`, `.map`, collection matrices) and serialization
of exposed rows can still allocate the complete compatibility graph.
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
input conversion. Rust accumulates real offsets with a Neumaier correction.
For example, summing `[1e16, 1.0, -1e16]` keeps the unit contribution.
With integer `1` instead, the answer depends on the Python runtime. CPython
3.12 and 3.13 add that integer directly to the running total. CPython 3.14
and 3.15 compensate it as well. The binding selects the corresponding policy
at runtime. Mixed sums with wide integer terms can still use Python to
preserve the original number type and rounding.
Serialization stores detached numeric rows and shared Python owner references,
not native pointers. Unsupported grouped selections retain compatibility
fallbacks.

### Shifted inventory

For a two-hour lag, stock at hour 0 first contributes to the balance at
hour 2. A receipt at hour 2 belongs to that same balance. Keep the output
labels separate from the source keys so the first two hours remain distinct.

```python
from gana import I, P, Prg, V, sigma

p = Prg()
p.site, p.hour = I("east", "west"), I(size=4)
p.stock = V(p.site, p.hour)
p.rate = P(p.hour, _=[2, 3, 5, 7])
carry = p.rate * p.stock(p.site, p.hour - 2)
total = sigma(carry, p.site)
assert total.P == [[], [], [0, 4], [1, 5]]
assert total.A == [[], [], [5, 5], [7, 7]]
```

The Python selection freezes the source and output axes. Rust resolves the
nonempty source coordinates against that captured membership and emits one
affine row per output position. An out-of-range neighbor contributes zero
terms. Each valid slot takes the next source member in product order, with
its registered solver column. Both lag and lead use the same operation.

If the source itself lacks an interior member, the compatibility path keeps
that row absent. The same path handles a locally edited selection, nested
exceptional selections and a paired parameter with missing values. A copied
padded selection shares its frozen coordinates and detaches local edits.
Summing a twice-negated padded selection uses the same output layout as
summing the original selection.

Run `python benchmarks/lagged_inventory.py` with each installed wheel in
a fresh process. It checks the full sparse matrix and right-hand side after
timing construction. The second measurement includes the first.

### Objective coefficients and fixed charges

A fixed charge changes the value of a solution without changing its
decision variables. For example, each unit below costs three and earns
a credit of one. The idle variable has no price.

```python
from gana import I, Prg, V, inf, sigma

p = Prg()
p.hour = I(size=3)
p.dispatch = V(p.hour)
p.idle = V()
subtotal = sigma(3 * p.dispatch - p.dispatch)
p.bill = inf(subtotal + 7)
assert p.C == [2, 2, 2, 0]
assert p.bill.constant == 7
```

When a reduction produces one packed row and the owner slots stay the
same, adding or subtracting a scalar shares the original terms. Repeated
charges keep a single reference to that row. Each result retains its own
offset and display row. A change of owner slots uses ordinary arithmetic.

Rust reads the offset without decoding the terms. It sums costs for each
column in occurrence order, retaining explicit zeros and the order in
which columns first appear. Only a decrease in column number requires a
lookup table. The program reads its dense vector directly. Sparse export
requests a separate dictionary containing just the referenced columns.
Maximization continues to use the negative coefficients and offset.

Reading `p.bill.C` exposes an editable list with one cost per occurrence.
Subsequent exports use that list. Exact integer sums beyond the native
range use Python arithmetic. The current `p.bill.constant` is independent
of the stored expression and remains editable between solves.

Run `python benchmarks/objective_construction.py` with each wheel in a
fresh process. It measures objective construction and coefficient reads
separately. Validation takes place outside the timed operations.

## Constraint registration and sparse compilation

Supported native affine comparisons retain one constraint batch through program
registration. `p.A` and `p.B` compile from native rows without creating scalar
variables, expressions or constraints. `p.A_sparse` returns a detached SciPy CSR
matrix with float64 coefficients. For a native compilation Rust copies
the data, column IDs and row pointers into three fresh writable buffers.
NumPy views those buffers directly and passes them to SciPy. Even inside
`p.reuse()`, editing an exported matrix leaves other exports and the exact
compiled rows unchanged. The compatibility path also avoids a dense matrix.
Rows remain in inequality, equality and nonnegativity order. Repeated
columns accumulate in encounter order and explicit zeros may remain stored.
Public `P` input conversion remains floating point.

The two CSR index arrays use signed 32-bit integers when the row count,
column count and stored entry count all fit. Otherwise both arrays use
checked signed 64-bit integers. Unused columns count toward the shape,
and explicit zeros count toward the final row pointer. A dimension outside
the signed 64-bit range raises `OverflowError` before conversion.

Run `python benchmarks/sparse_export.py` against an installed release wheel
to time the first `A_sparse` read after a coefficient edit and a second
read reusing the same compilation. Both exports are checked after timing.

Registration keeps owner-level pending links. Integer constraint reads, slices
and iteration project only requested rows and their scalar expressions. Row
identities, categories, export numbers and registered theta columns remain live;
read-only exposure keeps native compilation available. Slice and iteration
share normalization metadata without retaining a global cache. Repeated scalar
reads also reuse a per-expression projection plan once more than one row has
been exposed. Scalar and equal-length slice assignments to finite numeric
coefficients keep this plan. Rust stages the entire occurrence edit before
the source and its selections receive the new batch. Arithmetic expressions
created before the write retain their original values. A length-changing
assignment still requires structural replay. Untouched expressions
and first-row reads retain no plan. Gana releases the plan when it projects
the last row or starts compatibility replay. This includes an enclosing
expression finishing an operand.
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
Structural constraint edits and theta changes complete compatibility replay
and column binding before applying the mutation. Escaped coefficient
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

### Multiparametric rows and symbolic inputs

An interval and an unassigned price have different lifetimes. The interval
remains part of the numerical program. The price must be supplied before
export. Here each demand and its corresponding decision share a column
number in two different matrices.

```python
from gana import I, P, Prg, T, V, inf, sigma

p = Prg()
p.hour = I(size=2)
p.supply = V(p.hour)
p.demand = T(p.hour, _=[(1, 3), (2, 2)])
p.price = P(p.hour, sym=True)
p.serve = p.supply >= p.demand
p.bill = inf(sigma((p.price * 2 + 1) * p.supply))

q = p.instantiate(price=[2, 4])
assert q.C == [5, 9]
assert q.A == [[-1, 0], [0, -1]]
assert q.B == [0, 0]
assert q.F == [[-1, 0], [0, -1]]
assert q.CrB == [3, -1, 2, -2]
assert p.is_symbolic
```

For `A x <= b + F theta`, the compiler routes each occurrence by its owner
before accumulating duplicates. The decision coefficient keeps its sign.
The interval coefficient changes sign as it moves to the right. Each
projection has its own sparse column indices. The two projections share
the same immutable right-hand side. Late registration supplies the final
columns of anonymous intervals.

Both PPOPT adapters use `Formulation::project`. The common right-hand side
identifies the pair even when a different revision has the same dimensions.
Rust appends bound rows, pads the parameter matrix, records equality positions
and builds the parameter box. For unit prices, Python identifies aggregate
accounts and supplies the sparse map back to the declaration order. Rust
combines products before checking whether a constraint still contains a
price times a decision. It moves pure parameter restrictions into the
domain, verifies account signs over the box and accumulates the objective
matrix. PPOPT can normalize or reorder its own writable dense arrays.

Public reads of individual matrices still request only that projection.
Compatibility rows and wide integer coefficients keep the previous adapter.

Explicit instantiation numbers the inputs and operations of a supported
indexed parameter expression by identity. The Rust evaluator computes a
shared intermediate once per coordinate and reuses the same workspace
across coordinates. It reads captured payloads or selectors and returns an
owned numeric buffer. A partial assignment pins its inputs for later replay.
Editing an assigned parameter therefore leaves an earlier expression intact.
Python retains names, labels and coordinate ownership.
The evaluator handles negation, absolute value, addition, subtraction,
multiplication, division, floor division, remainder and powers. Binary
graph nodes take an indexed left operand and an aligned or scalar right
operand. Incomplete bindings, selections, reductions and other expression
shapes use ordinary replay. The resulting numerical operations can still
use native parameter arithmetic. A pending declaration still blocks numerical
export, including writes to an existing file.

When some interval coordinates are fixed, the PPOPT adapter passes
contiguous numeric buffers for the domain, RHS and prices to Rust. It
applies `b_t - A_t theta`, `b + F theta` and `c + H theta` in column order.
PPOPT keeps the objective constant and solves on the free coordinates.
The all-fixed case uses the solver's single-point routine.

Run `python benchmarks/parametric_construction.py` in separate processes
with the previous and current wheels. The matrix timing includes equality
classification. The symbolic timing includes the copy of the source model.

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
integer offsets preserve the existing reduction result. The compensated
path combines terms and offsets in one traversal. Capturing a staged
parameter detaches its values and compact map without opening dictionary views.

For aligned consecutive families, Rust combines the first row once and
advances its member and column IDs by the input position. A single projected
weight axis can reuse a table of scaled rows when every weight position is
visited and there are at least twice as many inputs as entries. For example,
`sigma(w * (2*x + 3*y - z), hour)` with 4,000 sites and 24 hours stores 24
weighted prototypes. Ordered axes retain their frozen membership without
creating Python index members. Each group receives occurrences directly in
encounter order. Different strides handle both site-first and hour-first
layouts. Nonconsecutive selections and more general weight mappings retain
the checked packed arithmetic path.

A write such as `p.limit[2000].function.A[0] += 1` can replace one
occurrence in Rust for both ordinary affine rows and sums.
The new batch shares the original storage and keeps one flat index of
replaced rows. Each write copies that index and the changed row. Repeated
columns retain their order. The projected list stays live while previously
returned matrices stay independent. Outside `p.reuse()` the next compilation
still builds the full sparse matrix.

This path handles a single integer index and a native integer or finite
float. A live dependent expression, a shared selection, theta terms, an
oversized integer or a slice write requires compatibility replay. Replay
restores earlier local edits before exposing the complete family. For a
weighted sum it can restore the reduced rows directly, keeping the input
expression for display.

To measure the Linux case, run `python benchmarks/weighted_sum.py` with an
installed release wheel, then repeat with `--edit`. Use fresh processes and
alternate wheels on the same CPU. The probe checks the complete sparse
matrix, offsets, inspected terms and the edited matrix after timing.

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
Dense and exact exports retain their Python number types. Sparse exports
use detached numerical buffers. Compatibility row mutations retain their
replay boundary.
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

The first compilation retains a packed matrix and the immutable affine
inputs for the block. An exact input match reuses that matrix. For native
coefficient writes, Rust compares the two versions of each edited batch.
Only rows whose replacements changed are accumulated again, in the original
term order. This checks integer overflow and repeated columns exactly as
a fresh build does. Each changed row must still have the same ordered
column IDs after the active zero policy is applied.

The new snapshot shares column IDs, row pointers, right-hand sides and
unchanged coefficient blocks. Copying the block handles costs one reference
per 4,096 stored entries. Only blocks with changed values are copied.
Prior snapshots and views remain valid. A changed batch invalidates the
previous fingerprint. A successful layout refresh can retain the solver
until the next solve checks its inputs.

A different column count, zero policy, row layout, independent replacement
or changed sparsity triggers a full build. Parametric projections and
mutable compatibility rows retain their existing paths. Public SciPy
matrices and solver arrays remain detached and still export all entries.

Run `python benchmarks/incremental_sparse.py` with an installed Linux
release wheel to measure 24 edits to distinct weighted rows. Each pair
of times gives elapsed and process milliseconds. The first compilation,
writes, recompilations and public exports are timed separately. The process
peak includes model storage, the original snapshots and validation arrays.

Each export expands the captured variable domains once per registration
span, then applies current scalar overrides at their global column IDs.
This keeps interleaved growth in solver order without looking up every
unopened member of a family.

Within a reuse block, the compilation can retain one immutable objective
batch, a private copy of its cost dictionary and the column labels. Each
export still has its own dictionary. Reading the objective's mutable `C`
list switches subsequent exports to its current values. A different
objective batch, domain, column layout or change in whether unused columns
are included also invalidates the saved metadata.

The formulation fingerprint keeps its version 1 byte encoding. When the
column labels, domains, objective terms and constant match, a copy of
the digest state after the header lets encoding resume at the rows.
Reusing a complete fingerprint additionally requires the same packed
buffers, selected row IDs and senses. Detached edits use their supplied
contents. Effective bounds are always applied separately.

The default block retains independent solver
models. Nested blocks inherit the outer policy. Conflicting requests for
the same program raise an error.

### Reuse a HiGHS model

Request a live solver explicitly for repeated objectives or local
coefficient changes.

```python
with p.reuse(solver=True):
    for weight in (1, 2, 3):
        p.cost = inf(weight * p.x + 2 * p.y)
        p.opt()
```

Changing one occurrence can update the loaded matrix without transferring
every row again. In this example only the second site changes.

```python
from gana import I, Prg, V, sigma, sup

p = Prg()
p.site, p.hour = I(size=3), I(size=2)
p.x = V(p.site, p.hour)
p.cap = sigma(2 * p.x, p.hour) <= 12
p.goal = sup(sigma(p.x))
with p.reuse(solver=True):
    p.opt()                     # 18
    p.cap[1].A[0] = 1
    p.opt()                     # 24
```

The direct adapter compares the latest matrix with the one last loaded
into HiGHS. Intermediate reads of `p.A` and `p.A_sparse` do not reset
that reference. Each refresh records the positions whose values changed
at solver precision after accumulation. Rust compares those positions
with the accepted revision and removes reversals. A session maps the
remaining changes through its retained row and column positions. The
adapter accepts the staged session only after the complete batch succeeds. It
checks the digest of the column and objective header when it belongs to
the current formulation. An unchanged header lets a row edit skip rebuilding
the cost vector. If the header cannot be verified, the adapter compares
the full formulation fingerprints. Changed objectives still update costs
and the offset. Dropped terms have cost zero. Each solve calls the optimizer
and retains the complete fingerprint for solution imports.

The history holds at most 256 changed positions across recent refreshes.
A larger batch or an expired revision requires a bulk transfer. Repeated
writes with intervening matrix reads can consume multiple history entries,
even when the final difference is smaller.
Independent compilations, changed sparsity or right-hand sides, selected
row or column changes, new senses, changed domains or reduced bounds
also require a fresh model. A nonoptimal previous status or rejected
edit triggers a reload. MPS, legacy and Gurobi solves use fresh models.

Run `python benchmarks/affine_updates.py 24000 1` with and without
`--summed` to compare the same mixed-integer problem. Replace the last
number with 256 or 257 to exercise the incremental transfer limit. The
probe checks every recovered decision and both objectives. It measures
the fingerprint inside preparation and reports peak process memory.

Run `python benchmarks/highs_updates.py` with an installed Linux wheel.
The benchmark solves a 1,000-site linear program, times six single-site
edits through reoptimization, checks all 24,000 decisions after each solve
and verifies the objective history. The first solve is timed separately.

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

The deterministic elimination pass uses checked rational arithmetic. Rust
groups parallel rows, checks the augmented equality basis and intersects
singletons with the current intervals. For each proposed pivot it checks
integer preservation, implied bounds, fill and exact representability of
the changed rows and objective before committing the inverse. The existing
work limits still apply. Arithmetic outside the native range can retry on
the unchanged input with Python fractions. Parametric domains remain
protected from deterministic substitutions.

For an auxiliary LP proof, SciPy proposes nonnegative multipliers. Rust
checks their rational representation against each original coefficient and
the right-hand side. A failed check, arithmetic overflow or an unsupported
denominator leaves the row in the program. Bound moves, equality pivots
and parallel rows have independent exact checks.

Recovery visits chained reports in reverse. Rust restores affine pivots,
fixed intervals and copied decisions. Python retains the arithmetic of
custom number types and integers outside the native range. Relabelling a
decision or editing a reduced coefficient invalidates the recovery map.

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
solver columns to original decision IDs. Rust reads those IDs directly from
the solver map and validates the primal vector before updating any history.
When all columns appear in declaration order, it copies the validated
list. Otherwise it restores declaration order, rejects duplicate or missing
IDs and leaves `None` for omitted decisions. A bound-only variable in a
reduced program keeps its solver value. The direct path creates variable
names only when needed for export.

Use `opt(mps=True)` for a named MPS file and solver labels. The default
call uses a temporary MPS when direct transfer cannot represent the model,
including structurally edited rows or incompatible binary bounds. It leaves
any previous export untouched. A failed transfer raises an error before
Gana registers a formulation.

For direct HiGHS transfer, Rust maps each active decision to one solver
position. It uses that mapping for the costs, domains, integrality flags and
each sparse row. A retained row keeps its original term order. Its sense and
right-hand side determine both solver endpoints. A live objective update
uses the same permutation without exporting the matrix again. The transfer
uses checked signed 32-bit indices and detached buffers. NumPy views those
buffers, and the Python adapter invokes HiGHS. A snapshot whose arrays were
replaced uses the supplied arrays through SciPy.

For an unreduced packed model, Rust marks the columns referenced in the
original CSR and in the objective. A column used only in an implied bound
keeps its solver identity even if the row is omitted. HiGHS receives dense
cost, integrality and bound arrays in the selected order. General integers
still follow continuous and binary columns.

When mixed coordinates contain consecutive ordered members, a capture
checks each member against the original family and its current metadata.
It can reuse the verified positions within that capture. A gap, a rename
or a parent edit splits the run. Rust encodes the verified runs in batches
of at most 4,096 labels using the original version 2 JSON representation.
Historical displays retain the names, offsets and parent text observed
at solve time. No program or index object is needed to render those runs.

A successful native solve shares an immutable vector with the solution
record, variables and constraint histories. The first read of `p.X` builds
editable lists. Later solves extend that same dictionary. Editing a list
changes that public history without rewriting the stored result file or
the variable owners. A failed attempt adds no vector. Recovery can read
a saved solution without creating these lists.

For a native variable, `v.output(aslist=True)` reads the saved vector
through the selected member table. Changes to an individual member's
`X` dictionary take precedence. A previously unused column with a stored
`None` keeps that placeholder. Columns declared after the selected solve
have no entry unless the user supplied one.

Run `python benchmarks/solve_transfer.py` with each installed wheel to
measure preparation, optimization, attachment and the first output read
in milliseconds. The solve and combined times include the nested stages.

Rust encodes batches of selected columns, objective terms and packed rows
for the version 1 fingerprint. The encoder writes decimal column IDs and
the thirteen hexadecimal fraction digits of nonzero finite binary64 values
directly into the batch, preserving Python's signed exponents, subnormal
values and canonical zero. Python streams the original JSON separators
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
exits before Gana writes the version 2 JSON result. The calling process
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
For eligible models, the builder saves the same sparse archive with original
row and column IDs. The solver process restores binary and integer types,
names, the objective offset and bounds, then closes the archive before
optimization. Compatibility models retain their private named MPS handoff.
The worker requires a Gurobi license and accepts Gurobi parameter names. The return
status, result import, recovery and failure behavior match `solve_highs`.

Use `opt()` for the live solver formulation and an immediate update to a
program's solution history. Use `opt(mps=True)` to keep the MPS file. Process startup and
temporary file I/O can make isolated solves slower for small models.
