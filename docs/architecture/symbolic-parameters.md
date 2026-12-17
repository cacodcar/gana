# Architecture decision for symbolic parameters

Use `P(sym=True)` to retain a coefficient's mathematical symbol. A program
that contains even one such parameter may be displayed but cannot be
compiled, exported to LP or MPS, reduced or solved. Assigning a numerical
value does **not** make the program eligible for a solver. This decision
covers both a parameter registered directly and a parameter captured in
an expression.

## Public contract

```python
from gana import I, P, Prg, V, inf, sigma
from gana.symbolic.errors import SymbolicProgramError
from gana.syms import alpha, eta, theta

assert ((theta + eta) * alpha).latex() == r"(\theta+\eta)\alpha"

m = Prg()
m.day = I(size=3)
m.x = V(m.day)
m.cost = P(m.day, sym=True, ltx=r"\kappa")
m.cap = P(_=5, sym=True, ltx=r"\pi")
m.limit = m.x <= m.cap
m.objective = inf(sigma(m.cost * m.x) + eta)
assert m.is_symbolic
assert float(m.cap) == 5
assert m.cap.latex() == r"\pi"
m.show()

try:
    m.opt()
except SymbolicProgramError as error:
    print(error)
```

An unassigned scalar has one coordinate. An indexed declaration follows
its axes, including when every value is missing. Omit `_` for unknown
values or supply a finite real scalar or a vector that matches the
domain. Use `list(p)` to inspect the values, including `None` for missing
data, or `float(p)` for an assigned scalar. For a symbolic parameter,
`p[0]`, `p[1:]` and `p(axis_subset)` return symbolic selections. A
constraint built from any of these selections still refers to the symbol.
Ordinary parameters retain their positional value and list access.

The objects in `gana.syms` are immutable prototypes. Binding `m.rate = theta`
creates a local parameter with its own program ownership. Binding the same
import in another program cannot change either parameter or the prototype.
Within one program, an alias such as `m.other_rate = m.rate` refers to the
same owner.

## Algebra and display

- Arithmetic between parameters or with supported numeric scalars and
  vectors produces a symbolic `P` whenever either operand is symbolic.
  Scalar broadcasting and coordinate order follow the parameter rules.
  This includes reflected operations, unary signs, absolute value,
  powers, floor division and remainder. A known zero divisor raises
  `ZeroDivisionError` even if the numerator has no value.
- Comparisons between parameters use Gana's Boolean comparison rules
  when values exist. A missing value raises `TypeError` for numerical
  comparisons. Hashing follows the existing name-based `P` convention.
  Use the same parameter object for dictionary lookups. Equal values
  can have different declaration names. Relations with `V`, `T` or `F`
  use the modeling operators and produce `C`. Disequality remains outside
  the affine domain.
- A symbolic coefficient can scale a decision, a bounded parametric
  variable or an affine expression. The resulting `F` retains its variable
  and theta references. `T` still denotes an interval. A symbolic scale
  leaves the interval bounds intact. An anonymous interval in a symbolic
  constraint is retained for display without creating a numerical theta
  column. Name intervals before use to distinguish their labels. Products
  of decisions and divisions by decisions remain unsupported.
- `sigma` reduces `V` or `F` over the whole domain or a specified axis.
  A bare parameter is outside its domain. `inf` and `sup` require one
  scalar result and reject theta-dependent objectives. As elsewhere in
  Gana, `sup(f)` displays the minimization of `-f`.
- Scaling an inequality creates a new relation. For example,
  `theta * (x <= y)` represents `theta * (x - y) <= 0`. This is
  equivalent to the original inequality for positive scales. A negative
  scale reverses the inequality and zero removes the restriction. Gana
  preserves the written product without assuming a sign.

## Implementation boundaries

`sets/parameter.py` dispatches symbolic operations to
`symbolic/parameters.py`. Values and coordinates belong to `P`.
The immutable nodes in `symbolic/expression.py` record display syntax and
the names of symbolic leaves. Their children preserve the original
grouping and dependencies, including when an evaluated coefficient is
zero. The renderer uses raw Greek commands, juxtaposition, fractions and
precedence-sensitive parentheses. It performs no general simplification,
differentiation or substitution.

`symbolic/modeling.py` implements the display paths for `F` and `C`.
The constructors select these paths before native affine dispatch. Indexed
expressions share one tree and create scalar rows on demand.
`O` retains the scalar expression without requesting solver coefficients.
An expression can refer to an existing numerical expression using its
display metadata. No placeholder values or symbolic matrices enter the
Rust backend. Ordinary `P(sym=False)` and numerical expressions retain
their existing storage, snapshots and solver behavior.

## Program state and errors

`Prg.is_symbolic` reflects current declarations. An unregistered parameter
can make a program symbolic through a function, a constraint or an
objective. The active objective and any objectives still bound under
other names count. An objective kept only in the history after
reassignment does not count.

To change a parameter's mode, declare it with `mutable=True` and replace
its entire domain through the program. A partial value update cannot
change the mode. Aliases keep the same owner. Previously formed
expressions keep their captured data and symbols. Likewise, replacing a
named function does not rewrite a constraint or objective that captured
it. The restriction clears when no current declaration uses a symbol.

`Prg._require_numerical_formulation` raises `SymbolicProgramError` before
numerical work. The error names the operation and offending symbols and
directs the caller to `.show()` or `.latex()`. The same rule applies to
matrix access, direct backend compilation, LP and MPS output, model
reduction and recovery, HiGHS, Gurobi, PPOPT, bound optimization and
numerical solution I/O. A rejected operation creates no export file,
invokes no solver and adds no formulation or solution record.
