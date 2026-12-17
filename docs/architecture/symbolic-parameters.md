# ADR: symbolic parameters in Gana

Status: implementation contract, 2026-12-17. This document describes a proposed feature, not released behavior.

## Goal

Add explicit `P(sym=True)` and convenient imports from `gana.syms`, preserving the existing `P` operand categories and the semantics of `V`, `T`, `F`, `C`, `O`, `sigma`, `inf`, and `sup`. A model containing any symbolic `P`, including one referenced transitively without being registered on the program, can be constructed and rendered but **must never be sent to any numerical compiler, solver, LP/MPS exporter, or model reducer**. This remains true for symbolic parameters whose numerical values happen to be assigned.

## Decided API

```python
from gana import P, Prg, V, inf
from gana.syms import theta, eta, alpha

kappa = P(sym=True, ltx=r"\kappa")
assigned = P(_=2.5, sym=True, ltx=r"\pi")

model = Prg()
model.x = V()
model.limit = model.x <= alpha
model.objective = inf(theta * model.x + eta)
model.show()      # supported
model.opt()       # SymbolicProgramError
```

`P(sym=False)` is entirely unchanged. Symbolic `P` is not the same as bounded parametric variable `T`. Missing numerical values are **not** filled with 0 or 1. An unassigned scalar symbol has one coordinate; an indexed symbol has the regular indexed domain.

`from gana.syms import theta, eta, ...` returns stable, immutable library prototypes. Direct model registration cannot mutate the exported prototypes; use isolated ownership on bind. `sym=True` propagates through every ordinary `P` operation and all the currently supported operand categories, without relaxing nonlinear decision-variable restrictions.

The internal symbolic representation is Python-only, immutable, and attached **only to symbolic paths**. Render simple Greek-letter multiplication without a dot, with precedence-sensitive parentheses, e.g. `\theta\eta`, `2\theta`, `(\theta+\eta)\alpha`, `\frac{\theta+\eta}{\alpha}`. Pure LaTeX rendering is not a CAS: there is no required simplification, differentiation, factorization, or automatic numerical substitution.

## Semantics / risks

- Ordinary `P.__eq__` has Boolean semantics and is hashable. Do not replace it with symbolic constraints; for unassigned symbolic-only numerical comparisons, raise a helpful exception rather than infer truth.
- `theta * x` is permitted because `theta` is model data, while `x * y` remains outside the existing affine modeling domain.
- Symbolic constraints scaled by parameters of unknown sign must not silently reverse/retain an inequality as though sign were known; either preserve the syntactic expression without asserting equivalence or reject the unsafe transformation.
- Preserve parameter indexing and existing broadcasting rules. Do not materialize dense symbolic ASTs per row for large indexed models without measuring memory.
- Numerical matrices, `Prg.opt/solve`, HiGHS, Gurobi, PPOPT, `mps/lp`, `crumple`, and import of numerical solutions are gated **before any compilation side effects**. Direct backend export and solver adapters must not bypass the guard.
- Programme symbolic state reflects currently registered and transitively referenced symbolic expressions, including after replacements. Display and numerical paths have different validity contracts.

## Required implementation boundaries

1. Introduce a lightweight immutable display-expression IR and tests.
2. Opt-in symbolic `P` that preserves ordinary numeric `P` path when `sym=False`.
3. Integrate symbolic expressions with all applicable Gana element/operator classes; do not try to force missing coefficients into native Rust.
4. Register `F/C/O` symbolic formulations without asking for `A/B/F/C` numerical rows.
5. Centralize the program-level numerical guard and cover all public bypasses.
6. Add full tests/docs and independent adversarial review.

## Quality / authorization

Follow `AGENTS.md`. Do not edit existing tests without specific approval. Add focused new tests and run the complete quality, native, Python 3.12–3.14, and downstream Energia checks. No changes to `main`, merge, release, or publication without explicit owner approval. Staged work is not evidence of complete feature behavior.
