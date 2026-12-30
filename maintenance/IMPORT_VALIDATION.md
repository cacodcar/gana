# Checking imported solutions

A matching fingerprint identifies a formulation. Gana now checks the supplied
point before adding it to history. This applies to versioned JSON and legacy
name-keyed or positional files. Only open pickle files from trusted sources.

- The distance to the nearest integer must be at most 1e-6, regardless of
  magnitude. Declared and reduced bounds allow an absolute error of 1e-7.
- In the original row units, equality residuals and positive inequality
  violations must be at most 1e-7 + 1e-12 times the absolute right-hand side.
- Objective error must be at most 1e-7 + 1e-10 times the absolute variable
  contribution. The constant offset participates in the calculation and
  cannot enlarge that tolerance. A large offset may obscure a small term
  in floating-point exports. Rescale or remove the constant before solving
  if the saved cost lacks sufficient precision.

Version 2 records use the declared objective sense. Legacy scalar values
use minimization convention. The producer's status is preserved for
compatibility. Feasibility checks cannot independently certify optimality.
An invalid import raises an error before attaching decisions or an objective.
