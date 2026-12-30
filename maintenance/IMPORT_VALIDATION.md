# Checking imported solutions

A matching fingerprint identifies a formulation. Gana now checks the supplied
point before adding it to history. This applies to versioned JSON and legacy
name-keyed or positional files. Only open pickle files from trusted sources.

- The distance to the nearest integer must be at most 1e-6, regardless of
  magnitude. Declared and reduced bounds allow an absolute error of 1e-7.
- In the original row units, equality residuals and positive inequality
  violations must be at most 1e-7 + 1e-12 times the absolute right-hand side.
- Objective error must be at most 1e-7 + 1e-10 times the absolute variable
  contribution. Gana rounds the recomputed sum of the variable contribution
  and the constant to the precision of the saved objective before comparing
  them. For example, a saved objective of `1e12 + 0.3` passes for a decision
  of 0.3. Changing it by one representable step fails. The constant does
  not increase the tolerance. Remove or rescale large offsets before solving
  if smaller differences matter, since the file cannot recover lost digits.

Version 2 records use the declared objective sense. Legacy scalar values
use minimization convention. The producer's status is preserved for
compatibility. Feasibility checks cannot independently certify optimality.
An invalid import raises an error before attaching decisions or an objective.
