"""Ready-to-use, immutable symbolic parameter prototypes.

These are opt-in P objects for constructing and printing formulations, not
Gana's bounded parametric variables (T). They have no numerical values.
"""

from __future__ import annotations

from .sets.parameter import P

_GREEK = (
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta",
    "eta", "theta", "vartheta", "iota", "kappa", "lambda_", "mu",
    "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
    "phi", "varphi", "chi", "psi", "omega",
)

__all__ = list(_GREEK)


def _build(name: str) -> P:
    latex_name = "lambda" if name == "lambda_" else name
    symbol = P(sym=True, ltx="\\" + latex_name, name=name)
    symbol._sym_library = True
    return symbol


for _name in _GREEK:
    globals()[_name] = _build(_name)

del _name
