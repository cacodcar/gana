"""Ready-to-use, immutable symbolic parameter prototypes.

These are opt-in P objects for constructing and printing formulations, not
Gana's bounded parametric variables (T). They have no numerical values.
"""

from __future__ import annotations

from types import MappingProxyType

from .sets.parameter import P


class _LibraryParameter(P):
    """Internal immutable P prototype; never register the shared instance."""

    def __setattr__(self, name, value):
        if self.__dict__.get("_sym_library"):
            raise TypeError("Predefined gana.syms symbols are immutable")
        super().__setattr__(name, value)

    def __reduce_ex__(self, protocol):
        """Pickle the canonical immutable prototype by its export name."""
        del protocol
        return _resolve_symbol, (self.name,)

    def __deepcopy__(self, memo):
        """Immutable prototypes do not require duplicate shared objects."""
        del memo
        return self


def _resolve_symbol(name: str) -> P:
    """Reconstitute one canonical symbol without serializing its mapping."""
    return globals()[name]


_GREEK = (
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta",
    "eta", "theta", "vartheta", "iota", "kappa", "lambda_", "mu",
    "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
    "phi", "varphi", "chi", "psi", "omega",
)

__all__ = list(_GREEK)


def _build(name: str) -> P:
    latex_name = "lambda" if name == "lambda_" else name
    symbol = _LibraryParameter(sym=True, ltx="\\" + latex_name, name=name)
    symbol._ = tuple(symbol._)
    symbol.map = MappingProxyType(dict(symbol.map))
    symbol._sym_library = True
    return symbol


for _name in _GREEK:
    globals()[_name] = _build(_name)

del _name
