"""Ready-to-use, immutable symbolic parameter prototypes.

Import these unassigned ``P(sym=True)`` objects to display formulations.

Letters include ``alpha``, ``beta``, ``gamma``, ``delta``, ``epsilon``,
``varepsilon``, ``zeta``, ``eta``, ``theta``, ``vartheta``, ``iota``,
``kappa``, ``lambda_``, ``mu``, ``nu``, ``xi``, ``omicron``, ``pi``, ``rho``,
``sigma``, ``tau``, ``upsilon``, ``phi``, ``varphi``, ``chi``, ``psi``,
and ``omega``.

Python reserves ``lambda``, so use ``lambda_``. To keep the summation
operator ``gana.sigma`` in scope, import the letter under another name
with ``from gana.syms import sigma as sigma_symbol``.
"""

from __future__ import annotations

from types import MappingProxyType

from .sets.parameter import P

_IMMUTABLE = "Predefined gana.syms symbols are immutable"


class _LibraryParameter(P):
    """Internal immutable P prototype; never register the shared instance."""

    def __getattribute__(self, name):
        """Expose a read-only state view for element introspection."""
        value = super().__getattribute__(name)
        return MappingProxyType(value) if name == "__dict__" else value

    def __setattr__(self, name, value):
        if self.__dict__.get("_sym_library"):
            raise TypeError(_IMMUTABLE)
        super().__setattr__(name, value)

    def __delattr__(self, name):
        """Prevent deleting a shared prototype's symbolic identity."""
        del name
        raise TypeError(_IMMUTABLE)

    def __reduce_ex__(self, protocol):
        """Pickle the canonical immutable prototype by its export name."""
        del protocol
        return _resolve_symbol, (self.name,)

    def __deepcopy__(self, memo):
        """Immutable prototypes do not require duplicate shared objects."""
        del memo
        return self


def _resolve_symbol(name: str) -> P:
    """Restore only a predefined symbol by its exported name."""
    return _SYMBOLS[name]


__all__ = (
    "alpha",
    "beta",
    "chi",
    "delta",
    "epsilon",
    "eta",
    "gamma",
    "iota",
    "kappa",
    "lambda_",
    "mu",
    "nu",
    "omega",
    "omicron",
    "phi",
    "pi",
    "psi",
    "rho",
    "sigma",
    "tau",
    "theta",
    "upsilon",
    "varepsilon",
    "varphi",
    "vartheta",
    "xi",
    "zeta",
)

_LATEX = {"lambda_": r"\lambda", "omicron": "o"}


def _build(name: str) -> P:
    """Freeze the data and collection views of a shared scalar prototype."""
    latex = _LATEX.get(name, "\\" + name)
    symbol = _LibraryParameter(sym=True, ltx=latex, name=name)
    object.__setattr__(symbol, "_", tuple(symbol._))
    object.__setattr__(symbol, "elements", (symbol,))
    object.__setattr__(symbol, "map", MappingProxyType(dict(symbol.map)))
    symbol._sym_library = True
    return symbol


_SYMBOLS = MappingProxyType({name: _build(name) for name in __all__})

alpha = _SYMBOLS["alpha"]
beta = _SYMBOLS["beta"]
gamma = _SYMBOLS["gamma"]
delta = _SYMBOLS["delta"]
epsilon = _SYMBOLS["epsilon"]
varepsilon = _SYMBOLS["varepsilon"]
zeta = _SYMBOLS["zeta"]
eta = _SYMBOLS["eta"]
theta = _SYMBOLS["theta"]
vartheta = _SYMBOLS["vartheta"]
iota = _SYMBOLS["iota"]
kappa = _SYMBOLS["kappa"]
lambda_ = _SYMBOLS["lambda_"]
mu = _SYMBOLS["mu"]
nu = _SYMBOLS["nu"]
xi = _SYMBOLS["xi"]
omicron = _SYMBOLS["omicron"]
pi = _SYMBOLS["pi"]
rho = _SYMBOLS["rho"]
sigma = _SYMBOLS["sigma"]
tau = _SYMBOLS["tau"]
upsilon = _SYMBOLS["upsilon"]
phi = _SYMBOLS["phi"]
varphi = _SYMBOLS["varphi"]
chi = _SYMBOLS["chi"]
psi = _SYMBOLS["psi"]
omega = _SYMBOLS["omega"]
