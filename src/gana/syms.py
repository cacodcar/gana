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
    """Reconstitute one canonical symbol without serializing its mapping."""
    return globals()[name]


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


def _build(name: str, latex: str = "") -> P:
    """Freeze the data and collection views of a shared scalar prototype."""
    symbol = _LibraryParameter(sym=True, ltx=latex or "\\" + name, name=name)
    object.__setattr__(symbol, "_", tuple(symbol._))
    object.__setattr__(symbol, "elements", (symbol,))
    object.__setattr__(symbol, "map", MappingProxyType(dict(symbol.map)))
    symbol._sym_library = True
    return symbol


alpha = _build("alpha")
beta = _build("beta")
gamma = _build("gamma")
delta = _build("delta")
epsilon = _build("epsilon")
varepsilon = _build("varepsilon")
zeta = _build("zeta")
eta = _build("eta")
theta = _build("theta")
vartheta = _build("vartheta")
iota = _build("iota")
kappa = _build("kappa")
lambda_ = _build("lambda_", r"\lambda")
mu = _build("mu")
nu = _build("nu")
xi = _build("xi")
omicron = _build("omicron", "o")
pi = _build("pi")
rho = _build("rho")
sigma = _build("sigma")
tau = _build("tau")
upsilon = _build("upsilon")
phi = _build("phi")
varphi = _build("varphi")
chi = _build("chi")
psi = _build("psi")
omega = _build("omega")
