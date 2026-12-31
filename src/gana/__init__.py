"""An algebraic modeling language for multiscale optimization
under uncertainty.
"""

from .block.program import Prg
from .interop import as_gana, validate_same_program
from .operators.composition import inf, sup
from .operators.sigma import sigma
from .sets.index import I
from .sets.parameter import P
from .sets.theta import T
from .sets.variable import V
from .warnings import NumericalWarning

__all__ = [
    "I",
    "NumericalWarning",
    "P",
    "Prg",
    "T",
    "V",
    "as_gana",
    "inf",
    "sigma",
    "sup",
    "validate_same_program",
]
__version__ = "2.3.0"
