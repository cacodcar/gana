"""Static signatures for the features resolved by program.__getattr__."""

from gurobipy import GRB as GRB
from gurobipy import Model, read
from highspy import Highs as Highs
from pandas import DataFrame as DataFrame
from ppopt.mp_solvers.solve_mpqp import (
    mpqp_algorithm as mpqp_algorithm,
)
from ppopt.mp_solvers.solve_mpqp import (
    solve_mpqp as solve_mpqp,
)
from ppopt.mplp_program import MPLP_Program as MPLP_Program
from ppopt.solution import Solution
from scipy.sparse import csr_matrix as csr_matrix

from ..reduction import reduce_program as reduce_program
from .fixed import solve_policy as solve_policy
from .multiparametric import (
    MPSolution as MPSolution,
)
from .multiparametric import (
    VariableMap as VariableMap,
)
from .priced import (
    PricedMPLP as PricedMPLP,
)
from .priced import (
    UnitPrice as UnitPrice,
)
from .priced import (
    declared_rows as declared_rows,
)
from .priced import (
    equality_region as equality_region,
)
from .priced import (
    price_terms as price_terms,
)

GPModel = Model
gpread = read
SolverSolution = Solution
