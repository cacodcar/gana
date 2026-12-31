"""Program"""

import json
import logging
import pickle
import sys
import warnings
import weakref
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from functools import cached_property
from importlib import import_module
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, overload

# from numpy import round as npround
# from numpy import abs as npabs
from numpy import array as nparray
from numpy import zeros as npzeros

from gana.types import Number

from ..backends.native import registration
from ..backends.native import registry as native_registry
from ..backends.native import reuse as native_reuse
from ..backends.native.constraints import compile_program, projection
from ..backends.native.export import (
    ExportSnapshot,
    build_csr,
    parametric_inputs,
)
from ..backends.native.export import build as build_native_export
from ..backends.native.export import renumber as renumber_native_export
from ..backends.native.results import (
    SolutionColumns,
    attach_history,
    detach_history,
)
from ..backends.native.results import load as load_native_results
from ..backends.native.results import store as store_native_results
from ..backends.native.theta import bind_rows, has_thetas, register_pending
from ..indexing.names import _IndexNames
from ..operators.composition import inf, sup
from ..plotting.api import PlotMethods
from ..sets.cases import ICase
from ..sets.constraint import C
from ..sets.function import F as Func
from ..sets.index import I
from ..sets.merge import Merge
from ..sets.objective import O
from ..sets.parameter import P
from ..sets.theta import T
from ..sets.variable import V
from ..storage import parameters as storage
from ..storage import symbols as symbol_storage
from ..symbolic import parameters as symbolic
from ..symbolic.errors import require_numeric_operand, symbolic_program_error
from ..symbolic.instantiate import bind, instantiate
from ..utils._display import display, markdown, math_text
from ..utils.decorators import timer
from . import bounds, declarations, history
from .import_validation import validate_import
from .replacement import replace_owner
from .result_identity import ResultIdentity
from .solution import Solution
from .solution_file import (
    SolutionRecord,
    StoredSolution,
    fingerprint_snapshot,
    formulation_fingerprint,
    validate_record,
    write_record,
)

if TYPE_CHECKING:
    from . import _program_exports as _api
else:
    # Attribute access, unlike a bare global lookup, calls module __getattr__.
    # The same object exposes the solver factories to callers and to Prg.
    _api = sys.modules[__name__]


_FEATURES = {
    "GRB": lambda: import_module("gurobipy").GRB,
    "GPModel": lambda: import_module("gurobipy").Model,
    "gpread": lambda: import_module("gurobipy").read,
    "DataFrame": lambda: import_module("pandas").DataFrame,
    "mpqp_algorithm": lambda: (
        import_module("ppopt.mp_solvers.solve_mpqp").mpqp_algorithm
    ),
    "solve_mpqp": lambda: (
        import_module("ppopt.mp_solvers.solve_mpqp").solve_mpqp
    ),
    "MPLP_Program": lambda: import_module("ppopt.mplp_program").MPLP_Program,
    "SolverSolution": lambda: import_module("ppopt.solution").Solution,
    "csr_matrix": lambda: import_module("scipy.sparse").csr_matrix,
    "reduce_program": lambda: (
        import_module("..reduction", __package__).reduce_program
    ),
    "solve_policy": lambda: import_module(".fixed", __package__).solve_policy,
    "MPSolution": lambda: (
        import_module(".multiparametric", __package__).MPSolution
    ),
    "VariableMap": lambda: (
        import_module(".multiparametric", __package__).VariableMap
    ),
    "PricedMPLP": lambda: import_module(".priced", __package__).PricedMPLP,
    "UnitPrice": lambda: import_module(".priced", __package__).UnitPrice,
    "declared_rows": lambda: (
        import_module(".priced", __package__).declared_rows
    ),
    "equality_region": lambda: (
        import_module(".priced", __package__).equality_region
    ),
    "price_terms": lambda: import_module(".priced", __package__).price_terms,
    "Highs": lambda: import_module("highspy").Highs,
}


def __getattr__(name):
    """Resolve a feature on first use, including runtime type inspection."""
    if name not in _FEATURES:
        raise AttributeError(name)
    value = _FEATURES[name]()
    globals()[name] = value
    return value


def __dir__():
    """Include feature names in interactive completion before first use."""
    return sorted(set(globals()).union(_FEATURES))


logger = logging.getLogger("gana")
logger.setLevel(logging.INFO)

ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
formatter = logging.Formatter("%(message)s")
ch.setFormatter(formatter)
logger.addHandler(ch)


# Keep row types at module scope: Prg.C is the objective vector.
type _ConstraintRows = list[C]
type _DisplayItem = C | Func | V
type _DisplaySection = tuple[int, str, Sequence[_DisplayItem]]


def _owner_token(element: P | V | T) -> object | None:
    """Resolve an active owner for registration and read-only validation."""
    root = element._owner_root
    if vars(root).get("_replaced"):
        message = "This owner was replaced. Rebuild dependent expressions"
        raise ValueError(message)
    return getattr(root, "_program_token", None)


@dataclass
class Prg(PlotMethods):
    """
    A mathematical program.

    Can be a linear (LP), integer (IP), or mixed-integer (MIP).

    :param name: Name of the program. Defaults to 'prog'.
    :type name: str, optional
    :param tol: Tolerance. Defaults to None.
    :type tol: float, optional
    :param canonical: Whether to use canonical form. Defaults to True.
    :type canonical: bool, optional
    :param tag: Tag for the program. Defaults to ''.
    :type tag: str, optional

    :param overwrite: Allow whole-family replacement of the same kind.
        Use ``|=`` to update only the supplied coordinates.

    :param history_limit: Keep the most recent successful results up to
        this positive integer limit. The default, None, keeps them all.
        Reducing the limit immediately discards older results. Increasing
        it cannot restore them. Failed solves and rejected imports leave
        the retained results unchanged. This limit applies to solutions
        and their evaluations. Solver formulations have a separate lifetime.

    :ivar n_solutions: Lifetime count of successful results. IDs start at
        zero and are never reused. Use ``list(p.solutions)`` for retained IDs
        and ``len(p.solutions)`` for the retained count. Methods that default
        to ``n_sol=0`` still mean the original result with ID zero.
    :ivar names: Names of declared sets
    :vartype names: list[str]
    :ivar sets: Object to hold set objects
    :vartype sets: Sets
    :ivar names_idx: Names of the index elements
    :vartype names_idx: list[str]
    :ivar indices: Index sets
    :vartype indices: list[X]
    :ivar variables: Variable sets
    :vartype variables: list[Var]
    :ivar thetas: Parametric variable sets
    :vartype thetas: list[PVar]
    :ivar functions: Function sets
    :vartype functions: list[Func]
    :ivar constraints: Constraint sets
    :vartype constraints: list[Cons]
    :ivar objectives: Objective sets
    :vartype objectives: list[Obj]

    :raises ValueError: If overwriting a set or using a nonpositive limit.

    Use ``reuse(solver=True)`` to share a HiGHS model across compatible
    solves. Here the third success releases ID 0 from the program. A
    solution object saved by the caller remains readable.

    .. code-block:: python

        from gana import Prg, V, sup

        p = Prg(history_limit=2)
        p.x = V()
        p.cap = p.x <= 3
        p.profit = sup(p.x)
        with p.reuse(solver=True):
            p.opt()
            first = p.solution
            for bound in (4, 5):
                p.cap |= p.x <= bound
                p.opt()

        assert first.asdict()["x"] == [3]
        assert p.n_solutions == 3
        assert list(p.solutions) == [1, 2]
        assert p.obj(n_sol=1) == 4
    """

    name: str = field(default="prog")
    # None preserves the solver's default tolerance until explicitly set.
    tol: float | None = field(default=None)
    canonical: bool = field(default=True)
    tag: str = field(default="")
    overwrite: bool = field(default=False, kw_only=True)
    history_limit: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        """Initialize independent registration and solve-history containers."""

        # Identity-only binding survives pickle without retaining this program.
        self._owner_token = object()

        # ---collections --------
        # index (I)
        self.index_sets: list[I] = []
        self.indices: list[I] = []

        # variable (V)
        self.variable_sets: list[V] = []
        self.variables: Sequence[V] = symbol_storage.SymbolRegistry()

        # parameter (P)
        self.parameter_sets: list[P] = []  # parameter sets
        # parameter set elements are just numeric

        # parametric variable (T)
        self.theta_sets: list[T] = []
        self.thetas: Sequence[T] = symbol_storage.SymbolRegistry()

        # function (F)
        # Scalar variable objectives also retain their original display node.
        self.function_sets: list[Func | V] = []
        self.functions: list[Func] | symbol_storage.SymbolRegistry = (
            symbol_storage.SymbolRegistry()
        )

        # constraint (C)
        self.constraint_sets: list[C] = []
        self._constraint_slots: dict[str, int] = {}
        self._abstract_declarations = False
        self._ordered_constraints = True

        self.categories_sets: dict[
            str,
            list[C],
        ] = {}  # categories of constraint sets
        self.categories: dict[str, list[C]] = {}  # categories of constraints

        self.fcategories_sets: dict[
            str,
            list[Func | V],
        ] = {}  # categories of function sets
        self.fcategories: dict[str, list[Func | V]] = {}

        # objective (O)
        self.objectives: list[O] = []

        # ---names --------
        self.names = cast("list[str | None]", _IndexNames())

        self.names_index_sets: list[str] = _IndexNames()
        self.names_indices: list[str] = _IndexNames()
        self.names_variable_sets: list[str] = []  # variable sets
        self.names_parameter_sets: list[str] = []  # parameter sets
        self.names_theta_sets: list[str] = []  # parametric variable sets
        self._function_slots: list[int] = []
        self.names_function_sets: list[str] = []  # function sets
        self.names_constraint_sets: list[str] = []  # constraints
        self.names_objectives: list[str | None] = []  # may be unnamed

        # ---counts --------

        # index (I)
        self.n_index_sets: int = 0  # index sets
        self.n_index_elements: int = 0  # elements

        # variable (V)
        self.n_variable_sets: int = 0
        self.n_variables: int = 0

        # parameter (P)
        self.n_parameter_sets: int = 0

        # parametric variable (T)
        self.n_theta_sets: int = 0
        self.n_thetas: int = 0

        # function (F)
        self.n_function_sets: int = 0
        self.n_functions: int = 0

        # constraint (C)
        self.n_constraint_sets: int = 0
        self.n_constraints: int = 0

        # objective (O)
        self.n_objectives: int = 0  # objectives

        self._initialize_history()

    def _initialize_history(self):
        """Keep attempted formulations separate from successful solves."""
        self.optimized = False
        self.status: str | None = None
        self._solved_objectives: dict[int, O] = {}

        # the solution object
        self.solutions: dict[int, Solution | _api.MPSolution] = {}
        self._solution_records: dict[int, SolutionRecord | StoredSolution] = {}

        # number of solutions
        self.n_solutions: int = 0

        self._saved_vectors: dict[int, tuple] = {}
        self._row_vectors: dict[int, tuple] = {}

        # formulations available
        self.formulations: dict[
            int, Prg | _api.GPModel | _api.Highs | _api.MPLP_Program
        ] = {}

        # number of formulations
        self.n_formulations: int = 0

        # evaluations using parametric solutions
        self.evaluation: dict[int, dict[tuple[float, ...], list[float]]] = {}

        # number of evaluations by solution number
        self.n_evaluation: dict[int, int] = {}

        # solution types
        self.sol_types: dict[str, list[int]] = {"MIP": [], "mp": []}

    @property
    def current_solution_id(self) -> int | None:
        """Return the current deterministic result's zero-based history ID.

        A committed model change or unsuccessful solve clears this ID.
        Rejected edits leave it unchanged. The status of the last attempt
        and historical access via solution, obj() and X remain separate.
        A current feasible incumbent need not be optimal.
        """
        if self.optimized and self.n_solutions:
            return self.n_solutions - 1
        return None

    @property
    def solution(self) -> "Solution | _api.MPSolution | None":
        """
        Returns the latest solution of the program

        :returns: Latest solution, or None before any solve.
        :rtype: Solution | MPSolution | None
        """
        if self.n_solutions > 0:
            latest = next(reversed(self.solutions))
            result = self.solutions[latest]
            if not isinstance(result, Solution) and isinstance(
                result, _api.SolverSolution
            ):
                return self._mp_solution(latest)
            return result
        return None

    @property
    def formulation(
        self,
    ) -> "Prg | _api.GPModel | _api.Highs | _api.MPLP_Program | None":
        """
        Returns the latest formulation of the program

        :returns: Latest formulation, or None before any formulation.
        :rtype: Prg | GPModel | Highs | MPLP_Program | None
        """
        if self.n_formulations > 0:
            return list(self.formulations.values())[-1]
        return None

    def _declared_functions(self):
        """Skip the extra display slot added for each objective.

        A named expression can also be an objective's exact function. Count
        by identity to keep independent registrations, even if that objective
        has since moved into solve history.
        """
        if len(self.objectives) <= 1:
            yield from self.function_sets
            return
        displayed = Counter(
            id(vars(o).get("_display_function", o._)) for o in self.objectives
        )
        for function in self.function_sets:
            key = id(function)
            if displayed[key]:
                displayed[key] -= 1
            else:
                yield function

    def _current_objectives(self):
        """Keep the active objective and any still bound under other names."""
        if self.objectives:
            yield self.objectives[-1]
        if len(self.objectives) > 1:
            bound = {id(item) for item in vars(self).values()}
            for objective in self.objectives[:-1]:
                if id(objective) in bound:
                    yield objective

    @cached_property
    def constraints(self) -> symbol_storage.SymbolRegistry:
        """Build a snapshot of scalar spans on first inspection."""
        table = symbol_storage.SymbolRegistry()
        for root in self.constraint_sets:
            table.add(root)
        return table

    def _symbolic_references(self):
        """Inspect current roots without projecting any numerical rows.

        Symbolic constructors attach a node to each declaration. Numerical
        rows are immutable, so exposing a row cannot introduce a symbol.
        """
        for parameter in self.parameter_sets:
            if parameter.sym:
                yield symbolic.expression_for(parameter)
        for root in chain(
            self.constraint_sets,
            self._current_objectives(),
            self._declared_functions(),
        ):
            node = vars(root).get("_symbolic_expr")
            if node is not None:
                yield node

    @property
    def is_symbolic(self) -> bool:
        """Whether a current declaration references any symbolic parameter."""
        if not vars(self).get("_abstract_declarations", True):
            return False
        return next(self._symbolic_references(), None) is not None

    def _require_numerical_formulation(self, operation: str, operand=None):
        """Reject symbolic programs and pending bound objectives up front."""
        if self.is_symbolic:
            names = (
                name
                for node in self._symbolic_references()
                for name in node.symbols
            )
            pending = set(names).difference(
                vars(self).get("_bound_symbols", ())
            )
            raise symbolic_program_error(operation, pending)
        if vars(self).get("_stale_inputs"):
            message = "This owner was replaced. Rebuild dependent expressions"
            raise ValueError(message)
        if operand is not None:
            require_numeric_operand(operand, operation)

    @cached_property
    def X(self) -> dict[int, list[Number | None]]:
        """Detach editable lists on first access to the public history.

        Subsequent solves update the same dictionary. The original vectors
        remain shared by the saved files, variable owners and display data.
        """
        return {
            n: list(values)
            for n, values in vars(self).pop("_saved_vectors", {}).items()
        }

    def _decision_values(self, number):
        """Read a result without forcing any other solution into a list."""
        if "X" in vars(self):
            return self.X[number]
        return self._saved_vectors[number]

    def __getstate__(self):
        """Rebuild the numerical owner from declarations on copy or load."""
        state = vars(self).copy()
        state.pop("_numerical_model", None)
        state.pop("_registered_width", None)
        return state

    def __setstate__(self, state):
        """Reconnect abstract declarations to their copied program."""
        vars(self).update(state)
        if "_row_vectors" not in state:
            self._row_vectors = {}
            for constraint in self.constraint_sets:
                attach_history(self, constraint)
        if "_constraint_slots" not in state:
            self._constraint_slots = {
                key: i for i, key in enumerate(self.names_constraint_sets)
            }
            self._ordered_constraints = False
            self._abstract_declarations = True
        for parameter in self.parameter_sets:
            if parameter.sym:
                parameter._program_ref = weakref.ref(self)

    def _instantiate_parameter(self, parameter, values):
        """Bind a parameter and its expressions while keeping aliases."""
        bind(self, {parameter._registration_name: values})

    def instantiate(self, **values) -> "Prg":
        """Bind complete parameter domains in an independent program.

        Supply one keyword per symbol, for example ``model.instantiate(p=3)``.
        The symbolic source and its named expressions remain available.
        """
        return instantiate(self, values)

    def crumple(self, *, aggressive: bool = False) -> "Prg":
        """Return an independent reduced formulation with a recovery map.

        By default, use the 1.7.0 reduction rules. Set ``aggressive=True`` to
        scan eligible large deterministic models for fixed decisions and
        redundant copies that can be recovered exactly.

        Each successful call stores one model. Solving it leaves the original
        declarations and solution history intact. See its crumple_report for
        the reductions proved and any checks deferred by the work budget.
        """
        self._require_numerical_formulation("crumple")
        if not isinstance(aggressive, bool):
            message = "aggressive must be a bool"
            raise TypeError(message)
        child = _api.reduce_program(self, Prg, aggressive=aggressive)
        self._register_formulation(child)
        return child

    def recover(self, values=None):
        """Restore original variable names and coordinates after crumpling.

        Supply values in the reduced decision order or solve this model
        first. The original program's solution history is left untouched.
        """
        self._require_numerical_formulation("recover")
        report = self.__dict__.get("crumple_report")
        if report is None:
            message = "Recovery requires a crumpled formulation"
            raise ValueError(message)
        return report.recover(self, values)

    def add_index(self, name: str, index: I):
        """
        Adds new index to program

        :param name: name of index
        :type name: str
        :param index: index set to be added
        :type index: I
        """
        self.names.append(name)
        self.names_index_sets.append(name)
        # give the index a name
        vars(index)["_program_token"] = self._owner_token
        index.name = name
        index._hash = hash(name)
        # This is the nth index set (0 indexed)
        index.n = self.n_index_sets
        # update the number of index sets
        self.n_index_sets += 1
        # update the list of indices
        self.index_sets.append(index)

    def add_indices(
        self, index: I, members: Sequence[str | int | I] | None = None
    ):
        """
        Adds indices from an index set to the program

        :param index: Index set who elements are to be added to the program.
        :type index: I
        :param members: Labels or existing members to add to the index set.
        :type members: Sequence[str | int | I], optional
        """

        if not members:
            # if specific members are not specified
            # add all of them as elements
            members = index.members

        # for unordered sets, the elements are set on the program
        for raw_member in members:
            member = str(raw_member)
            if declarations.shared_member(self, member):
                # if this element has not been added to the program before
                # create an element set
                # if the element is already set on the program
                # it can be part of another set already, get it from the
                # program
                # e.g. human is both part of the kingdom index set animalia
                # and the family set hominidae
                # so its parent sets need to be animalia as well as hominidae
                # so update parent and add position in the new index set
                element = cast(I, getattr(self, member))
                # these should not be set again
                _new_elm = False
            else:
                element = I()
                # set the name
                element.name = member
                element._hash = hash(member)
                # this is the nth element (0 indexed)
                element.n = self.n_index_elements
                # update the number of elements
                self.n_index_elements += 1
                # this is a new element, so set the new name
                self.names_indices.append(member)
                self.indices.append(element)
                # if new element, it should be set on the program
                _new_elm = True

            # update the index (I) as a parent
            # Named members keep a list of axes; sliced sets instead retain
            # a single source parent and do not enter this registration path.
            cast("list[I]", element.parent).append(index)
            # update the position of the element in the index set
            element.pos.append(len(index._))
            # These are neither ordered or unordered sets
            element.ordered = None
            # element has only one member, itself
            element._ = [element]
            # now update the element in the index set
            index._.append(element)

            if _new_elm:
                # if this is a new element, set in
                vars(element)["_program_token"] = self._owner_token
                object.__setattr__(self, member, element)

    def _bound_here(self, element: P | V | T) -> bool:
        """
        Reject foreign roots and selections before any registration changes.
        """
        token = _owner_token(element)
        if token is not None and token is not self._owner_token:
            message = "Element belongs to another program"
            raise ValueError(message)
        return token is self._owner_token

    def _bind_element(self, name: str, element: P | V | T) -> None:
        """
        Bind a fully prepared owner without a reference back to the program.
        """
        element._program_token = self._owner_token
        element._registration_name = name
        # Initialize V's slot once, avoiding an AttributeError on every
        # selection.
        element._selection_owner = None
        self.names.append(name)
        self.optimized = False

    def _check_new_owner(self, name: str, element: P | V | T) -> bool:
        """
        Allow aliases, but reject a new root under an occupied registry name.
        """
        if self._bound_here(element):
            return False
        if element._owner_root is not element:
            message = "Register the owner before registering its selection"
            raise ValueError(message)
        declarations.available(self, name)
        if name in self.names:
            message = f"The name {name} is already registered"
            raise ValueError(message)
        return True

    def _check_update(self, existing: P | V | T, incoming: P | V | T) -> None:
        """
        Validate mutation authority before allocating or changing storage.
        """
        if "_declared_bounds" in vars(incoming):
            message = "Apply bounds to new declarations or edit the named rows"
            raise ValueError(message)
        if not self._bound_here(existing):
            message = "Mutation requires an owner registered in this program"
            raise ValueError(message)
        if existing._owner_root is not existing:
            message = "Mutation through a selection is not supported"
            raise ValueError(message)
        if self._bound_here(incoming):
            message = "Mutation requires a fresh declaration"
            raise ValueError(message)
        if incoming._owner_root is not incoming:
            message = "Mutation requires a fresh owner, not a selection"
            raise ValueError(message)

    def add_variable(self, name: str, variable: V):
        """
        Register one owner after preparing its scalar members exactly once.
        """
        if not self._check_new_owner(name, variable):
            return
        variable._implicit_index(1)
        limits = bounds.prepare(self, name, variable)
        variable.name = name
        variable.birth_variables(n_start=self.n_variables)
        variable.n = self.n_variable_sets
        self._bind_element(name, variable)
        self.names_variable_sets.append(name)
        self.variable_sets.append(variable)
        self._register_members(self.variables, variable)
        self.n_variable_sets += 1
        self.n_variables += len(variable)
        # Register the domain before any generated bound rows reference it.
        registration.commit(self, appended=variable)
        if limits is not None:
            limits.register(self, name, variable)
            vars(variable).pop("_declared_bounds")

    @staticmethod
    def _register_members(registry, root, start=0):
        """Register native owner spans lazily; preserve legacy Python lists."""
        if isinstance(registry, symbol_storage.SymbolRegistry):
            registry.add(root, start)
        else:
            registry.extend(root._ if not start else root._[start:])

    def _grow_native_symbols(
        self,
        root,
        incoming,
        keys,
        *,
        start,
        registry,
        bounds=None,
    ):
        """
        Commit native growth and its global registry span without creating
        wrappers.
        """
        if not keys:
            return 0
        old_length = len(root)
        index = root._merged_index(incoming)
        root._symbol_storage.append(keys, start, bounds)
        root.index = index
        root.n_splices += 1
        self._register_members(registry, root, old_length)
        self.optimized = False
        return len(keys)

    def mutate_variable(self, variable_ex: V, variable_new: V):
        """Append only new coordinates, assigning contiguous global IDs."""
        self._check_update(variable_ex, variable_new)
        old_domain = (variable_ex.itg, variable_ex.nn, variable_ex.bnr)
        new_domain = (variable_new.itg, variable_new.nn, variable_new.bnr)
        if old_domain != new_domain:
            message = "Variable growth must preserve the owner's domain"
            raise ValueError(message)
        keys = [
            key
            for key in variable_new.map
            if key is not None and key not in variable_ex.map
        ]
        if hasattr(variable_ex, "_symbol_storage"):
            self.n_variables += self._grow_native_symbols(
                variable_ex,
                variable_new,
                keys,
                start=self.n_variables,
                registry=self.variables,
            )
            return
        index = variable_ex._merged_index(variable_new)
        members = [
            variable_ex._new_member(
                key,
                len(variable_ex) + offset,
                self.n_variables + offset,
            )
            for offset, key in enumerate(keys)
        ]
        if members:
            variable_ex.map.update(zip(keys, members))
            variable_ex._.extend(members)
            variable_ex.index = index
            variable_ex.n_splices += 1
            self._register_members(
                self.variables,
                variable_ex,
                len(variable_ex) - len(members),
            )
            self.n_variables += len(members)
            self.optimized = False

    @staticmethod
    def _local_parameter(parameter: P) -> P:
        """Copy immutable prototypes before binding an owner and name."""
        if parameter.__dict__.get("_sym_library"):
            return P(sym=True, ltx=parameter._ltx)
        return parameter

    def add_parameter(self, name: str, parameter: P):
        """
        Register constants and indexed parameters after validating storage.
        """
        parameter = self._local_parameter(parameter)
        if not self._check_new_owner(name, parameter):
            return
        if parameter.sym:
            symbolic.validated_values(parameter, collect=False)
        else:
            parameter._validated_values(collect=False)
            storage.register(parameter)
        if not parameter.name:
            parameter.name = name
        parameter.n = self.n_parameter_sets
        self._bind_element(name, parameter)
        if parameter.sym:
            self._abstract_declarations = True
            parameter._program_ref = weakref.ref(self)
        self.names_parameter_sets.append(name)
        self.parameter_sets.append(parameter)
        self.n_parameter_sets += 1

    @staticmethod
    def _refresh_parameter_case(parameter: P) -> None:
        """
        Invalidate numeric shortcuts when an updated constant becomes a set.
        """
        storage.refresh_case(parameter)

    @staticmethod
    def _parameter_update_values(existing: P, incoming: P) -> dict:
        """
        Match indexless payloads by position; explicit domains use their keys.
        """
        values = (
            symbolic.validated_values(incoming)
            if incoming.sym
            else incoming._validated_values()
        )
        if not (
            getattr(existing, "_implicit_coordinates", False)
            and getattr(incoming, "_implicit_coordinates", False)
        ):
            return values
        old_keys = list(existing.map)
        return {
            old_keys[pos] if pos < len(old_keys) else key: value
            for pos, (key, value) in enumerate(values.items())
        }

    def mutate_parameter(self, parameter_ex: P, parameter_new: P):
        """
        Stage ordered replacement and growth; warnings may abort before commit.

        Previously formed expressions and partial P selections retain their
        captured values. Successful updates preserve the registered owner.
        """
        self._check_update(parameter_ex, parameter_new)
        if parameter_ex.sym or parameter_new.sym:
            self._update_symbolic_parameter(parameter_ex, parameter_new)
            if parameter_ex.sym:
                self._abstract_declarations = True
                parameter_ex._program_ref = weakref.ref(self)
            self.optimized = False
            return
        staged = parameter_ex._validated_values()
        incoming = self._parameter_update_values(parameter_ex, parameter_new)
        growing = any(key not in staged for key in incoming)
        index = (
            parameter_ex._merged_index(parameter_new)
            if growing
            else parameter_ex.index
        )
        self._warn_overwrites(parameter_ex, staged, incoming)
        staged.update(incoming)
        storage.replace(parameter_ex, staged)
        parameter_ex.index = index
        parameter_ex.n_splices += int(growing)
        self._refresh_parameter_case(parameter_ex)
        self.optimized = False

    @staticmethod
    def _warn_overwrites(owner, staged, incoming):
        """Warn once per assignment and show a bounded sample of changes."""
        overlap = 0
        sample_size = 3
        changes = []
        for key, value in incoming.items():
            if key in staged:
                overlap += 1
                if overlap <= sample_size:
                    changes.append(f"{key} from {staged[key]} to {value}")
        if overlap:
            warnings.warn(
                f"{overlap} value(s) of {owner._registration_name} are being "
                f"overwritten at {', '.join(changes)}. Earlier numerical "
                "expressions retain their captured values.",
                stacklevel=6,
            )

    def _update_symbolic_parameter(self, existing: P, incoming: P):
        """Keep one symbolic identity for the entire registered owner.

        Switching modes or replacing a derived expression requires the full
        domain. A partial update to two symbolic leaves only changes values.
        """
        staged = (
            symbolic.validated_values(existing)
            if existing.sym
            else existing._validated_values()
        )
        values = self._parameter_update_values(existing, incoming)
        if staged.keys() == values.keys():
            self._warn_overwrites(existing, staged, values)
            self._replace_parameter_mode(existing, incoming, values)
            return
        if (
            not (existing.sym and incoming.sym)
            or "_symbolic_expr" in vars(existing)
            or "_symbolic_expr" in vars(incoming)
        ):
            message = "Changing symbolic mode requires the full domain"
            raise ValueError(message)
        growing = not values.keys() <= staged.keys()
        index = existing._merged_index(incoming) if growing else existing.index
        self._warn_overwrites(existing, staged, values)
        staged.update(values)
        symbolic.replace_values(existing, staged)
        existing.index = index
        existing.n_splices += int(growing)

    @staticmethod
    def _replace_parameter_mode(
        existing: P, incoming: P, values: dict | storage.ParameterStorage
    ):
        """Swap representations while retaining aliases and old snapshots."""
        implicit = vars(incoming).get("_implicit_coordinates", False)
        if isinstance(values, storage.ParameterStorage):
            values.install(existing)
        else:
            if implicit:
                # Scalar symbols use (), numerical owners a dummy axis.
                values = dict(zip(incoming.map, values.values(), strict=True))
            if incoming.sym:
                old = vars(existing).pop("_native_storage", None)
                if old is not None:
                    old.root = None
                symbolic.replace_values(existing, values)
            else:
                storage.ParameterStorage(
                    values, list(values.values())
                ).install(existing)
        for field_name in (
            "_flat_keys",
            "_calculation",
            "_symbolic_expr",
        ):
            vars(existing).pop(field_name, None)
            if field_name in vars(incoming):
                vars(existing)[field_name] = vars(incoming)[field_name]
        if incoming._ltx or existing.sym != incoming.sym:
            existing._ltx = incoming._ltx
        vars(existing)["sym"] = incoming.sym
        vars(existing)["_implicit_coordinates"] = implicit
        existing.index = incoming.index
        existing.case = incoming.case
        existing.name = incoming.name or existing._registration_name

    def add_theta(self, name: str, theta: T):
        """
        Register a theta owner only after its full bounds payload validates.
        """
        if not self._check_new_owner(name, theta):
            return
        bounds = theta._validated_bounds()
        theta.name = theta._derived_name or name
        theta._birth_validated(bounds, n_start=self.n_thetas)
        theta.n = self.n_theta_sets
        self._bind_element(name, theta)
        self.names_theta_sets.append(name)
        self.theta_sets.append(theta)
        self._register_members(self.thetas, theta)
        self.n_theta_sets += 1
        self.n_thetas += len(theta)

    def update_theta(self, constraint: C):
        """Resolve retained owner/coordinate terms into shared theta columns.

        Construction records RHS signs and coefficients independently of tree
        shape. Register anonymous roots once, then resolve each scalar row;
        never replace expression operands or create scaled interval owners.
        """
        function = constraint.function
        if not isinstance(function, Func):
            return
        for theta in function.rhs_thetas:
            if not self._bound_here(theta):
                self.add_theta(name=f"θ{self.n_theta_sets}", theta=theta)
        bind_rows(constraint)

    def mutate_theta(self, theta_ex: T, theta_new: T):
        """
        Append accepted theta coordinates, preserving old bounds and identity.
        """
        self._check_update(theta_ex, theta_new)
        bounds = theta_new._validated_bounds()
        accepted = [
            (key, pair)
            for key, pair in zip(theta_new.map, bounds)
            if key is not None and key not in theta_ex.map
        ]
        if hasattr(theta_ex, "_symbol_storage"):
            self.n_thetas += self._grow_native_symbols(
                theta_ex,
                theta_new,
                [key for key, _ in accepted],
                start=self.n_thetas,
                registry=self.thetas,
                bounds=[pair for _, pair in accepted],
            )
            return
        index = theta_ex._merged_index(theta_new)
        members = [
            theta_ex._new_member(
                key,
                len(theta_ex) + offset,
                self.n_thetas + offset,
                pair,
            )
            for offset, (key, pair) in enumerate(accepted)
        ]
        if members:
            theta_ex.map.update(
                (key, member) for (key, _), member in zip(accepted, members)
            )
            theta_ex._.extend(members)
            theta_ex.index = index
            theta_ex.n_splices += 1
            self._register_members(
                self.thetas,
                theta_ex,
                len(theta_ex) - len(members),
            )
            self.n_thetas += len(members)
            self.optimized = False

    def add_function(self, name: str, function: Func):
        """
        Add a function set to the program

        :param name: name of function
        :type name: str
        :param function: function object
        :type function: F
        """
        self._check_expression_owners(function)
        self.names.append(name)
        self._function_slots.append(len(self.function_sets))
        self.names_function_sets.append(name)
        # give the function a name
        # but do not add it to name
        # we want the hash to the equation
        # but the attribute name to be name
        function.pname = name
        # This is the nth function set (0 indexed)
        function.n = self.n_function_sets
        # update the number of function sets
        self.n_function_sets += 1
        # update the list of functions
        self.function_sets.append(function)

        # Native spans record membership without constructing scalar rows.
        if isinstance(self.functions, symbol_storage.SymbolRegistry):
            self.functions.add(function)
        else:
            # Registration requires populated rows; numbering still raises on
            # incomplete expressions instead of silently dropping placeholders.
            self.functions.extend(cast("list[Func]", function._))
        self._number_function_rows(function, self.n_functions)
        self.n_functions += len(function)

    @staticmethod
    def _number_function_rows(function, start):
        """Number deferred rows without forcing scalar materialization."""
        if "_symbolic_expr" in vars(function):
            native_registry.number_symbolic(function, start)
            return
        if (
            "_native_batch" in function.__dict__
            or "_native_registered" in function.__dict__
        ) and "_legacy_cache" not in function.__dict__:
            function._native_number_start = start
            return
        for position, row in enumerate(function):
            row.n = start + position

    def replace_function(
        self, function_ex: Func, function_new: Func, *, name=None
    ):
        """Replace a named function independently of all objective slots."""
        self._check_expression_owners(function_new)
        name = name or function_ex.pname
        slot = self.names_function_sets.index(name)
        function_new.n, function_new.pname = slot, name
        self.function_sets[self._function_slots[slot]] = function_new
        self.functions = symbol_storage.SymbolRegistry()
        for index, position in enumerate(self._function_slots):
            root = self.function_sets[position]
            if root is function_ex:
                root.n, root.pname = index, self.names_function_sets[index]
            self._number_function_rows(root, len(self.functions))
            self.functions.add(root)
        self.n_functions = len(self.functions)
        self.optimized = False

    def add_constraint(self, name: str, constraint: C):
        """
        Adds a constraint set to the program

        :param name: name of constraint
        :type name: str
        :param constraint: constraint object
        :type constraint: C
        """
        self._check_expression_owners(constraint.function)
        registration.validate_expression(constraint.function)
        # Validate anonymous owners before bookkeeping, while keeping the
        # public name order: the constraint precedes its generated thetas.
        name_position = len(self.names)
        register_pending(self, constraint.function, constraint_name=name)
        if name_position == len(self.names):
            self.names.append(name)
        else:
            self.names.insert(name_position, name)
        self._constraint_slots[name] = len(self.constraint_sets)
        self.names_constraint_sets.append(name)
        # give the constraint a name
        # but do not add it to name
        # we want the hash to the equation
        # but the attribute name to be name
        if constraint.n is not None:
            vars(constraint)["_shared_relation"] = True
        constraint.pname = name
        # This is the nth constraint set (0 indexed)
        constraint.n = self.n_constraint_sets
        # update the number of constraint sets
        self.n_constraint_sets += 1
        # update the list of constraints
        if self.constraint_sets and native_registry.group(
            self.constraint_sets[-1]
        ) > native_registry.group(constraint):
            self._ordered_constraints = False
        self.constraint_sets.append(constraint)

        constraint.update_variables()

        if "constraints" in vars(self):
            self.constraints.add(constraint)
        self._number_function_rows(constraint, self.n_constraints)

        # update the number of constraints
        self.n_constraints += len(constraint)

        if self._constraint_has_thetas(constraint):
            # if the constraint has thetas in them
            # then update the thetas in the function
            self.update_theta(constraint)
        registration.commit(self, relation=constraint)
        attach_history(self, constraint)
        self.optimized = False

    @staticmethod
    def _constraint_has_thetas(constraint):
        """Bind numerical thetas only for ordinary compiled constraints."""
        function = constraint.function
        if function.__dict__.get("_symbolic_expr") is not None:
            return False
        if "_native_registered" in constraint.__dict__:
            return False
        return bool(getattr(function, "rhs_thetas", ()))

    def replace_constraint(
        self, constraint_ex: C, constraint_new: C, *, name=None
    ):
        """Replace one declaration slot and keep surviving aliases active."""
        self._check_expression_owners(constraint_new.function)
        registration.validate_expression(constraint_new.function)
        name = name or constraint_ex.pname
        slot = self._constraint_slots[name]
        register_pending(self, constraint_new.function, constraint_name=name)
        if constraint_ex.category != "General":
            constraint_new.categorize(constraint_ex.category)
        if (
            constraint_new.n is not None
            and constraint_new is not constraint_ex
        ):
            vars(constraint_new)["_shared_relation"] = True
        constraint_new.n, constraint_new.pname = slot, name
        self.constraint_sets[slot] = constraint_new
        vars(self).pop("constraints", None)
        constraint_ex.unregister_variables()
        if vars(constraint_ex).get("_shared_relation"):
            self._restore_aliases(constraint_ex)
        constraint_new.update_variables()
        self.n_constraints += len(constraint_new) - len(constraint_ex)
        self._update_numbers(constraint_ex, constraint_new)
        if self._constraint_has_thetas(constraint_new):
            self.update_theta(constraint_new)
        registration.commit(self, relation=constraint_new)
        detach_history(constraint_ex)
        attach_history(self, constraint_new)
        self.optimized = False

    def _restore_aliases(self, previous):
        """Retain independent slots that still refer to the old object."""
        for i, remaining in enumerate(self.constraint_sets):
            if remaining is previous:
                previous.n, previous.pname = i, self.names_constraint_sets[i]
                previous.update_variables()

    def _update_numbers(self, old, new):
        """Only a changed row layout can shift the numbering of siblings."""
        start = vars(old).get("_native_number_start")
        if (
            self._ordered_constraints
            and start is not None
            and len(old) == len(new)
            and native_registry.group(old) == native_registry.group(new)
            and not vars(old).get("_shared_relation")
        ):
            self._number_function_rows(new, start)
        else:
            self._number_constraint_rows()

    def add_objective(self, objective: O):
        """
        Activate the newest objective and retain older objects as solve
        history.

        :param objective: objective object
        :type objective: O
        """
        self._check_expression_owners(objective.function)
        registration.validate_expression(objective.function, relation=False)
        if self.active_objective is not None:
            self.active_objective.unregister_variables()
        self.names.append(objective.pname)
        self.names_objectives.append(objective.pname)
        # This is the nth objective set (0 indexed)
        objective.n = self.n_objectives
        # update the number of objective sets
        self.n_objectives += 1
        # update the list of objectives
        self.objectives.append(objective)
        vars(objective)["_display_function"] = objective.function
        self.function_sets.append(objective.function)
        objective.update_variables()
        registration.commit(self, objective=True)
        self.optimized = False

    @property
    def active_objective(self) -> O | None:
        """Return the newest objective, shared by matrix and export paths."""
        return self.objectives[-1] if self.objectives else None

    def _populate_index(self, name, value):
        """Attach the validated members of a new axis."""
        if len(value.members) == 1 and str(value.members[0]) == name:
            value._ = [value]
            value.case = ICase.SELF
        elif value.ordered:
            value.birth_elements()
        else:
            self.add_indices(value)

    def _extend_index(self, existing: I, incoming: I) -> None:
        """Append each new name once and retain its original label."""
        if existing.ordered or incoming.ordered:
            message = "Index merges require named coordinates"
            raise ValueError(message)
        labels = {str(v): v for v in existing.members}
        additions = []
        for item in incoming.members:
            key = str(item)
            if key not in labels:
                additions.append(item)
                labels[key] = item
        if additions:
            self.add_indices(existing, additions)
            existing.members = (*existing.members, *additions)
            existing.size = len(existing.members)

    def _register_element(self, name: str, value: P | V | T) -> None:
        """Dispatch fresh roots with concrete constructor types."""
        if isinstance(value, P):
            self.add_parameter(name, value)
        elif isinstance(value, V):
            self.add_variable(name, value)
        else:
            self.add_theta(name, value)

    def _mutate_element(self, existing: P | V | T, value: P | V | T) -> None:
        """
        Dispatch an update after the assignment check proves matching kinds.
        """
        if isinstance(value, P):
            self.mutate_parameter(cast(P, existing), value)
        elif isinstance(value, V):
            self.mutate_variable(cast(V, existing), value)
        else:
            self.mutate_theta(cast(T, existing), value)

    def _check_expression_owners(self, function) -> None:
        """
        Reject foreign symbolic operands before bookkeeping touches variables.

        Anonymous theta intervals remain supported by constraint registration.
        Numerical coefficients have already been captured by the expression.
        """
        self._check_symbolic_owners(function)
        if "_symbolic_expr" in vars(function):
            self._abstract_declarations = True
        owners = function.__dict__.get("_native_owners")
        if not native_registry.covers(self, owners):
            self._check_unresolved_owners(function, owners)

    def _check_unresolved_owners(self, function, owners) -> None:
        """Validate unbound families and expressions without native handles."""
        variables = (
            [owner.root for owner in owners if not isinstance(owner.root, T)]
            if owners is not None
            else function.variables
        )
        for variable in variables:
            if not self._bound_here(variable):
                message = "Register variables before using them in expressions"
                raise ValueError(message)
        thetas = (
            [owner.root for owner in owners if isinstance(owner.root, T)]
            if owners is not None
            else getattr(function, "rhs_thetas", [])
        )
        for theta in thetas:
            self._bound_here(theta)

    def _check_symbolic_owners(self, function):
        """Allow free coefficients but reject roots bound to other models."""
        if "_symbolic_expr" in vars(function):
            for parameter in chain(
                function.mul_parameters, function.rhs_parameters
            ):
                self._bound_here(parameter)

    def _declare(self, name, value):
        """Register a validated name. Data aliases share a single owner."""
        if isinstance(value, I):
            if "_program_token" not in vars(value):
                self.add_index(name, value)
                self._populate_index(name, value)
        elif isinstance(value, (P, V, T)):
            self._register_element(name, value)
        elif isinstance(value, Func):
            self.add_function(name, value)
        elif isinstance(value, C):
            self.add_constraint(name, value)
        else:
            self.add_objective(value)

    def _merge_declaration(self, name, existing, value):
        """A warning callback may replace the declaration being edited."""
        owner = vars(self).get("_numerical_model")
        generation = owner.generation if owner is not None else None
        result = declarations.merge_rows(name, existing, value)
        if vars(self).get(name) is not existing or (
            owner is not None and generation != owner.generation
        ):
            message = "Program changed during merge warning"
            raise RuntimeError(message)
        return result

    def _edit(self, name, existing, value, merge):
        """Apply a single staged edit after ownership and namespace checks."""
        if isinstance(value, (Func, C)):
            function = value.function if isinstance(value, C) else value
            self._check_expression_owners(function)
            if merge:
                value = self._merge_declaration(name, existing, value)
            else:
                registration.warn(self, declarations.warn_replace, name)
            if isinstance(value, C):
                self.replace_constraint(existing, value, name=name)
            else:
                self.replace_function(existing, value, name=name)
            if merge:
                declarations.refresh_views(existing, value)
            return value
        if merge:
            if isinstance(value, I):
                self._extend_index(existing, value)
            else:
                self._mutate_element(existing, value)
            return existing
        return replace_owner(
            self,
            name,
            existing,
            value,
            lambda key: registration.warn(
                self, declarations.warn_replace, key
            ),
        )

    def _assign(self, name, value):
        """Resolve augmented assignment without applying a second overwrite."""
        merge = isinstance(value, Merge)
        if merge:
            if vars(self).get(name) is not value.target:
                message = "Merge target is not the current declaration"
                raise ValueError(message)
            value = value.incoming
        if isinstance(value, P):
            value = self._local_parameter(value)
        if not merge and vars(self).get(name) is value:
            return
        old = declarations.validate(self, name, value, merge=merge)
        if old is None or isinstance(value, O):
            self._declare(name, value)
        else:
            value = self._edit(name, old, value, merge)
        object.__setattr__(self, name, value)
        if isinstance(value, (V, T)):
            self._commit_domain(value, old, merge)

    def _commit_domain(self, value, old, merge):
        """Fresh decisions already committed before their bound rows."""
        if isinstance(value, T):
            registration.commit(self)
        elif old is not None:
            registration.commit(self, appended=value if merge else None)

    def __delattr__(self, name):
        """Keep derived bounds attached to their original decision order."""
        if name == "effective_bounds":
            message = "Reduced bounds are read-only"
            raise TypeError(message)
        super().__delattr__(name)

    def __setattr__(self, name, value) -> None:
        """
        Register model declarations under their assigned attribute names.

        .. admonition:: Example

            .. code-block:: python

                from gana import I, Prg, V

                p = Prg()
                p.plants = I("north", "south")
                p.production = V(p.plants)
                p.capacity = p.production <= 10
                assert len(p.production) == 2
                assert p.B == [10, 10]
        """
        if name == "effective_bounds":
            message = (
                "Reduced bounds are read-only. Edit the original named bound."
            )
            raise TypeError(message)
        if name == "history_limit":
            history.set_limit(self, value)
            return
        if name == "overwrite":
            declarations.check_policy(value)
        if isinstance(value, (I, P, V, T, Func, C, O, Merge)):
            self._assign(name, value)
        elif isinstance(vars(self).get(name), declarations.KINDS):
            message = f"Cannot change the kind of {name}"
            raise TypeError(message)
        else:
            super().__setattr__(name, value)

    # --------------------------------------------------
    #               Subsets
    # --------------------------------------------------

    @property
    def nncons_sets(self) -> list[C]:
        """non-negativity constraint sets"""
        return [x for x in self.constraint_sets if x.nn]

    @property
    def eqcons_sets(self) -> list[C]:
        """equality constraint sets"""
        return [x for x in self.constraint_sets if not x.leq]

    @property
    def leqcons_sets(self) -> list[C]:
        """less than or equal constraint sets"""
        return [x for x in self.constraint_sets if x.leq and not x.nn]

    def nncons(self, n: bool = False) -> _ConstraintRows | list[int]:
        """Return nonnegativity rows or their assigned program row numbers."""
        if n:
            return [cast(int, x.n) for x in self.constraints if x.nn]
        return [x for x in self.constraints if x.nn]

    @overload
    def eqcons(self, n: Literal[False] = False) -> list[C]:
        """Return equality rows by default."""
        ...

    @overload
    def eqcons(self, n: Literal[True]) -> list[int]:
        """Return assigned equality row numbers when requested."""
        ...

    @overload
    def eqcons(self, n: bool) -> list[int] | list[C]:
        """Support a dynamically selected representation."""
        ...

    def eqcons(self, n: bool = False) -> list[int] | list[C]:
        """Return equality rows or their assigned program row numbers."""
        if n:
            return [cast(int, x.n) for x in self.constraints if not x.leq]
        return [x for x in self.constraints if not x.leq]

    @overload
    def leqcons(self, n: Literal[False] = False) -> list[C]:
        """Return inequality rows by default."""
        ...

    @overload
    def leqcons(self, n: Literal[True]) -> list[int]:
        """Return assigned inequality row numbers when requested."""
        ...

    @overload
    def leqcons(self, n: bool) -> list[int] | list[C]:
        """Support a dynamically selected representation."""
        ...

    def leqcons(self, n: bool = False) -> list[int] | list[C]:
        """Return inequality rows or their assigned program row numbers."""
        if n:
            return [
                cast(int, x.n) for x in self.constraints if x.leq and not x.nn
            ]
        return [x for x in self.constraints if x.leq and not x.nn]

    @overload
    def cons(self, n: Literal[False] = False) -> list[C]:
        """Return constraint objects when row numbers are not requested."""
        ...

    @overload
    def cons(self, n: Literal[True]) -> list[int]:
        """Return solver row numbers when explicitly requested."""
        ...

    @overload
    def cons(self, n: bool) -> list[int] | list[C]:
        """Support callers selecting the representation dynamically."""
        ...

    def cons(self, n: bool = False) -> list[int] | list[C]:
        """
        Return inequality, equality, then non-negativity rows, or their IDs.
        """
        rows = [c for c in self.constraints if c.leq and not c.nn]
        rows.extend(c for c in self.constraints if not c.leq)
        rows.extend(c for c in self.constraints if c.nn)
        if n:
            return [cast(int, c.n) for c in rows]
        return rows

    def nnvars(self, n: bool = False) -> list[int | V]:
        """Return nonnegative variables or their assigned column numbers."""
        if n:
            return [cast(int, x.n) for x in self.variables if x.nn]
        return [x for x in self.variables if x.nn]

    def bnrvars(self, n: bool = False) -> list[int | V]:
        """Return binary variables or their assigned column numbers."""
        if n:
            return [cast(int, x.n) for x in self.variables if x.bnr]
        return [x for x in self.variables if x.bnr]

    def itgvars(self, n: bool = False) -> list[int | V]:
        """Return integer variables or their assigned column numbers."""
        if n:
            return [cast(int, x.n) for x in self.variables if x.itg]
        return [x for x in self.variables if x.itg]

    def nonbnritgvars(self, n: bool = False) -> list[int | V]:
        """Return nonbinary integers or their assigned column numbers."""
        if n:
            return [
                cast(int, x.n) for x in self.variables if x.itg and not x.bnr
            ]
        return [x for x in self.variables if x.itg and not x.bnr]

    def cntbnrvars(self, n: bool = False) -> list[int | V]:
        """Return continuous/binary variables or assigned column numbers."""
        if n:
            return [
                cast(int, x.n) for x in self.variables if not x.itg or x.bnr
            ]
        return [x for x in self.variables if not x.itg or x.bnr]

    def cntvars(self, n: bool = False) -> list[int | V]:
        """Return continuous variables or their assigned column numbers."""
        if n:
            return [
                cast(int, x.n)
                for x in self.variables
                if not x.bnr and not x.itg
            ]
        return [x for x in self.variables if not x.bnr and not x.itg]

    def renumber(self):
        """Assign solver row numbers while retaining native batches."""
        self._require_numerical_formulation("renumber")
        self._number_constraint_rows()

    def _number_constraint_rows(self):
        """Maintain row identities during both display and solver updates."""
        self._ordered_constraints = True
        if native_registry.renumber(self.constraints):
            return
        for n, c in enumerate(self.cons()):
            c.n = n

    # --------------------------------------------------
    #               Matrices
    # --------------------------------------------------

    # Dense compatibility outputs intentionally allocate rows * columns.
    # Use A_sparse for a solver-sized sparse coefficient representation.

    def reuse(
        self, *, solver: bool = False, keep_formulations: bool = False
    ) -> AbstractContextManager["Prg"]:
        """Reuse the last native constraint matrix within a block.

        Objective and domain changes are read on each solve. Native
        coefficient edits can share unchanged rows. Structural changes
        require a new compilation. By default each solve has its own model.
        With solver=True, compatible direct HiGHS solves can update costs
        and small batches of coefficients on the latest model in place.
        Use keep_formulations=True to retain independent models. Every
        successful solve still records a separate solution.

        Treat the live solver as read-only during the block. MPS and Gurobi
        solves create a fresh model. The block releases its cached matrix
        and update data on exit.

        .. code-block:: python

            from gana import Prg, V, inf

            p = Prg()
            p.x, p.y = V(), V()
            p.demand = p.x + p.y >= 10
            with p.reuse(solver=True):
                p.cost = inf(p.x + 2 * p.y)
                p.opt()
                p.cost = inf(2 * p.x + p.y)
                p.opt()
        """
        return native_reuse.reuse(
            self, solver=solver, keep_formulations=keep_formulations
        )

    def _compile_constraints(self):
        """Compile the current native rows in constraint order."""
        self._require_numerical_formulation("_compile_constraints")
        compiled = compile_program(self)
        return self._exact_rows() if compiled is None else compiled

    def _exact_rows(self, *, theta=False):
        """Pass arbitrary-precision occurrences to Rust without narrowing."""
        rows = [
            (list(zip(c.Z, c.F)) if theta else list(zip(c.P, c.A)), c.B)
            for c in self.cons()
        ]
        width = len(self.thetas if theta else self.variables)
        return import_module("gana._native").ExactRows(rows, width)

    @property
    def A_sparse(self):
        """Return detached float64 SciPy CSR coefficients in cons() row order.

        Sparse solver interchange uses floating-point coefficients. A and B
        retain the exact Python integer representation. Explicit zero entries
        may be retained; native compilation never allocates a dense matrix.
        """
        self._require_numerical_formulation("A_sparse")
        compiled = self._compile_constraints()
        if isinstance(compiled, import_module("gana._native").ExactRows):
            return _api.csr_matrix(
                compiled.parts(), shape=compiled.shape, dtype=float
            )
        data, indices, indptr, _ = compiled.views()
        return build_csr(
            _api.csr_matrix, compiled.shape, data, indices, indptr
        )

    @property
    def B(self) -> list[float]:
        """Export RHS bounds, retaining native batches when available."""
        self._require_numerical_formulation("B")
        return self._compile_constraints().rhs()

    @property
    def A(self) -> list[list[float]]:
        """Export dense coefficients, accumulating registered column IDs."""
        self._require_numerical_formulation("A")
        return self._compile_constraints().dense()

    @property
    def F(self) -> list[list[float]]:
        """Export RHS theta coefficients in their independent column space."""
        self._require_numerical_formulation("F")
        compiled = compile_program(self, theta=True)
        if compiled is None:
            compiled = self._exact_rows(theta=True)
        return compiled.dense()

    @property
    def C(self) -> list[float]:
        r"""
        Transpose of the Vector of Objective Coefficients
        :math:`C^{T}`
        """
        self._require_numerical_formulation("C")
        objective = self.active_objective
        if objective is None:
            return []
        current = projection(self)
        # A materialized objective may exceed the solver's packed range.
        # Read those exact occurrences before solver normalization.
        if current is not None and objective._native_matrix_current():
            return current.revision.cost_vector()
        return objective._cost_vector(len(self.variables))

    @property
    def P(self) -> list[list[int]]:
        r"""
        Registered column ordinals of variables :math:`v \in \mathcal{V}`.

        .. admonition:: Example

            The following constraints:

            .. math::

                5 \cdot \mathbf{v}_2 - 3 \cdot \mathbf{v}_3 + 15.2 \leq 0

                \mathbf{v}_0 = 1

                -4 \cdot \mathbf{v}_3 + \frac{\mathbf{v}_1}{13} = 0

            Correspond to:

            .. math::

                P = \begin{bmatrix}
                    2 & 3 \\
                    0 & \\
                    3 & 1
                    \end{bmatrix}
        """
        self._require_numerical_formulation("P")
        return [cast("list[int]", c.P) for c in self.cons()]

    @property
    def Z(self) -> list[list[int]]:
        r"""
        Ordinals of parametric variables :math:`\theta \in \Theta`

        .. admonition:: Example

            The following constraints:

            .. math::

                \mathbf{v}_1 - 2 \cdot \theta_1 + 21 \leq 0

                \mathbf{v}_0 - 7.23 \cdot \theta_0 = 0

                \theta_1  - 2 \cdot \mathbf{v}_0 - 31.56

            Corresponds to:

            .. math::

                Z = \begin{bmatrix}
                    1 \\
                    0 \\
                    1
                    \end{bmatrix}
        """
        self._require_numerical_formulation("Z")
        return [c.Z for c in self.cons()]

    @property
    def G(self) -> list[list[float]]:
        r"""
        Coefficient matrix of inequality (leq) constraints

        .. admonition:: Example

            The following constraints:

            .. math::

                5 \cdot \mathbf{v}_2 - 3 \cdot \mathbf{v}_3 = 0

                -4 \cdot \mathbf{v}_3 + \frac{\mathbf{v}_1}{13} + 0.55 \leq 0

                3.73 \cdot \mathbf{v}_0 - 2 \cdot \theta_1 + 21 \leq 0

        """
        self._require_numerical_formulation("G")
        _G: list[list[float]] = [
            [0] * len(self.variables) for _ in range(len(self.leqcons()))
        ]

        for n, c in enumerate(self.leqcons()):
            for x, a in zip(
                cast("list[int | None]", c.P), cast("list[Number]", c.A)
            ):
                if x is not None:
                    _G[n][x] += a  # Accumulate repeated variable terms.

        return _G

    @property
    def H(self) -> list[list[float]]:
        """
        Coefficient matrix of equality constraints

        h = 0
        """
        self._require_numerical_formulation("H")
        _H: list[list[float]] = [
            [0] * len(self.variables) for _ in range(len(self.eqcons()))
        ]
        for n, c in enumerate(self.eqcons()):
            for x, a in zip(
                cast("list[int | None]", c.P), cast("list[Number]", c.A)
            ):
                if x is not None:
                    _H[n][x] += a  # Accumulate repeated variable terms.
        return _H

    @property
    def NN(self) -> list[list[float]]:
        """One bound row per non-negative variable, in declaration order."""
        self._require_numerical_formulation("NN")
        _NN = []
        for column, variable in enumerate(self.variables):
            if variable.nn:
                row = [0.0] * len(self.variables)
                row[column] = -1.0
                _NN.append(row)
        return _NN

    @property
    def A_with_NN(self) -> list[list[float]]:
        """Include finite effective bounds on reduced programs."""
        self._require_numerical_formulation("A_with_NN")
        bounds = self.__dict__.get("effective_bounds")
        return self.A + (self.NN if bounds is None else bounds.matrix())

    @property
    def B_with_NN(self) -> list[float]:
        """Match every effective bound exposed by A_with_NN."""
        self._require_numerical_formulation("B_with_NN")
        bounds = self.__dict__.get("effective_bounds")
        if bounds is not None:
            return self.B + [value for _, _, value in bounds.rows()]
        return self.B + [0] * len(self.nnvars())

    @property
    def CrA(self) -> list[list[float]]:
        """Critical Region A matrix"""
        self._require_numerical_formulation("CrA")
        return import_module("gana._native").theta_box(len(self.thetas))

    @property
    def CrB(self) -> list[float]:
        """Return critical-region bounds validated at theta registration."""
        self._require_numerical_formulation("CrB")
        orient = import_module("gana._native").orient_value
        CrB_ = []
        for t in self.thetas:
            CrB_.append(cast(Number, t.ub))
            CrB_.append(orient(t.lb, True))

        return CrB_

    def make_A_df(self, longname: bool = False) -> "_api.DataFrame":
        """
        Create a DataFrame from the A matrix.

        :param longname: Whether to use long names for variables. Defaults to
            False.
        :type longname: bool

        :return: Columns are the variables, rows are the constraints.
        :rtype: DataFrame
        """
        self._require_numerical_formulation("make_A_df")
        if longname:
            return _api.DataFrame(
                self.A,
                columns=[v.longname for v in self.variables],
                index=[c.longname for c in self.cons()],
            )
        return _api.DataFrame(
            self.A,
            columns=[v.name for v in self.variables],
            index=[c.name for c in self.cons()],
        )

    def make_B_df(self, longname: bool = False) -> "_api.DataFrame":
        """
        Create a DataFrame from the B vector.

        :param longname: Whether to use long names for variables. Defaults to
            False.
        :type longname: bool

        :return: Single column DataFrame with the RHS values.
        :rtype: DataFrame
        """

        self._require_numerical_formulation("make_B_df")
        if longname:
            index = [c.longname for c in self.cons()]
        else:
            index = [c.name for c in self.cons()]

        return _api.DataFrame(self.B, columns=["RHS"], index=index)

    def make_C_df(self, longname: bool = False) -> "_api.DataFrame":
        """
        Create a DataFrame from the C matrix.

        :param longname: Whether to use long names for variables. Defaults to
            False.
        :type longname: bool

        :return: Single row DataFrame with the objective coefficients.
        :rtype: DataFrame
        """

        self._require_numerical_formulation("make_C_df")
        if longname:
            columns = [v.longname for v in self.variables]
        else:
            columns = [v.name for v in self.variables]
        return _api.DataFrame([self.C], columns=columns, index=["Minimize"])

    def make_df(self, longname: bool = False) -> "_api.DataFrame":
        """
        Create a DataFrame from the model.

        :param longname: Use long variable names. Defaults to False.
        :type longname: bool

        :return: A DataFrame with the A matrix, B vector, and C vector.
        :rtype: DataFrame
        """

        self._require_numerical_formulation("make_df")
        if longname:
            index = ["Minimize"] + [c.longname for c in self.cons()]
            columns = [v.longname for v in self.variables] + ["RHS"]
        else:
            index = ["Minimize"] + [c.name for c in self.cons()]
            columns = [v.name for v in self.variables] + ["RHS"]
        data = self.A
        for row, bound in zip(data, self.B, strict=True):
            row.append(bound)

        data = [[*self.C, 0], *data]

        return _api.DataFrame(data, columns=columns, index=index)

    def make_CrA_df(self, longname: bool = False) -> "_api.DataFrame":
        """Pair each theta label with its two critical-region matrix rows."""

        self._require_numerical_formulation("make_CrA_df")
        if longname:
            columns = [t.longname for t in self.thetas]
            index = [name for t in self.thetas for name in [t.longname] * 2]
        else:
            columns = [t.name for t in self.thetas]
            index = [name for t in self.thetas for name in [t.name] * 2]

        return _api.DataFrame(self.CrA, columns=columns, index=index)

    def make_CrB_df(self, longname: bool = False) -> "_api.DataFrame":
        """Repeat theta labels consecutively for critical-region RHS rows."""

        self._require_numerical_formulation("make_CrB_df")
        if longname:
            index = [name for t in self.thetas for name in [t.longname] * 2]
        else:
            index = [name for t in self.thetas for name in [t.name] * 2]

        return _api.DataFrame(self.CrB, columns=["RHS"], index=index)

    def make_F_df(self, longname: bool = False) -> "_api.DataFrame":
        """Creates a DataFrame from the Theta coefficients matrix."""
        self._require_numerical_formulation("make_F_df")
        if longname:
            columns = [t.longname for t in self.thetas]
            index = [c.longname for c in self.cons()]
        else:
            columns = [t.name for t in self.thetas]
            index = [c.name for c in self.cons()]

        return _api.DataFrame(self.F, columns=columns, index=index)

    # --------------------------------------------------
    #               Write
    # --------------------------------------------------
    @staticmethod
    def _write_mps_rows(stream, constraints, objective):
        """Declare the active objective and each exported constraint row."""
        stream.write("ROWS\n")
        objective_row = objective.mps() if objective is not None else "OBJ"
        stream.write(f" N   {objective_row}\n")
        for constraint in constraints:
            kind = "E" if constraint.eq else "L"
            stream.write(f" {kind}   {constraint.mps()}\n")

    @staticmethod
    def _write_mps_entry(stream, column, row, value):
        """Write one coefficient using the existing fixed-field spacing."""
        stream.write(f"    {column:<10}{row:<10}{value}\n")

    def _write_mps_variable(
        self,
        stream,
        variable,
        objective_row,
        coefficients,
        row_ids,
    ):
        """
        Write only declared rows and anchor unused columns with a zero entry.
        """
        column = variable.mps()
        written = False
        for constraint in variable.cons_by:
            if id(constraint) in row_ids:
                self._write_mps_entry(
                    stream,
                    column,
                    constraint.mps(),
                    constraint.matrix[variable.n],
                )
                written = True
        if variable.n in coefficients or not written:
            self._write_mps_entry(
                stream,
                column,
                objective_row,
                coefficients.get(variable.n, 0),
            )

    def _write_mps_columns(self, stream, objective, constraints, columns):
        """Export continuous/binary columns followed by marked integer columns.

        Build the objective map once: recomputing it per variable would make
        exporting a large scalar sum quadratic in the number of terms.
        """
        stream.write("COLUMNS\n")
        coefficients = objective.matrix if objective is not None else {}
        objective_row = objective.mps() if objective is not None else "OBJ"
        row_ids = {id(constraint) for constraint in constraints}
        column_ids = {id(variable) for variable in columns}
        regular, integer_columns = self._mps_column_groups()
        for variable in regular:
            if id(variable) in column_ids:
                self._write_mps_variable(
                    stream,
                    variable,
                    objective_row,
                    coefficients,
                    row_ids,
                )
        integers = [v for v in integer_columns if id(v) in column_ids]
        self._write_mps_integer_columns(
            stream,
            integers,
            objective_row,
            coefficients,
            row_ids,
        )

    def _write_mps_integer_columns(
        self,
        stream,
        integers,
        objective_row,
        coefficients,
        row_ids,
    ):
        """
        Mark a nonempty general-integer group without changing its column IDs.
        """
        if not integers:
            return
        stream.write("    MARK0000  'MARKER'                 'INTORG'\n")
        for variable in integers:
            self._write_mps_variable(
                stream,
                variable,
                objective_row,
                coefficients,
                row_ids,
            )
        stream.write("    MARK0000  'MARKER'                 'INTEND'\n")

    def _write_mps_rhs(self, stream, constraints, objective):
        """
        Export RHS values, including the negated objective constant offset.
        """
        stream.write("RHS\n")
        if objective is not None and objective.constant:
            self._write_mps_entry(
                stream,
                "RHS1",
                objective.mps(),
                -objective.constant,
            )
        for constraint in constraints:
            self._write_mps_entry(
                stream,
                "RHS1",
                constraint.mps(),
                constraint.B,
            )

    def _write_mps_bounds(self, stream, columns):
        """
        Encode each domain directly in one bound vector, without symbolic ==.

        MPS defaults to a zero lower bound, so free columns require FR.
        Integer markers preserve integrality for free general integers.
        """
        stream.write("BOUNDS\n")
        bounds = self.__dict__.get("effective_bounds")
        for variable in columns:
            if bounds is not None:
                bounds.write(stream, variable.n, variable.mps(), variable)
                continue
            if variable.bnr:
                kind, value = "BV", ""
            elif not variable.nn:
                kind, value = "FR", ""
            else:
                kind, value = ("LI" if variable.itg else "LO"), "0"
            stream.write(f" {kind} BND1      {variable.mps():<10}{value}\n")

    def _mps_constraints(self) -> _ConstraintRows:
        """Return compatibility rows included in the solver formulation."""
        bounds = self.__dict__.get("effective_bounds")
        return [c for c in self.cons() if not c._implied_bound(bounds)]

    @timer(logger, kind="generate-mps", with_return=False)
    def mps(self, name: str | None = None):
        """
        Export the active scalar objective, its offset, and constraint rows.
        """
        self._require_numerical_formulation("mps")
        self._require_deterministic()
        output_name = name or self.name
        snapshot = self._native_export()
        if snapshot is not None:
            self._write_native_mps(snapshot, output_name)
            return output_name
        self.renumber()
        constraints = self._mps_constraints()
        objective = self.active_objective
        _, columns = self._solution_columns()
        with open(f"{output_name}.mps", "w", encoding="utf-8") as stream:
            stream.write(f"NAME          {self.name.upper()}\n")
            self._write_mps_rows(stream, constraints, objective)
            self._write_mps_columns(stream, objective, constraints, columns)
            self._write_mps_rhs(stream, constraints, objective)
            self._write_mps_bounds(stream, columns)
            stream.write("ENDATA")
        return output_name

    def _require_deterministic(self):
        """Check parametric dependence before opening any solver file."""
        if self.unit_prices:
            message = "Use solve() for a program with uncertain unit prices"
            raise ValueError(message)
        if self.n_thetas and any(
            has_thetas(c.function)
            if "_native_owners" in vars(c.function)
            else self._constraint_has_thetas(c)
            for c in self.constraint_sets
        ):
            message = "Use solve() for a multiparametric program"
            raise ValueError(message)

    def _native_export(self) -> ExportSnapshot | None:
        """
        Build a transient sparse adapter only for supported native models.
        """
        self._require_numerical_formulation("_native_export")
        if self.unit_prices:
            message = "Use solve() for a program with uncertain unit prices"
            raise ValueError(message)
        return build_native_export(self)

    def _write_native_mps(self, snapshot, name):
        """
        Retain the public MPS file side effect using exact sparse coefficients.
        """
        self._require_numerical_formulation("_write_native_mps")
        renumber_native_export(self)
        with open(f"{name}.mps", "w", encoding="utf-8") as stream:
            snapshot.write(stream, self.name)

    def lp(self):
        """LP File"""
        self._require_numerical_formulation("lp")
        self._require_deterministic()
        with self.gurobi() as model:
            model.write(f"{self.name}.lp")

    # --------------------------------------------------
    #               Optimize
    # --------------------------------------------------

    @timer(logger, kind="optimize", with_return=False)
    def opt(self, using: str = "highs", *, mps: bool = False):
        """Optimize a deterministic program with HiGHS by default.

        HiGHS receives sparse arrays directly when possible. Other models
        use a temporary MPS file. Set ``mps=True`` to keep
        ``<program.name>.mps`` and the row and column names in HiGHS.
        Gurobi (``using="gurobi"``) always retains its MPS file.
        Successful solves append to the same solution history for both solvers.
        """
        self._require_numerical_formulation("opt")
        if using not in ("gurobi", "highs"):
            message = f"Unknown solver {using!r}"
            raise ValueError(message)
        self._require_deterministic()
        self.optimized = False
        self.status = "error"
        columns = None
        if using == "highs":
            backend = self._highs_backend()
            highs_model, snapshot, columns = backend.prepare_solve(
                self, mps=mps
            )
            self._register_solver(highs_model)
            result = backend.optimize(highs_model, columns=columns)
            if result is None:
                self.status = backend.failure_status(highs_model)
        else:
            snapshot = self._native_export()
            gurobi_model = self._build_gurobi(snapshot)
            if snapshot is not None:
                snapshot = SolutionColumns(
                    snapshot.prefixes, self._solution_fingerprint(snapshot)
                )
            self._register_solver(gurobi_model)
            result = self._optimize_gurobi(gurobi_model)
            if result is None:
                self.status = {
                    _api.GRB.INFEASIBLE: "infeasible",
                    _api.GRB.UNBOUNDED: "unbounded",
                    _api.GRB.INF_OR_UNBD: "unbounded_or_infeasible",
                }.get(gurobi_model.Status, "no_solution")
        if result is None:
            logger.warning("🛑 No solution found. Check the model 🛑")
            return False
        values, objective_value, optimal = result
        self.status = "optimal" if optimal else "incumbent"
        if columns is not None:
            self._attach_direct(snapshot, values, objective_value, optimal)
            return self, using
        record = self._capture_solution(
            optimal, snapshot, values, objective_value
        )
        self._attach_solution((values, objective_value), snapshot, record)
        return self, using

    @staticmethod
    def _highs_backend():
        """Load HiGHS only when selected."""
        try:
            from ..backends import highs  # noqa: PLC0415
        except ModuleNotFoundError as error:
            if error.name != "highspy":
                raise
            message = "Install gana[highs] to optimize with HiGHS"
            raise ModuleNotFoundError(message) from error
        return highs

    def _register_solver(self, model):
        """Only solver models participate in scoped history replacement."""
        session = native_reuse.session(self)
        if session is None:
            self._register_formulation(model)
        else:
            session.register(self, model)

    def _register_formulation(self, model):
        """Retain the solver model even when it has no solution."""
        self._require_numerical_formulation("_register_formulation")
        self.formulations[self.n_formulations] = model
        self.n_formulations += 1

    @staticmethod
    def _optimize_gurobi(model: "_api.GPModel"):
        """Read an optimal solution or an available incumbent."""
        model.optimize()
        if not model.SolCount:
            return None
        values = {v.VarName: v.X for v in model.getVars()}
        return values, model.ObjVal, model.Status == _api.GRB.OPTIMAL

    def _capture_solution(
        self,
        optimal: bool,
        snapshot: ExportSnapshot | SolutionColumns | None,
        values: dict[str, Number],
        objective_value: Number,
    ) -> SolutionRecord | None:
        """Capture the metadata for the current deterministic solve."""
        self._require_numerical_formulation("_capture_solution")
        if self.n_thetas:
            return None
        identity = ResultIdentity.capture(self)
        return SolutionRecord(
            format_version=2,
            coordinate_fingerprint=identity.coordinates,
            values=values,
            objective_value=identity.declared(objective_value),
            objective_sense=identity.sense,
            status="optimal" if optimal else "incumbent",
            formulation_fingerprint=self._solution_fingerprint(snapshot),
        )

    def _solution_fingerprint(
        self, snapshot: ExportSnapshot | SolutionColumns | None
    ) -> str:
        """Fingerprint the formulation independently of the solver model."""
        self._require_numerical_formulation("_solution_fingerprint")
        if isinstance(snapshot, SolutionColumns):
            return str(snapshot.fingerprint)
        result = self._matrix_fingerprint(snapshot)
        bounds = self.__dict__.get("effective_bounds")
        return result if bounds is None else bounds.fingerprint(result)

    def _matrix_fingerprint(self, snapshot: ExportSnapshot | None) -> str:
        """Hash the selected matrix before adding any derived bounds."""
        self._require_numerical_formulation("_matrix_fingerprint")
        if snapshot is not None:
            return fingerprint_snapshot(
                snapshot, cache=native_reuse.current(self)
            )

        objective = self.active_objective
        _, selected = self._solution_columns()
        columns = (
            (v.mps(), "B" if v.bnr else ("I" if v.itg else "C"), v.bnr or v.nn)
            for v in selected
        )
        rows = (
            ("=" if c.eq else "<", cast("Number", c.B), c.matrix)
            for c in self._mps_constraints()
        )
        if objective is None:
            return formulation_fingerprint(columns, {}, 0, rows)
        return formulation_fingerprint(
            columns,
            objective.matrix,
            objective.constant,
            rows,
        )

    def _mps_column_groups(self) -> tuple[list[V], list[V]]:
        """
        Partition declarations in one pass, retaining order within each domain.
        """
        regular: list[V] = []
        integers: list[V] = []
        for variable in self.variables:
            group = integers if variable.itg and not variable.bnr else regular
            group.append(variable)
        return regular, integers

    def _solution_columns(self):
        """
        Return full and legacy referenced columns in deterministic MPS order.
        """
        self._require_numerical_formulation("_solution_columns")
        regular, integers = self._mps_column_groups()
        columns = regular + integers
        objective = self.active_objective
        coefficients = objective.matrix if objective is not None else {}
        if "effective_bounds" in self.__dict__:
            return columns, columns
        referenced = [v for v in columns if v.cons_by or v.n in coefficients]
        return columns, referenced

    def _normalize_solution_values(self, values):
        """
        Validate names/lengths before mutation; missing unused columns are
        None.

        Legacy sequences follow MPS order: continuous/binary, then integers.
        They may omit unused columns, as older Gana exports did. Without model
        metadata, positional imports require the original declarations/order.
        """
        columns, referenced = self._solution_columns()
        if not isinstance(values, Mapping):
            if len(values) == len(columns):
                selected = columns
            elif len(values) == len(referenced):
                selected = referenced
            else:
                message = "Solution length does not match exported columns"
                raise ValueError(message)
            values = {v.mps(): value for v, value in zip(selected, values)}
        unknown = values.keys() - {v.mps() for v in columns}
        missing = {v.mps() for v in referenced} - values.keys()
        if unknown or missing:
            message = (
                f"Invalid solution columns: unknown={unknown}, "
                f"missing={missing}"
            )
            raise ValueError(message)
        return [values.get(v.mps()) for v in self.variables]

    def _load_values(
        self,
        sol_and_obj,
        snapshot: ExportSnapshot | SolutionColumns | None = None,
    ):
        """
        Load (column values, objective); store variable history in declaration
        order.
        """
        self._require_numerical_formulation("_load_values")
        values, objective_value = sol_and_obj
        if snapshot is None:
            snapshot = self._native_export()
        if snapshot is not None:
            captured = load_native_results(
                self, snapshot, values, objective_value
            )
            if captured is not None:
                return captured
        solution = self._normalize_solution_values(values)
        self.X[self.n_solutions] = solution
        for variable, value in zip(self.variables, solution):
            variable.X[self.n_solutions] = value
        for constraint in self.constraint_sets:
            constraint.function.solution(n_sol=self.n_solutions)
        self._record_objective(objective_value)
        return None

    def _attach_direct(self, snapshot, pairs, objective, optimal):
        """Store a direct HiGHS result without constructing solver names."""
        self._require_numerical_formulation("native solution import")
        solution = snapshot.scatter(pairs)
        identity = ResultIdentity.capture(self)
        captured = store_native_results(self, solution, objective)
        record = StoredSolution(
            snapshot.prefixes,
            captured,
            identity.declared(objective),
            "optimal" if optimal else "incumbent",
            snapshot.fingerprint,
            identity.coordinates,
            identity.sense,
        )
        self.optimized = True
        self._birth_solution(record)

    def _attach_solution(self, result, snapshot, record):
        """Share validated native values with the versioned export history."""
        captured = self._load_values(result, snapshot)
        if record is not None and captured is not None:
            prefixes = snapshot.prefixes
            # Imports may explicitly include otherwise unused columns.
            # Preserve those records verbatim, including all extra values.
            if len(record["values"]) == len(prefixes) - prefixes.count(0):
                record = StoredSolution(
                    prefixes,
                    captured,
                    record["objective_value"],
                    record["status"],
                    record["formulation_fingerprint"],
                    record.get("coordinate_fingerprint"),
                    record["objective_sense"],
                )
        self.optimized = True
        self._birth_solution(record)

    def export_solution(
        self,
        path: str | Path,
        *,
        n_sol: int | None = None,
    ) -> None:
        """
        Write one stored deterministic result to a versioned JSON file.

        By default, export the latest solution. Pass its zero-based index to
        select an earlier result. Export a result before it leaves the
        retention window. An expired ID raises ValueError without replacing
        the destination. Version 2 stores the objective in the declared
        sense. Version 1 uses the minimization convention.
        Versioned imports and deterministic solves supply the metadata required
        by this format. The destination is replaced after the write succeeds.

        .. admonition:: Example

            .. code-block:: python

                from gana import Prg, V, inf

                def build():
                    model = Prg()
                    model.x = V()
                    model.minimum = model.x >= 4
                    model.cost = inf(model.x)
                    return model

                p = build()
                p.opt()
                p.export_solution("solution.json")
                rebuilt = build()
                rebuilt.import_solution("solution.json")
                assert rebuilt.obj() == 4
        """
        self._require_numerical_formulation("export_solution")
        number = self.n_solutions - 1 if n_sol is None else n_sol
        record = getattr(self, "_solution_records", {}).get(number)
        if record is None:
            message = f"No exportable deterministic solution at index {number}"
            raise ValueError(message)
        destination = Path(path)
        if destination.suffix != ".json":
            message = "Solution export requires a .json destination"
            raise ValueError(message)
        write_record(destination, record)

    def import_solution(self, name: str | Path) -> None:
        """
        Attach a versioned JSON result to a matching deterministic program.

        Version 2 verifies the ordered decision coordinates, objective sense
        and formulation. Version 1 is positional, so it requires the same
        declarations in the same order as the originating program. Legacy
        JSON and pickle files contain (column values, objective value).

        Before adding to history, check domains, effective bounds, rows
        and objective. A producer's optimality claim is not independently
        certified. Invalid solutions raise ValueError without attachment.

        Prefer values keyed by exported names (Vn, or Xn for binary variables).
        Legacy lists use MPS column order, with optional omission of unused
        columns. Positional files must match the original model declarations.

        Pickle files must come from a trusted source: loading them can execute
        Python code. Use JSON when exchanging solution data with other sources.

        :param name: path to the solution file
        :type name: str | Path

        """
        self._require_numerical_formulation("import_solution")
        ext = Path(name).suffix

        if ext == ".json":
            with open(name, encoding="utf-8") as f:
                sol_and_obj = json.load(f)
            if isinstance(sol_and_obj, dict):
                self._import_solution_record(validate_record(sol_and_obj))
                return

        elif ext == ".pkl":
            with open(name, "rb") as f:
                # Approved compatibility path for trusted files only.
                sol_and_obj = pickle.load(f)  # noqa: S301

        else:
            _error_message = "Unsupported file type. Use .json or .pkl"
            raise ValueError(_error_message)

        snapshot = self._native_export()
        validate_import(self, snapshot, *sol_and_obj)
        self._load_values(sol_and_obj, snapshot)

        self.optimized = True
        self._birth_solution()

    def _import_solution_record(self, record: SolutionRecord) -> None:
        """Verify the target before registering a versioned result."""
        self._require_numerical_formulation("_import_solution_record")
        if self.n_thetas:
            message = (
                "A deterministic solution requires a deterministic program"
            )
            raise ValueError(message)
        snapshot = self._native_export()
        if record["formulation_fingerprint"] != self._solution_fingerprint(
            snapshot,
        ):
            message = (
                "Solution formulation fingerprint does not match the program"
            )
            raise ValueError(message)
        value = record["objective_value"]
        if record["format_version"] != 1:
            value = ResultIdentity.capture(self).solver_value(record)
        elif (
            self.active_objective is not None
            and self.active_objective.vector is not None
        ):
            message = "Version 1 cannot identify a vector objective"
            raise ValueError(message)
        validate_import(self, snapshot, record["values"], value)
        self._attach_solution((record["values"], value), snapshot, record)
        self.status = record["status"]

    @timer(logger, kind="solve-mpqp")
    def solve(
        self,
        using: Literal[
            "combinatorial",
            "combinatorial_parallel",
            "combinatorial_parallel_exp",
            "graph",
            "graph_exp",
            "graph_parallel",
            "graph_parallel_exp",
            "combinatorial_graph",
            "geometric",
            "geometric_parallel",
            "geometric_parallel_exp",
        ] = "combinatorial",
    ):
        """Solve the multiparametric program with the selected algorithm."""
        self._require_numerical_formulation("solve")

        m = self.ppopt()

        # PPOPT 1.6.12 explicitly supports MPLPs in solve_mpqp's implementation
        # and docstring, but annotates only MPQP_Program. Keep that documented
        # callable contract without pretending the linear model is quadratic.
        solve_linear = cast(
            Callable[
                [_api.MPLP_Program, _api.mpqp_algorithm], _api.SolverSolution
            ],
            _api.solve_mpqp,
        )
        sol = _api.solve_policy(
            self, m, solve_linear, getattr(_api.mpqp_algorithm, using)
        )
        if not sol.critical_regions:
            region = _api.equality_region(self, m)
            if region is not None:
                sol.add_region(region)
        result = _api.MPSolution(self, sol)
        if result.critical_regions:
            history.record(self, result, "mp")

        return result

    def eval(
        self,
        *theta_vals: float,
        n_sol: int = 0,
        roundoff: int = 4,
    ) -> "_api.VariableMap[float]":
        """
        Evaluates the variable value as a function of parametric variables

        :param theta_vals: separate parameter values or one vector
        :type theta_vals: float
        :param n_sol: solution number, defaults to 0
        :type n_sol: int, optional
        :param roundoff: round off the evaluated value, defaults to 4
        :type roundoff: int, optional

        :returns: mutable mapping keyed by the exact solve-time variables
        :rtype: VariableMap[float]

        :raises ValueError: if number of theta values provided does not match
            number of thetas in the problem
        """
        self._require_numerical_formulation("eval")
        result = self._mp_solution(n_sol)
        dimension = len(result.thetas)
        supplied = nparray(theta_vals).size
        if supplied != dimension:
            message = (
                f"Problem has {dimension} thetas, provided {supplied} values"
            )
            raise ValueError(message)

        variables = result.variables
        try:
            point = result.at(*theta_vals)
        except (LookupError, ValueError) as exc:
            message = "No solution exists for the supplied theta values"
            raise TypeError(message) from exc
        sol = [round(point[v], roundoff) for v in variables]

        self.evaluation.setdefault(n_sol, {})
        self.n_evaluation.setdefault(n_sol, 0)

        self.evaluation[n_sol][point.theta] = sol

        self.n_evaluation[n_sol] += 1

        for n, v in enumerate(variables):
            v.evaluation.setdefault(n_sol, {})

            v.evaluation[n_sol][point.theta] = sol[n]

        return _api.VariableMap(zip(variables, sol, strict=True))

    def _mp_solution(self, n_sol: int) -> "_api.MPSolution":
        """Import raw regions once for programs saved before Gana policies."""
        result = self.solutions[n_sol]
        if isinstance(result, _api.MPSolution):
            return result
        if isinstance(result, _api.SolverSolution):
            converted = _api.MPSolution(self, result, saved=True)
            self.solutions[n_sol] = converted
            return converted
        message = "Evaluation requires a multiparametric solution"
        raise AttributeError(message)

    def lb(self, function: V | Func):
        """Finds the lower bound of a variable or function"""
        self._require_numerical_formulation("lb", function)
        # set the objective to minimizing the variable
        setattr(self, f"min({function})", inf(function))
        self.opt()

    def ub(self, function: V | Func):
        """Finds the upper bound of a variable or function"""
        self._require_numerical_formulation("ub", function)
        # set the objective to maximizing the variable
        setattr(self, f"max({function})", sup(function))
        self.opt()

    def _record_objective(self, solver_value):
        """Attach the declared value only to the objective that was solved."""
        objective = self.active_objective
        if objective is not None:
            objective.X[self.n_solutions] = objective.declared(solver_value)
            self._solved_objectives[self.n_solutions] = objective

    def obj(self, n_sol: int | None = None):
        """Return the last successful deterministic value or a saved result."""
        self._require_numerical_formulation("obj")
        if n_sol is None:
            if not self._solved_objectives:
                return None
            n_sol = next(reversed(self._solved_objectives))
        objective = self._solved_objectives.get(n_sol)
        if objective is None:
            return None
        return objective.output(asfloat=True, n_sol=n_sol)

    # def slack(self):
    #     """Slack in each constraint"""
    #     return {c: c._ for c in self.leqcons()}

    def output(self, n_sol: int = 0, compare=False):
        """Display the selected solution's objective and variable values."""

        self._require_numerical_formulation("output")
        if n_sol not in self.solutions:
            return r"Use .opt() to generate solution"

        display(markdown(rf"# Solution for {self.name}"))

        display(markdown("<br><br>"))
        display(markdown(r"## Objective"))

        if n_sol in self._solved_objectives:
            self._solved_objectives[n_sol].output(n_sol=n_sol)

        display(markdown("<br><br>"))
        display(markdown(r"## Variables"))

        for v in self.variable_sets:
            v.output(n_sol=n_sol, compare=compare)
        return None

    @timer(logger, kind="generate-solution", with_return=False)
    def _birth_solution(
        self, record: SolutionRecord | StoredSolution | None = None
    ):
        """Makes a solution object for the program"""

        self._require_numerical_formulation("_birth_solution")
        _solution = Solution(self.name + "_solution_" + str(self.n_solutions))
        _solution.generations = {
            root.name: vars(root)["_generation"]
            for root in self.variable_sets
            if "_generation" in vars(root)
        }
        _solution.update(self.variables, n_sol=self.n_solutions)

        if record is not None:
            records = self.__dict__.setdefault("_solution_records", {})
            records[self.n_solutions] = record
        history.record(self, _solution, "MIP")

        return self

    def _display_indices(self) -> list[I]:
        """Return nonempty index sets, excluding scalar self-indices."""
        return [
            index
            for index in (getattr(self, "index_sets", None) or ())
            if len(index) != 0 and index.case != ICase.SELF
        ]

    @staticmethod
    def _group_display_categories[Item: _DisplayItem](
        items: Sequence[Item],
    ) -> dict[str, list[Item]]:
        """Group objects without changing order within each category."""
        grouped: dict[str, list[Item]] = {}
        for item in items:
            grouped.setdefault(item.category, []).append(item)
        return grouped

    @staticmethod
    def _display_category_keys(
        grouped: Mapping[str, Sequence[_DisplayItem]],
        category: str | None,
    ) -> list[str]:
        """Select a known category; retain the historical fallback to all."""
        if category and category in grouped:
            return [category]
        return sorted(grouped)

    def _category_display_sections(
        self,
        descriptive: bool,
        category: str | None,
        *,
        notebook: bool,
    ) -> list[_DisplaySection]:
        """Build ordered category sections and retain notebook cache behavior.

        A category may exist only for constraints or only for functions.
        Apply selection independently to each group, including its fallback.
        LaTeX output retains its existing plural titles even for set views.
        """
        constraints = self.cons() if descriptive else self.constraint_sets
        functions = self.functions if descriptive else self.function_sets
        categories = self._group_display_categories(constraints)
        fcategories = self._group_display_categories(functions)
        if notebook:
            self.categories = categories
            self.fcategories = fcategories
        suffix = " Sets" if notebook and not descriptive else "s"
        sections: list[_DisplaySection] = []
        for kind, grouped in (
            ("Constraint", categories),
            ("Function", fcategories),
        ):
            for name in self._display_category_keys(grouped, category):
                sections.append((2, f"{name} {kind}{suffix}", grouped[name]))
        return sections

    def _plain_display_sections(
        self,
        descriptive: bool,
        nncons: bool,
    ) -> list[_DisplaySection]:
        """Select standard sections in their established display order.

        Only descriptive, non-categorical views use the nonnegativity flag.
        Section levels describe LaTeX/Markdown output; notebook sections keep
        their existing uniform level-two headings.
        """
        # Default selectors return rows; n=True selects assigned integer IDs.
        if descriptive:
            return [
                (
                    2,
                    "Inequality Constraints",
                    self.leqcons(),
                ),
                (
                    2,
                    "Equality Constraints",
                    self.eqcons(),
                ),
                (
                    2,
                    "Non-Negative Constraints",
                    cast("Sequence[_DisplayItem]", self.nncons())
                    if nncons
                    else [],
                ),
                (1, "Functions", getattr(self, "functions", None) or ()),
            ]
        return [
            (
                2,
                "Inequality Constraint Sets",
                getattr(self, "leqcons_sets", None) or (),
            ),
            (
                2,
                "Equality Constraint Sets",
                getattr(self, "eqcons_sets", None) or (),
            ),
            (1, "Functions", getattr(self, "function_sets", None) or ()),
        ]

    @staticmethod
    def _latex_heading(level: int, text: str, as_document: bool) -> str:
        """Render a section heading using the requested output syntax."""
        return (
            rf"\{'sub' * (level - 1)}section*{{{text}}}"
            if as_document
            else f"{'#' * (level + 1)} {text}"
        )

    def _latex_intro(self, as_document: bool) -> list[str]:
        """Render nonempty index and objective sections before constraints."""
        lines = []
        indices = [
            index.latex(descriptive=True) for index in self._display_indices()
        ]
        if indices:
            lines.append(self._latex_heading(1, "Index Sets", as_document))
            lines.extend(indices)
        objectives = [
            obj.latex() for obj in (getattr(self, "objectives", None) or ())
        ]
        if objectives:
            lines.append(self._latex_heading(1, "Objective", as_document))
            lines.extend(objectives)
        return lines

    def latex(
        self,
        descriptive: bool = False,
        categorical: bool = False,
        category: str | None = None,
        as_document: bool = False,
    ) -> str:
        r"""Render the program with Markdown or LaTeX document headings.

        A nonempty category enables categorical output. Unknown categories
        preserve the existing fallback to all categories for each object kind.
        """
        lines = [rf"\textbf{{Mathematical Program for }} {self}"]
        lines.extend(self._latex_intro(as_document))
        lines.append(self._latex_heading(1, "Subject to", as_document))
        lines.extend(
            f"${equation}$" for equation in self._price_equations(category)
        )
        if categorical or category:
            sections = self._category_display_sections(
                descriptive,
                category,
                notebook=False,
            )
        else:
            sections = self._plain_display_sections(descriptive, nncons=True)
        for level, title, items in sections:
            if items:
                lines.append(self._latex_heading(level, title, as_document))
                lines.extend(f"${item.latex()}$" for item in items)
        body = "\n\n".join(lines)
        if as_document:
            return rf"""
    \documentclass{{article}}
    \usepackage{{amsmath, amssymb}}
    \usepackage[margin=1in]{{geometry}}
    \begin{{document}}
    {body}
    \end{{document}}
    """.strip()
        return body

    @staticmethod
    def _show_section(
        title: str,
        items: Sequence[I | O | _DisplayItem] | None,
    ) -> None:
        """Emit a nonempty notebook section with its existing leading break."""
        if items:
            display(markdown("<br><br>"))
            display(markdown(rf"## {title}"))
            for item in items:
                item.show()

    def show(
        self,
        descriptive: bool = False,
        nncons: bool = False,
        categorical: bool = False,
        category: str | None = None,
    ):
        """Display the program, preserving headings and category caches.

        Nonnegativity rows are optional only in the plain descriptive view.
        Categorical views keep their existing constraint selection behavior.
        """
        display(markdown(rf"# Mathematical Program for {self}"))
        self._show_section("Index Sets", self._display_indices())
        self._show_section("Objective", getattr(self, "objectives", None))
        display(markdown("<br><br>"))
        display(markdown(r"## s.t."))
        for equation in self._price_equations(category):
            display(math_text(equation))
        if categorical or category:
            sections = self._category_display_sections(
                descriptive,
                category,
                notebook=True,
            )
            for _, title, items in sections:
                display(markdown(rf"### {title}"))
                for item in items:
                    item.show()
        else:
            for _, title, items in self._plain_display_sections(
                descriptive,
                nncons,
            ):
                self._show_section(title, items)

    def draw(self, variable: V | None = None, n_sol: int = 0):
        """Plot a MIP variable or a multiparametric region.

        The region plot needs no variable. MIP callers must supply one;
        preserve the existing failure when it is omitted on that path.
        """
        self._require_numerical_formulation("draw")
        if n_sol in self.sol_types["MIP"]:
            return cast(Solution, self.solutions[n_sol]).draw(
                cast(V, variable)
            )
        elif n_sol in self.sol_types["mp"]:
            return self._mp_solution(n_sol).plot(variable).display()
        else:
            _error_message = f"Solution {n_sol} not found"
            raise ValueError(_error_message)

    # -----------------------------------------------------
    #                    Hashing
    # -----------------------------------------------------

    def __str__(self):
        """Return the program name."""
        # return rf"{self.name}"
        return self.name

    def __repr__(self):
        """Display the program by name."""
        return self.name

    def __hash__(self):
        """Hash the program by name."""
        return hash(str(self))

    def __init_subclass__(cls):
        """Install program representation and hashing on each subclass."""
        for name, method in (
            ("__repr__", Prg.__repr__),
            ("__hash__", Prg.__hash__),
        ):
            setattr(cls, name, method)

    # def __add__(self, other: Self):
    #     """Add two programs"""

    #     if not isinstance(other, Prg):
    #         raise ValueError('Can only add programs')

    #     prg = Prg(name=rf'{self.name}')

    #     for i in (
    #         self.sets.index
    #         + other.sets.index
    #         + self.sets.variable
    #         + other.sets.variable
    #         + self.sets.parameter
    #         + other.sets.parameter
    #     ):
    #         if not i.name in prg.names:
    #             setattr(prg, i.name, i)
    #         else:
    #             if isinstance(i, I) and i.mutable:
    #                 setattr(prg, i.name, getattr(prg, i.name) | i)

    #     for i in (
    #         self.sets.function
    #         + other.sets.function
    #         + self.sets.leqcons()
    #         + self.sets.eqcons()
    #         + other.sets.leqcons()
    #         + other.sets.eqcons()
    #         + self.objectives
    #         + other.objectives
    #     ):
    #         if not i.name in prg.names:
    #             setattr(prg, i.pname, i)

    #     return prg
    # -----------------------------------------------------
    #                    Export
    # -----------------------------------------------------

    @cached_property
    def unit_prices(self) -> "dict[int, _api.UnitPrice]":
        """Price products keyed by the account's registered column."""
        return {}

    def _price_equations(self, category):
        """Render the same cost identities for notebook and LaTeX output."""
        if category in (None, "Calculations"):
            for col, term in self.unit_prices.items():
                price = self.thetas[term.theta].latex()
                usage = self.variables[term.quantity].latex()
                cost = self.variables[col].latex()
                yield rf"{cost} = {term.scale:g} \cdot {price} \cdot {usage}"

    def add_price(
        self, account: V, quantity: V, price: T, *, multiplier: float = 1.0
    ) -> None:
        """Define account = multiplier * unit price * quantity for an MPLP.

        A scalar price is shared across all selected coordinates. Indexed
        prices pair positionally with matching account and quantity selections.
        Declare all three owners in this program before binding. For example,
        with registered scalar variables and a theta bounded by (7.86, 8.89)::

            p.add_price(p.spend, p.consumption, p.unit_price)
            p.objective = inf(p.spend)
            p.solve()
            values = p.eval(8.375)

        The solver uses physical decision columns. Program evaluation also
        returns the priced accounts and their additive totals. A constraint
        that retains a price times a decision is outside the MPLP form.
        """
        if (
            not isinstance(account, V)
            or not isinstance(quantity, V)
            or not isinstance(price, T)
        ):
            message = "A price binding requires two variables and a theta"
            raise TypeError(message)
        if not all(self._bound_here(v) for v in (account, quantity, price)):
            message = (
                "Register the account, quantity and price in this program"
            )
            raise ValueError(message)
        require_numeric_operand(multiplier, "add_price")
        self.unit_prices.update(
            _api.price_terms(
                account, quantity, price, multiplier, self.unit_prices
            )
        )
        self.optimized = False

    def _require_continuous_decisions(self):
        """Reject integer models before an implicit LP relaxation."""
        if any(v.itg or v.bnr for v in self.variables):
            message = "MPLP requires continuous decisions"
            raise ValueError(message)

    def ppopt(self) -> "_api.MPLP_Program":
        """Convert constraints and the active affine objective to ppopt."""
        self._require_numerical_formulation("ppopt")

        # A is the matrix of variable coefficients (including nn constraints)
        # b is the RHS vector (including nn constraints)
        # c is the objective coefficients
        # A_t is the critical region A matrix
        # b_t is the critical region RHS vector
        # F is the matrix of theta coefficients (including nn constraints)
        # H are the parameteric objective coefficients

        if self.unit_prices:
            priced = _api.PricedMPLP(self)
            self.formulations[self.n_formulations] = priced
            self.n_formulations += 1
            return priced

        self._require_continuous_decisions()

        inputs = parametric_inputs(self)
        _mplp = (
            _api.MPLP_Program(**inputs)
            if inputs is not None
            else self._compatibility_mplp()
        )
        self.formulations[self.n_formulations] = _mplp
        self.n_formulations += 1

        return _mplp

    def _compatibility_mplp(self):
        """Preserve structural edits and arbitrary-precision integers."""
        limits = vars(self).get("effective_bounds")
        bounds = None if limits is None else (limits.lower, limits.upper)
        native = import_module("gana._native")
        matrix, rhs, parameters, equalities = native.plain_rows(
            _api.declared_rows(self),
            self.n_thetas,
            bytes(v.nn for v in self.variables),
            bounds,
        )
        objective = self.active_objective
        constant = objective.constant if objective is not None else 0
        return _api.MPLP_Program(
            A=nparray(matrix),
            b=nparray(rhs)[:, None],
            c=nparray(self.C)[:, None],
            c_c=nparray([[constant]]),
            A_t=nparray(self.CrA),
            b_t=nparray(self.CrB)[:, None],
            F=nparray(parameters),
            H=npzeros((self.n_variables, self.n_thetas)),
            equality_indices=equalities,
        )

    @timer(logger, kind="generate-gurobi")
    def gurobi(self) -> "_api.GPModel":
        """
        Build native models through bulk CSR APIs, retaining the MPS artifact.
        """
        self._require_numerical_formulation("gurobi")
        self._require_deterministic()
        return self._build_gurobi(self._native_export())

    def _build_gurobi(self, snapshot: ExportSnapshot | None) -> "_api.GPModel":
        """Construct the solver so a solve can reuse its exported snapshot."""
        self._require_numerical_formulation("_build_gurobi")
        if snapshot is not None:
            self._write_native_mps(snapshot, self.name)
            return snapshot.gurobi(self.name, _api.GPModel, _api.csr_matrix)
        self.mps()
        return _api.gpread(f"{self}.mps")

    # def pyomo(self):
    #     """Pyomo Model"""
    #     if has_pyomo:
    #         m = PyoModel()

    #         for index_set in self.index_sets:
    #             setattr(m, index_set.name, index_set.pyomo())

    #         for v in self.variable_sets:
    #             setattr(m, v.name, v.pyomo())

    #         # for c in self.constraint_sets:

    #         # for c in self.conssets:
    #         #     setattr(m, c.name, c.pyomo(m))

    #         return m
    #     print(
    # 'pyomo is an optional dependency, pip install gana[all] to get optional
    # dependencies'
    #     )
