"""A set of index elements (X)"""

import logging
from collections.abc import Iterator, Sequence
from importlib import import_module
from operator import add as add_operands
from operator import index as integer_index
from operator import is_
from typing import TYPE_CHECKING, Self, SupportsIndex

from ..indexing.ordered import OrderedAxis, OrderedMembers, axis_snapshot
from ..utils._display import display, math_text
from .cases import ICase
from .merge import Mergeable

if TYPE_CHECKING:
    from .constraint import C
    from .function import F
    from .parameter import P
    from .variable import V

logger = logging.getLogger("gana")

# Optional adapters below are disabled; retain their imports and availability
# checks alongside that commented implementation until the adapters return.
# try:
#     from pyomo.environ import RangeSet as PyoRangeSet
#     from pyomo.environ import Set as PyoSet
#
#     has_pyomo = True
# except ImportError:
#     has_pyomo = False
#
# try:
#     from sympy import FiniteSet
#
#     has_sympy = True
# except ImportError:
#     has_sympy = False


class I(Mergeable):
    """
    Set of index elements (X).

    :param members: Members of the Index set.
    :type members: str | int | I, optional
    :param size: Size of the Index set, creates an ordered set if given.
    :type size: int, optional
    :param mutable: If the Index set is mutable. Defaults to False.
    :type mutable: bool, optional
    :param tag: Tag/details. Defaults to None.
    :type tag: str, optional
    :param dummy: If the Index set is a dummy set, elements are created
        immediately. Defaults to False.
    :type dummy: bool, optional

    :ivar _: Elements of the index set
    :vartype _: list[X]
    :ivar tag: Tag/details
    :vartype tag: str
    :ivar ordered: Ordered set flag; None for named scalar members
    :vartype ordered: bool | None
    :ivar name: Name, set by the program
    :vartype name: str
    :ivar n: Number id, set by the program
    :vartype n: int
    :ivar ltx: LaTeX representation
    :vartype ltx: str

    :raises ValueError: If both members and size are given
    :raises ValueError: If indices of elements (P, V) are not compatible
    :raises ValueError: If index set is not ordered and step is given

    .. admonition:: Example

        .. code-block:: python

            from gana import I, Prg

            p = Prg()
            p.day = I("solar", "wind")
            p.night = I("wind", "storage")
            p.shared = p.day & p.night
            p.available = p.day | p.night
            p.exclusive = p.day ^ p.night
            p.day_only = p.day - p.night

            assert [i.name for i in p.shared] == ["wind"]
            assert list(p.available) == [p.solar, p.wind, p.storage]
            assert [i.name for i in p.exclusive] == ["solar", "storage"]
            assert [i.name for i in p.day_only] == ["solar"]
    """

    # region Construction and ownership

    # Declared here because dummy and ordinary construction assign different
    # cases; both paths share the same optional member metadata contract.
    case: ICase | None
    ordered: bool | None
    # Only shifted axes and their slices have distinct output positions.
    _output_members: Sequence
    _shift: tuple[OrderedAxis, tuple[tuple[int, bool], ...]]
    # Hashes remain lazily cached; registration assigns numeric IDs later.
    _hash: int
    # Labels arrive as tuples; derived sets also retain existing index members.
    members: "Sequence[str | int | I]"
    # Registries retain the associated model objects, not their numeric IDs.
    parameters: "list[P]"
    variables: "list[V]"
    functions: "list[F]"
    constraints: "list[C]"

    def __init__(
        self,
        *members: "str | int | I",
        size: int | None = None,
        start: int = 0,
        mutable: bool = False,
        tag: str | None = None,
        ltx: str | None = None,
        dummy: bool = False,
    ):
        """Declare an index before naming or creating its members."""
        self.tag = tag
        self.mutable = mutable
        # set by program
        self.name = "i"
        self.n: int | None = None
        self.start = start

        # this is when children single element sets are created
        # These will be set in ._
        # Members retain all owning axes; shifts/slices retain their source.
        self.parent: "list[I] | I" = []
        self.pos: list[int] = []
        self._: list | OrderedMembers = self._member_buffer(size)

        # if it is a slice
        self.slice: slice | None = None

        # hash passed on along with name
        # self._hash = ''

        if size:
            if members:
                _error_message = (
                    "An index set can either be defined by members or size, "
                    "not both"
                )
                raise ValueError(_error_message)
            self.size = size
            self.members = []
            self.ordered = True

        elif members:
            self.size = len(members)
            self.members = members
            self.ordered = False

        else:
            self._ = []
            self.members = []
            self.ordered = False

        # # compound sets collect a list of children sets
        # # from which they are made
        # self.children: list[Self] = []
        # # These are used for index arrays for function (F) sets
        # self.one: I = None
        # self.two: I = None

        self.parameters = []
        self.variables = []
        self.functions = []
        self.constraints = []

        # if latex name is given
        self._ltx = ltx

        if dummy:
            self.case = ICase.DUMMY
            self.birth_elements()

        else:
            self.case = None

    def birth_elements(self):
        """Birth native ordered members lazily, respecting list edits."""
        self.size = int(self.size)
        if isinstance(self._, OrderedMembers) and not self._:
            self._.birth(self)
            return
        for n in range(self.size):
            self._.append(self._ordered_member(n))

    def _member_buffer(self, size):
        """Limit deferred birth to ordinary native ordered declarations."""
        if size and type(self) is I:
            return OrderedMembers()
        return []

    def __getstate__(self):
        """Copy public metadata; the owning family restores weak provenance."""
        state = self.__dict__.copy()
        state.pop("_ordered_origin", None)
        return state

    def _ordered_member(self, position: int, *, name=None) -> "I":
        """Build a concrete I member without discarded empty-set buffers.

        Ordered members use I's default metadata, not their parent's options.
        Initialize each field once and keep every mutable list independent.
        Ordinary attribute writes retain Python's shared instance-dict keys.
        """
        index = object.__new__(I)
        index.tag = None
        index.mutable = False
        index.name = (
            rf"{self}[{self.start + position}]" if name is None else name
        )
        index.n = None
        index.start = 0
        index.parent = [self]
        index.pos = [position]
        index._ = [index]
        index.slice = None
        index.members = [index.name]
        index.ordered = True
        index.parameters = []
        index.variables = []
        index.functions = []
        index.constraints = []
        index._ltx = None
        index.case = None
        index._hash = hash(index.name)
        index.size = 1
        return index

    def birth_index(
        self, name: str, members: "Sequence[str | int | I]"
    ) -> "I":
        """
        Updates the parent, sets new positions and mutable/ordered attributes

        :param name: Name of the new index set
        :type name: str
        :param members: Members of the new index set
        :type members: Sequence[str | int | I]

        :returns: New index set
        :rtype: I
        """
        # set new members for the index
        index = I()
        # set a name for the new index
        index.name = name
        # update the members of the index
        # doing this from outside avoids creating
        # element index sets (X) again
        index.members = members
        index.ordered = self.ordered
        index.size = len(members)
        index.mutable = self.mutable
        return index

    # endregion

    # region Indexing and selection

    def __getattr__(self, name: str):
        """Build the editable list and labels on inspection."""
        if name not in ("_", "members") or "_shift" not in vars(self):
            raise AttributeError(name)
        axis, step = self._shift
        self._ = _shifted_members(axis, step)
        self.members = [v.name for v in self._ if v is not None]
        del self._shift
        return vars(self)[name]

    def _steps(self, step):
        """Prepend the lookup and retain legacy padded steps on reload."""
        if "_shift" not in vars(self):
            return (step,)
        previous = self._shift[1]
        if not isinstance(previous, tuple):
            previous = (previous,)
        if previous and not isinstance(previous[0], tuple):
            previous = tuple((n, False) for n in previous)
        return (step, *previous)

    def step(self, n: int, *, cyclic: bool = False) -> "I":
        """
        Select the member ``n`` positions away on this ordered axis.

        By default an out-of-range lookup gives ``None``. With ``cyclic=True``
        the lookup wraps within the selected sequence. Each step retains
        its own boundary rule and cannot fill a gap left by a prior step.

        For example, ``p.stock(p.site, p.hour.step(-1, cyclic=True))``
        reads the last hour at the same site for the first output hour.

        :param n: Signed displacement in positions.
        :param cyclic: Wrap at either end of this axis.
        :returns: Shifted members in the original output order.
        """
        if not self.ordered:
            _error_message = (
                "Index set is not ordered, "
                "cannot step up or down the index set"
            )
            raise ValueError(_error_message)
        n = integer_index(n)
        if not n:
            return self

        index = I()
        output = self.__dict__.get("_output_members")
        if output is None:
            output = axis_snapshot(self)
        index._output_members = output
        offset = import_module("gana._native").step_offset(
            len(self), n, cyclic
        )
        step = (offset, cyclic)
        if isinstance(output, OrderedAxis) and (
            "_output_members" not in vars(self) or "_shift" in vars(self)
        ):
            del index._
            del index.members
            index._shift = output, self._steps(step)
        else:
            index._ = _shifted_members(self._, (step,))
            index.members = [i.name for i in index if i is not None]
        index.name, index._ltx = _step_labels(self, n, offset, cyclic)
        index.parent = self
        index.size = len(self)
        index.ordered = True

        return index

    def __getitem__(self, key: SupportsIndex | slice) -> "I":
        """Select a member or a concrete I slice using list index rules."""
        if "_shift" in vars(self) and not isinstance(key, slice):
            return _shifted_member(*self._shift, key)
        if isinstance(key, slice):
            #  if this is a slice [start:stop]
            # generate a new index set for that stretch
            selected = (
                _shifted_members(*self._shift, key)
                if "_shift" in vars(self)
                else self._[key]
            )
            index = I(*selected, mutable=self.mutable, tag=self.tag)
            # mark this as a subset of self
            index.parent = self
            index.slice = key
            if hasattr(self, "_output_members"):
                index._output_members = self._output_members[key]
            # note the start and stops
            if key.start is None:
                index.name = rf"{self.name}[0:{key.stop}]"
            else:
                index.name = rf"{self.name}[{key.start}:{key.stop}]"

            index.ordered = self.ordered
            index._ = selected
            return index
        return self._[key]

    def __iter__(self) -> Iterator:
        """Iterate current members, creating lazy indices as requested."""
        return iter(self._)

    def __len__(self) -> int:
        """Count the positions in the current index."""
        return self.size if "_shift" in vars(self) else len(self._)

    def __contains__(self, other: Self):
        """Test whether an index member belongs to this domain."""
        return True if other in self._ else False

    # endregion

    # region Set operations and index shifts

    def _set_operation(self, other, operator):
        """Intern names once and recover the original members by position."""
        labels: dict[str, int] = {}
        a, b = self.members, other.members
        left = [labels.setdefault(str(item), len(labels)) for item in a]
        right = [labels.setdefault(str(item), len(labels)) for item in b]
        order = import_module("gana._native").set_members(
            left, right, operator
        )
        members = [a[i] if i < len(a) else b[i - len(a)] for i in order]
        name = f"{self.name} {operator} {other.name}"
        if operator == "|" and self.name == other.name:
            name = self.name
        return self.birth_index(name, members)

    def __and__(self, other: Self):
        """Intersect the domains in the left domain's member order."""
        return self._set_operation(other, "&")

    def __or__(self, other: Self):
        """Append previously unseen names in the right domain's order."""
        return self._set_operation(other, "|")

    def __xor__(self, other: Self):
        """Return names in exactly one domain, retaining their order."""
        return self._set_operation(other, "^")

    def __add__(self, other: int | Self):
        """
        Shift an ordered domain by an integer and pad with ``None``.

        .. admonition:: Example

            .. code-block:: python

                from gana import I, Prg

                p = Prg()
                p.hour = I(size=3)
                next_hour = p.hour + 1
                assert next_hour[0] is p.hour[1]
                assert next_hour[-1] is None
        """
        # if other is an integer, step up the index set
        if isinstance(other, int):
            return self.step(other)

        raise NotImplementedError(
            "Addition of Index sets is not implemented. "
            'Use | or the "or" operator for union.\n'
            "+  can be used to step up the index set by an integer.",
        )

    def __sub__(self, other: int | Self):
        """Shift a domain or remove members, keeping scalar skip semantics."""
        if isinstance(other, int):
            if (
                len(self) == 1
                and "_shift" not in vars(self)
                and self._[0] is self
            ):
                return None
            return self.step(-other)

        return self._set_operation(other, "-")

    def __mul__(self, other: Self | tuple | None):
        """Prepend this axis, preserving custom tuple addition behavior."""

        if other is None:
            # This will likely be used mostly for element indices
            # allowing indices to be skipped while generating elements
            return None

        # if other is a tuple, return a tuple with self as the first element
        if isinstance(other, tuple):
            if type(other) is tuple:
                return (self, *other)
            # A subclass may customize reflected addition or iteration.
            return add_operands((self,), other)

        # if other is an Index set, return a tuple of index sets
        return (self, other)

    def __rmul__(self, other: Self | tuple | None):
        """Append this axis while retaining product identities and dispatch."""
        if other is None:
            return None

        if isinstance(other, int):
            # This allows the use of math.prod
            if other == 1:
                return self

        if type(other) is tuple:
            return (*other, self)
        # Retain custom addition and the existing errors for other operands.
        return add_operands(other, (self,))

    # endregion

    # region Comparisons

    # Avoid running instance checks
    def __eq__(self, other: object):
        """Index equality is identity comparison for every operand type."""
        # equality checks for index sets are only done
        # on the basis of names
        return is_(self, other)

    # endregion

    # region Display and export

    @staticmethod
    def _ordered_ltx(parent, position):
        """Format an ordered coordinate from its parent label and offset."""
        return "{" + parent + "_{" + str(position) + "}}"

    @property
    def ltx(self) -> str:
        """LaTeX representation"""
        if self.ordered:
            # this is a true subset, a single index point
            # not a splice or a step
            if self.parent and isinstance(self.parent, list):
                self._ltx = self._ordered_ltx(self.parent[0].ltx, self.pos[0])
            elif not self._ltx:
                self._ltx = self.name.replace("_", r"\_")

        else:
            self._ltx = self.name.replace("_", r"\_")
        return r"{" + self._ltx + r"}"

    def latex(
        self,
        descriptive: bool = True,
        int_not: bool = False,
        dots_limit: int = 5,
    ) -> str:
        """
        LaTeX representation

        :param descriptive: print members of the index set
        :type descriptive: bool, optional
        :param int_not: Whether to display the set in integer notation.
        :type int_not: bool, optional
        :param ddot_limit: Maximum size over which ... is used to represent
            members.
        :type ddot_limit: int, optional

        :returns: LaTeX representation of the index set
        :rtype: str
        """

        if not self.name:
            return ""

        if self.parent:
            return self.ltx

        if self.case == ICase.SELF:
            # if this is a self contained index
            return ""

        if descriptive:
            if self.ordered and int_not:
                members = (
                    rf"\{{ i = \mathbb{{{self.ltx}}} \mid "
                    rf"{self._[0].ltx} \leq i \leq {self._[-1].ltx} \}}"
                )
            else:
                members = (
                    r"{"
                    + (
                        r", ".join(x.latex() for x in self._)
                        if len(self) < dots_limit
                        else (
                            rf"{self._[0].latex()}, \dots ,"
                            rf"{self._[-1].latex()}"
                        )
                    )
                    + r"}"
                )
            return rf"{self.ltx} = \{{ {members} \}}"
        return self.ltx

    def show(
        self,
        descriptive: bool = True,
        int_not: bool = False,
        dots_limit: int = 5,
    ):
        """
        Display the set

        :param descriptive: Print members of the index set
        :type descriptive: bool, optional
        """
        display(math_text(self.latex(descriptive, int_not, dots_limit)))

    def mps(self, pos: int) -> str:
        """
        MPS representation

        :param pos: Position of the member in the set
        :type pos: int

        :returns: MPS representation of the member at position pos
        :rtype: str
        """
        return rf"_{self[pos]}".upper()

    def lp(self, pos: int) -> str:
        """
        LP representation

        :param pos: Position of the member in the set
        :type pos: int
        """
        return rf"_{self[pos]}"

    def __str__(self):
        """Return the index name."""
        return self.name

    def __repr__(self):
        """Display the index by name."""
        return str(self)

    def __hash__(self):
        """Cache the hash of the index name on first use."""
        # this seems to work the fastest
        # not sure how pythonic this is though
        try:
            return self._hash

        except AttributeError:
            self._hash = hash(self.name)
            # self._hash = hash(self.name)
            return self.__hash__()

    # endregion

    # region Legacy export sketches

    # def sympy(self):
    #     """Sympy representation"""
    #     if has_sympy:
    #         return FiniteSet(*[str(s) for s in self._])
    #     logger.warning(
    # "⚠ sympy is an optional dependency, pip install gana[all] to get optional
    # dependencies ⚠"
    #     )

    # def pyomo(self):
    #     """Pyomo representation"""
    #     if has_pyomo:
    #         if self.ordered:
    #             return PyoRangeSet(len(self), doc=self.tag)

    #         return PyoSet(initialize=[i.name for i in self._], doc=self.tag)
    #     logger.warning(
    # "⚠ pyomo is an optional dependency, pip install gana[all] to get optional
    # dependencies ⚠"
    #     )

    # endregion


def _step_labels(axis, n, offset, cyclic):
    """Use the equivalent displacement if decimal conversion is too large."""
    try:
        suffix = f"{n:+}"
    except ValueError:
        suffix = f"{offset:+}"
    name, latex = f"{axis.name}{suffix}", rf"{axis.ltx}{suffix}"
    if cyclic and len(axis):
        return f"({name}) mod {len(axis)}", rf"({latex})\bmod {len(axis)}"
    return name, latex


def _shifted_member(axis, steps, position):
    """Resolve one source with the same boundary rules as compiled windows."""
    width = len(axis)
    source = import_module("gana._native").shift_position(
        width, steps, range(width)[position]
    )
    return axis[source] if source is not None else None


def _shifted_members(axis, steps, selected=None):
    """Resolve labels only for inspection or an explicitly edited sequence."""
    positions = None if selected is None else list(range(len(axis))[selected])
    slots = import_module("gana._native").shift_indices(
        len(axis), steps, positions
    )
    return [axis[n] if n is not None else None for n in slots]
