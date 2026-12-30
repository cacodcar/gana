"""Solution"""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import cast

from ..backends.native.results import SolutionFamily, solution_families
from ..plotting.data import Series
from ..sets.index import I
from ..sets.variable import V


@dataclass
class Solution:
    """A State with its variables filled in

    :param name: Name of the solution
    :type name: str
    """

    name: str = " "

    def __post_init__(self):
        """Start an empty record collection keyed by variable name."""
        self._: dict[str, dict[str, list]] = {}
        self._pending: dict[str, SolutionFamily] = {}
        self.generations: dict[str, int] = {}

    def __setstate__(self, state):
        """Also accept existing pickles containing only eager records."""
        self.__dict__.update(state)
        self.__dict__.setdefault("_pending", {})
        self.__dict__.setdefault("generations", {})

    def asdict(self):
        """Return ordinary value lists without formatting labels or plots."""
        for name, family in self._pending.items():
            if "values" not in self._[name]:
                self._[name]["values"] = family.numbers()
        return {v: record["values"] for v, record in self._.items()}

    def update(self, variable_sets: Sequence[V], n_sol: int = 0):
        """Capture native solutions or append explicit variable lists."""
        if not self._:
            self._pending = solution_families(variable_sets, n_sol)
            if self._pending:
                self._ = {name: {} for name in self._pending}
                return
        for variable in variable_sets:
            self._add_variable(variable, n_sol)

    @staticmethod
    def _empty():
        """Keep public record fields in their established order."""
        return {
            "latex": [],
            "index_latex": [],
            "positions": [],
            "n": [],
            "values": [],
            "index": [],
        }

    def _add_variable(self, variable: V, number: int):
        """Append a scalar from a legacy or manually supplied history."""
        parent = variable.parent
        if parent is None:
            message = "Solution output requires a registered scalar variable"
            raise ValueError(message)
        name = parent.name
        if name not in self._:
            self._[name] = self._empty()
        record = self[name]
        record["latex"].append(variable.latex())
        record["index_latex"].append(r"$" + variable.index_ltx + r"$")
        record["positions"].append(variable.pos)
        record["n"].append(variable.n)
        record["values"].append(variable.X[number] if variable.X else None)
        record["index"].append(self._index_metadata(variable.index))

    @staticmethod
    def _index_metadata(index):
        """
        Retain the established nested coordinate description for plotting.
        """
        return {
            idx.name: {par.name: pos for par, pos in zip(idx.parent, idx.pos)}
            for idx in index
            if isinstance(idx, I)
        }

    def _row(self, name, pos):
        """Respect any edits to previously returned public lists."""
        record = self._[name]
        if name in self._pending:
            row = self._pending[name].row(pos)
            if "values" in record:
                row["values"] = record["values"][pos]
            return row
        return {key: values[pos] for key, values in record.items()}

    def _rows(self, members):
        """Collect just the requested positions, preserving selection order."""
        result = self._empty()
        for name, pos in members:
            row = self._row(name, pos)
            for field, values in result.items():
                values.append(row[field])
        return result

    def __call__(self, variable: V):
        """Read scalar or selected rows without expanding the entire family."""
        owner = variable._owner_root
        if self.generations.get(owner.name, 0) != vars(owner).get(
            "_generation", 0
        ):
            message = "Variable belongs to a different declaration"
            raise KeyError(message)
        if variable.parent:
            row = self._row(variable.parent.name, variable.pos)
            row["index_latex"] = "$" + row["index_latex"] + "$"
            return row
        storage = variable.__dict__.get("_symbol_storage")
        if storage is not None:
            handle = storage.positions.handle
            return self._rows(
                (storage.root.name, handle.id(n)) for n in range(len(handle))
            )
        return self._rows((cast("V", v.parent).name, v.pos) for v in variable)

    def draw(
        self,
        variable: V,
        kind: str = "line",
        font_size: float = 16,
        fig_size: tuple[float, float] = (10, 6),
        linewidth: float = 0.7,
        color: str = "blue",
        grid_alpha: float = 0.3,
        usetex: bool = True,
        x_ticks_lim: int = 20,
    ):
        """Plot the variable set

        :param variable: The variable to plot
        :type variable: V
        :param kind: Type of plot ['line', 'bar'], defaults to 'line'
        :type kind: str, optional
        :param font_size: Font size for the plot, defaults to 16
        :type font_size: float, optional
        :param fig_size: Size of the figure, defaults to (12, 6)
        :type fig_size: tuple[float, float], optional
        :param linewidth: Width of the line in the plot, defaults to 0.7
        :type linewidth: float, optional
        :param color: Color of the line in the plot, defaults to 'blue'
        :type color: str, optional
        :param grid_alpha: Transparency of the grid lines, defaults to 0.3
        :type grid_alpha: float, optional
        :param usetex: Use LaTeX for text rendering, defaults to True
        :type usetex: bool, optional
        :param x_ticks_lim: Maximum number of x-ticks to display, defaults to
            20
        :type x_ticks_lim: int, optional
        """

        data = self(variable)

        hold = self._held_indices(data["index"])

        x = tuple(range(len(data["values"])))
        title = rf"${variable.tag or variable.name}$"
        if hold:
            title += " (" + ", ".join(str(item) for item in hold) + ")"
        options = {
            "title": title,
            "fig_size": fig_size,
            "grid_alpha": grid_alpha,
            "legend": False,
            "rc": {"font.size": font_size, "text.usetex": usetex},
        }
        if len(x) <= x_ticks_lim:
            options["ticks"] = x
            options["tick_labels"] = self._plot_tick_labels(data, hold)
        chart = kind if kind in {"line", "bar"} else "empty"
        record = Series(x, tuple(data["values"]), x)
        plot = import_module("..plotting.plot", __package__)
        plot.Plot(
            (
                plot.Layer(
                    chart, (record,), {"color": color, "linewidth": linewidth}
                ),
            ),
            **options,
        ).render()

    @staticmethod
    def _held_indices(indices):
        """Find fixed coordinates by position, retaining first-seen order.

        The plotting metadata uses ordered coordinate names as dictionary
        keys. Compare those names, not their nested position descriptions.
        """
        unique: dict[int, list] = {}
        for index in indices:
            for position, name in enumerate(index):
                names = unique.setdefault(position, [])
                if name not in names:
                    names.append(name)
        return [names[0] for names in unique.values() if len(names) == 1]

    @staticmethod
    def _plot_tick_labels(data, hold):
        """Strip fixed-coordinate names with the existing LaTeX convention."""
        labels = []
        for original, index in zip(data["index_latex"], data["index"]):
            latex = original
            for name in index:
                if name in hold:
                    latex = latex.replace(name + ",", "").replace(name, "")
            labels.append(latex)
        return labels

    def line(self, **kwargs):
        """Alias for plot with kind='line'"""
        self.draw(kind="line", **kwargs)

    def bar(self, **kwargs):
        """Alias for plot with kind='bar'"""
        self.draw(kind="bar", **kwargs)

    def __getitem__(self, item):
        """
        Look up values and coordinate metadata by variable-set name.

        .. admonition:: Example

            .. code-block:: python

                from gana import Prg, V, inf

                p = Prg()
                p.production = V()
                p.demand = p.production >= 4
                p.cost = inf(p.production)
                p.opt()
                assert p.solution["output"]["values"] == [4]
                assert p.solution(p.production[0])["values"] == 4
        """
        if item in self._pending:
            family = self._pending[item]
            record = self._rows((item, pos) for pos in range(family.size))
            record.update(self._[item])
            self._[item] = record
            del self._pending[item]
        return self._[item]
