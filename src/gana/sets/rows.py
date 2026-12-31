"""Selection and reduction of compiled affine rows, preserving coordinates."""

from __future__ import annotations

from collections.abc import Sized
from importlib import import_module
from itertools import product
from typing import cast

from ..indexing.broadcast import _axis
from ..indexing.coordinates import coordinate_positions
from ..indexing.ordered import axis_snapshot
from ..indexing.selection import (
    ProductKeys,
    output_axes,
    output_axis,
    selected_keys,
    shifted_product,
)
from .cases import Elem, FCase
from .function import F, freeze_family
from .index import I


def reduction_coordinates(source):
    """Pair contributing P/T keys with their output slots, including gaps."""
    selection = selected_keys(source)
    if selection is not None:
        output = ProductKeys(output_axes(source.index, selection.axes))
        return selection.positions, output
    if len(source._) != len(source.map) or any(
        hasattr(axis, "_output_members") for axis in source.index
    ):
        return ProductKeys(source.index), ProductKeys(
            output_axes(source.index)
        )
    return source.map, source.map


def reduction_order(axes, keys):
    """Align sparse groups with the retained axis, omitting absent keys."""
    if len(axes) != 1 or not isinstance(axes[0], I) or not keys:
        return None
    retained = axis_snapshot(output_axes(axes)[0])
    return import_module("gana._native").retained_order(
        _axis([key[0] for key in keys]), _axis(retained)
    )


def _member_layout(expression):
    """Preserve repeated selected coordinates when the map has unique keys."""
    selection = selected_keys(expression)
    if selection is not None:
        return expression.index, selection.output
    shifted = shifted_product(expression)
    if shifted is not None:
        return expression.index, ProductKeys(shifted)
    if len(expression.map) != len(expression) and all(expression):
        return expression.index, tuple(row.index for row in expression)
    return expression.index, tuple(expression.map)


def row_layout(expression):
    """Return output axes and row coordinates independently of operand indices.

    Legacy F.index describes all operands. The longest operand supplies the
    output domain under Gana's consecutive-repeat broadcasting convention.
    Prefer symbolic operands to numerical coefficients when lengths tie.
    """
    if hasattr(expression, "_row_layout"):
        return expression._row_layout
    if not isinstance(expression, F):
        return _member_layout(expression)
    if expression.parent is not None:
        axes, keys = row_layout(expression.parent)
        return axes, (keys[expression.pos],)
    operands = [
        (expression.one_type, expression.one),
        (expression.two_type, expression.two),
    ]
    candidates = [
        (kind, v)
        for kind, v in operands
        if v is not None and len(cast("Sized", v)) == len(expression)
    ]
    candidates.sort(key=lambda entry: entry[0] == Elem.P)
    if not candidates:
        message = "Expression has no unambiguous output domain"
        raise ValueError(message)
    return row_layout(candidates[0][1])


def _axis_position(axes, over, position):
    """
    Resolve a reduction axis, honoring explicit position zero and ambiguity.
    """
    if position is not None and (
        type(position) is not int or not 0 <= position < len(axes)
    ):
        message = "Reduction position must match the supplied index"
        raise ValueError(message)
    roles = [(id(axis), id(output_axis(axis))) for axis in axes]
    return import_module("gana._native").reduction_axis(
        roles, id(over), position
    )


def check_row_count(rows, keys):
    """Refuse to lose terms or invent output positions during grouping."""
    if len(rows) != len(keys):
        message = "Row count must match the coordinate count"
        raise ValueError(message)


def _without_axis(items, axis):
    """Drop the reduced dimension from an axis tuple or a coordinate."""
    after = axis + 1
    return items[:axis] + items[after:]


def _groups(keys, axis, offsets, *, keep_empty=False):
    """Attach labels after Rust selects live rows and accumulates offsets."""
    table = coordinate_positions(keys) if axis is not None else None
    groups = import_module("gana._native").subtotals(
        offsets, table.handle if table is not None else None, axis, keep_empty
    )
    for representative, positions, rhs in groups:
        if table is None or axis is None:
            yield (), positions, rhs
        else:
            key = table.key(representative)
            yield _without_axis(key, axis), positions, rhs


class CompiledRows(F):
    """An affine row collection whose coefficients are already compiled.

    Arithmetic uses ordinary F nodes around the collection. Reductions do not
    build a recursive chain of additions or cache intermediate expressions.
    """

    def __neg__(self):
        """Negate compiled rows without traversing a reduction display node."""
        return self * -1

    def _scale_by(self, parameter):
        """
        Scale the compiled coefficients and constants without distribution.
        """
        return F(one=parameter, two=self, mul=True)

    @property
    def longname(self):
        """
        Use the compact reduction or selection label without self-recursion.
        """
        return self.name

    def latex(self):
        """Render a reduction from its source expression and selected axis."""
        if self.issumhow is None:
            return self.name
        source, over, _ = self.issumhow
        axis = "" if over is None else rf"_{{i \in {cast(I, over).ltx}}}"
        return rf"\sum{axis} \left({source.latex()}\right)"


def collect_rows(rows, axes, keys, name):
    """Share scalar rows in an independently indexed expression container."""
    result = CompiledRows()
    result._, result.index = list(rows), (axes,)
    result._row_layout = axes, tuple(keys)
    result.map = {(key,): row for key, row in zip(keys, rows)}
    result.A = [row.A for row in rows]
    result.B = [row.B for row in rows]
    result.P = [row.P for row in rows]
    result._theta_rows = [row._theta_terms for row in rows]
    result.variables = [v for row in rows for v in row.variables]
    result.rhs_thetas = list(
        {
            id(t): t for row in rows for t in getattr(row, "rhs_thetas", ())
        }.values(),
    )
    result.mul_parameters, result.rhs_parameters = [], []
    result.one_type = Elem.F
    result.name = name
    freeze_family(result)
    return result


def _terms(rows, attribute):
    """Flatten one sparse term field without touching coefficient ownership."""
    return [term for row in rows for term in getattr(row, attribute)]


def _sum_row(rows, rhs=0):
    """Concatenate sparse terms and add constants once for a group of rows."""
    row = CompiledRows()
    row.variables = _terms(rows, "variables")
    row.P = [v.n for v in row.variables]
    row.A = _terms(rows, "A")
    row.B = rhs
    row._theta_terms = _terms(rows, "_theta_terms")
    row.rhs_thetas = list(
        {id(owner): owner for owner, _, _ in row._theta_terms}.values(),
    )
    row.one_type = Elem.F
    row._ = [row]
    return row


def simplify(expression):
    """Build independent rows from the current coefficients."""
    axes, keys = row_layout(expression)
    rows = []
    for position, (source, key) in enumerate(
        zip(expression, keys, strict=True)
    ):
        row = _sum_row([source], source.B or 0)
        members = {v.n: v for v in source.variables}
        row.P = [n for n, a in source.matrix.items() if a]
        row.A = [source.matrix[n] for n in row.P]
        row.variables = [members[n] for n in row.P]
        row.index, row.pos = (key,), position
        row.map[row.index] = row
        row.name = str(source)
        rows.append(row)
    result = collect_rows(rows, axes, keys, str(expression))
    for row in rows:
        row.parent = result
    return result


def sum_expression(expression, over=None, position=None):
    """
    Reduce weighted affine rows over all coordinates or one explicit axis.
    """
    axes, keys, axis = (), (), None
    if over is not None:
        axes, keys = row_layout(expression)
        check_row_count(expression, keys)
        axis = _axis_position(axes, over, position)
        axes = _without_axis(axes, axis)
    elif position is not None:
        message = "A reduction position requires an index"
        raise ValueError(message)
    sources = list(expression)
    offsets = [None if row is None else row.B or 0 for row in sources]
    groups = {
        key: _sum_row([sources[i] for i in positions], rhs)
        for key, positions, rhs in _groups(keys, axis, offsets)
    }
    return _subtotal(
        expression, list(groups.values()), axes, tuple(groups), over, position
    )


def sum_theta(source, over, position):
    """Keep original theta keys on non-native and gap-bearing selections."""
    inputs, outputs = reduction_coordinates(source)
    owner = source._owner_root
    if over is None:
        axes, axis = (), None
    else:
        axis = _axis_position(source.index, over, position)
        axes = _without_axis(source.index, axis)
    groups = {}
    check_row_count(inputs, outputs)
    labels = tuple(inputs)
    offsets = [None if any(v is None for v in key) else 0 for key in labels]
    for group, positions, rhs in _groups(
        outputs, axis, offsets, keep_empty=True
    ):
        row = _sum_row([], rhs)
        row._theta_terms = [(owner, labels[n], -1) for n in positions]
        if positions:
            row.rhs_thetas = [owner]
        groups[group] = row
    return _subtotal(
        source, groups.values(), axes, tuple(groups), over, position
    )


def _subtotal(expression, rows, axes, keys, over, position):
    """Preserve the contributing declaration for display and evaluation."""
    label = f"sigma({expression},{over})"
    take = reduction_order(axes, keys)
    if take is not None:
        source_rows = list(rows)
        keys = tuple(keys[n] for n in take)
        rows = [source_rows[n] for n in take]
    for key, row in zip(keys, rows, strict=True):
        row.map[(key,)] = row
    result = collect_rows(rows, axes, keys, label)
    vars(result)["_subtotal_layout"] = result._row_layout
    result.case = FCase.SUM
    result.issumhow = (expression, over, position)
    for n, (key, row) in enumerate(zip(keys, rows, strict=True)):
        row.parent, row.pos, row.index = result, n, (key,)
        row.case, row.issumhow, row.name = result.case, result.issumhow, label
    return result


def select_expression(expression, key):
    """
    Select compiled rows by output coordinates, retaining requested order.
    """
    # Accept both F's historical grouped key and the ordinary E(*indices) form.
    if len(key) == 1 and isinstance(key[0], tuple):
        key = key[0]
    if not all(isinstance(axis, I) for axis in key):
        message = "Expression selection requires one index per output axis"
        raise TypeError(message)
    axes, coordinates = row_layout(expression)
    if len(key) != len(axes):
        message = "Expression selection must match its output dimensions"
        raise ValueError(message)
    lookup = dict(zip(coordinates, expression))
    keys = tuple(product(*key))
    rows = [lookup[coordinate] for coordinate in keys]
    return collect_rows(rows, key, keys, expression.name)
