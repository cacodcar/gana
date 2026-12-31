"""Filterable warnings for mathematical programs."""


class NumericalWarning(RuntimeWarning):
    """A coefficient spread or residual warrants inspection.

    Gana compares nonzero magnitudes within the matrix and, separately,
    within the objective. A ratio of at least 1e9 triggers a warning.
    This test cannot detect every poorly conditioned formulation.

    The absolute reporting threshold is 1e-9, or a stricter active
    tolerance for unscaled rows, bounds and integer variables. Scaled
    rows use 1e-9 in their own units. A row residual within machine
    epsilon times its largest absolute term is treated as roundoff
    unless it exceeds the active primal tolerance or reaches a full
    unit in raw or scaled coordinates. The diagnostic report retains
    all original measurements. The objective comparison allows
    eight floating-point spacings for rounding below one unit.
    A warning does not determine feasibility or optimality.

    Use Python's warning filters to control this category independently.
    """
