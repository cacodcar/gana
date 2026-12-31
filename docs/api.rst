API Reference
=============

Start a program with :class:`~gana.block.program.Prg`. The top-level imports
are ``Prg``, ``I``, ``P``, ``V``, ``T``, ``sigma``, ``inf`` and ``sup``.

Modeling objects
----------------

* Declare :class:`indices <gana.sets.index.I>`, :class:`parameters <gana.sets.parameter.P>`, :class:`variables <gana.sets.variable.V>` and :class:`parametric variables <gana.sets.theta.T>`.
* Write :class:`functions <gana.sets.function.F>`, :class:`constraints <gana.sets.constraint.C>` and :class:`objectives <gana.sets.objective.O>`.
* Sum over indices with :func:`~gana.operators.sigma.sigma`. Choose a direction with :func:`~gana.operators.composition.inf` or :func:`~gana.operators.composition.sup`.

Programs and results
--------------------

* :meth:`~gana.block.program.Prg.show` and :meth:`~gana.block.program.Prg.latex` display the formulation.
* :meth:`~gana.block.program.Prg.opt` solves a deterministic problem. Inspect the :class:`~gana.block.solution.Solution` or :meth:`~gana.block.program.Prg.crumple` a formulation.
* Use :meth:`~gana.block.program.Prg.reuse` to share the native constraint matrix across successive solves. Pass ``solver=True`` to update compatible HiGHS objectives in place and retain only the latest solver model from that block.
* :meth:`~gana.block.program.Prg.solve` returns a :class:`~gana.block.multiparametric.MPSolution`. Query a :class:`~gana.block.multiparametric.Point` to inspect its :class:`~gana.block.multiparametric.CriticalRegion`.

Plotting
--------

Use :doc:`the plotting guide <tutorials/plotting>` for worked examples.
See :mod:`gana.plotting` for the chart catalogue, ``Series`` and ``snapshot``
for data, ``grid`` for layouts, and ``Plot`` for rendering and export.

Interactive comparison
~~~~~~~~~~~~~~~~~~~~~~

Try the :doc:`interactive orders example <tutorials/interactive>` to see
how a price change moves deliveries between periods.

A single plot or grid can be inspected with ``interactive(plot)``. For a
comparison, give each complete figure a label. Pin a case to hold it
fixed while selecting another one. The change is the selected value
minus the reference, calculated before rounding.

.. code-block:: python

   from gana.plotting import Series, interactive, line

   def supply(values):
       data = Series(
           x=(1, 2), coordinates=(1, 2), values=values,
           key=("power", "grid"), domain=("hour",),
           label="Grid", unit="MWh", xlabel="Hour",
       )
       return line(data, ylim=(0, 6), marker="o")

   view = interactive(
       {"Base": supply((1, 4)), "Revised": supply((2, 3))},
       selector="Schedule",
       compare=True,
   )
   view.save("comparison.html")

Select a coordinate on the graph or use the keyboard in the coordinate
menu. The table reports observations, including zeros and missing values.
For a stacked bar it reports each contribution independently. Use **Full
precision** to inspect the recorded values. The first two cases open
together when ``compare=True``. Pass ``captions`` as a mapping from
case labels to text for whole-case quantities, such as the total cost.

For separately prepared figures, assign matching ``Series.key`` values to
the same physical quantity. Supply the same domain, ordered coordinates,
displayed abscissas and units. Gana keeps incompatible profiles separate.
Duplicate coordinates and ambiguous series keys cannot define a unique
difference. Choose common axis limits explicitly when comparing magnitudes.

In a notebook, end the cell with ``view`` or use ``view.display()``.
The snapshot embeds all supplied cases and requires no live kernel or
network. Share only results intended for the reader. The standalone file
retains static figures with scripting disabled. The interactive view
supports lines, steps, bars, scatter, overlays, grids and two-parameter
region maps on linear axes. Use the original figure for PDF, SVG or PNG
export.

Modules
-------

.. autosummary::
   :toctree: _autosummary
   :recursive:
   :caption: API
   :nosignatures:

   gana
   gana.block
   gana.block.multiparametric
   gana.isolated
   gana.plotting
   gana.operators
   gana.sets
   gana.syms
   gana.symbolic.errors
   gana.utils
   gana.value
   gana.types
   gana.backends
   gana.indexing
   gana.storage
   gana.storage.members
   gana.storage.parameters
   gana.storage.symbols

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

Explicit conversion
-------------------

Use ``as_gana(value)`` for a bound variable, selection, affine expression
or wrapper implementing ``__gana__()``. The hook must return an existing
native handle directly. Native inputs retain identity. Numeric arithmetic
does not use this protocol. Call ``validate_same_program(*expressions)``
to check native owners without registering an objective or constraint.
Selections must have bound members. The ownership check includes theta
terms and symbolic parameters. A numeric coefficient already captured by
an expression carries no live ownership requirement.
