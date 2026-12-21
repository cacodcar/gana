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
   gana.shapes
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
