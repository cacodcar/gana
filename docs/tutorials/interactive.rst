How to Compare Plots Interactively
==================================

You need nine units. Each delivery can carry four. If the afternoon
price falls from five dollars to one, which delivery gets smaller?

Choose **afternoon** in the Period menu. Then choose **evening**.
The orders change from 1 to 4 in the afternoon and from 4 to 1 in
the evening. The morning order stays at 4.

.. container:: plot-example

   .. raw:: html

      <p><a href="../_static/plots/orders.html">Open the comparison on its own</a></p>
      <iframe title="Orders before and after the afternoon price cut"
              src="../_static/plots/orders.html" sandbox="allow-scripts"></iframe>

   .. image:: ../_static/plots/orders.png
      :alt: Morning, afternoon and evening orders change from 4, 1, 4 to 4, 4, 1.
      :class: plot-still
      :width: 100%

**Before** is pinned as the reference. The change is the selected
order minus the reference order. Choose **Swap reference** to reverse
the sign or **Unpin** to inspect one schedule at a time.

Capture each order
------------------

Start with the same three deliveries as in the :doc:`plotting guide <plotting>`.
Each order costs its quoted price per unit. There is also a fixed charge
of one dollar for the whole schedule.

.. literalinclude:: ../_static/plots/orders.py
   :language: python
   :start-at: from gana import
   :end-before: # Change the afternoon price

To inspect just this solution in a notebook, run
``interactive(before)`` at the end of a cell. For the second solution,
change the afternoon price, rebuild the bill and solve again. Keep
the same limits on both vertical axes.

.. literalinclude:: ../_static/plots/orders.py
   :language: python
   :start-at: p.price |=
   :end-before: # Compare the orders

Link the two solutions
----------------------

Give each plot a name. The first two entries open together when
``compare=True``. A complete grid can take the place of either plot.

.. literalinclude:: ../_static/plots/orders.py
   :language: python
   :start-at: view = interactive
   :end-before: # Export both formats

End a notebook cell with ``view`` to display the comparison. The two
plots use the same variable and periods, so Gana can match them.
For data from different models, identify the same quantity with the
same ``Series.key``, domain, ordered coordinates and units. See the
:doc:`plotting API <../api>` for a worked example with arrays.

Save a copy
-----------

.. literalinclude:: ../_static/plots/orders.py
   :language: python
   :start-at: view.save

The HTML file contains both schedules. Changing the period reads the
saved values and requires no running Python session. Use the PNG for
a printed report. You can also :download:`download the Python example
<../_static/plots/orders.py>` and run ``python orders.py`` with a Gana
build that provides ``interactive``.
