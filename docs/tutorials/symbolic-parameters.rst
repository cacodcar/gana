Symbolic parameters
===================

Use ``P(sym=True)`` to write a formulation before you know a coefficient,
or to show a letter in an equation even when you know its value. A program
containing a symbolic parameter supports ``show()`` and ``latex()``.
To solve the model, build it with ordinary numerical parameters.

Write an expression
-------------------

``gana.syms`` supplies Greek letters. Use ``ltx`` for custom LaTeX and
``_`` for optional data. Enter the examples in order in a notebook or script.

.. code-block:: python

   from gana import I, P, Prg, V, inf, sigma
   from gana.symbolic.errors import SymbolicProgramError
   from gana.syms import alpha, eta, theta

   capacity = P(sym=True, ltx=r"\bar{q}")
   price = P(sym=True, ltx=r"\pi", _=3.5)
   assert list(capacity) == [None]
   assert float(price) == 3.5
   assert price.latex() == r"\pi"
   assert ((theta + eta) * alpha).latex() == r"(\theta+\eta)\alpha"
   assert ((theta + eta) / alpha).latex() == r"\frac{\theta+\eta}{\alpha}"

A missing value stays unknown through arithmetic. Comparing two parameters
requires numerical values and returns a Boolean. If either value is missing,
the comparison raises ``TypeError``. A comparison such as ``units <= capacity``
with a decision variable instead builds a model constraint.

Each predefined symbol is immutable. Assigning ``model.rate = theta``
binds a local copy, so another program can use the same import independently.
Import ``lambda_`` for :math:`\lambda`. To use :math:`\sigma` alongside
the summation operator, write ``from gana.syms import sigma as spread``.

Allocate purchases across three periods
---------------------------------------

A buyer needs nine units and can accept at most four per period. The
quoted unit prices are 2, 5 and 3. A fixed fee adds one to the total.
Build both versions from the same data so the equations stay in sync.

.. code-block:: python

   def purchases(*, symbolic):
       m = Prg("purchases")
       m.period = I("morning", "afternoon", "evening")
       m.price = P(m.period, _=[2, 5, 3], sym=symbolic, ltx=r"\pi")
       m.order = V(m.period)
       m.limit = m.order <= 4
       m.required = sigma(m.order) == 9
       m.bill = inf(sigma(m.price * m.order) + 1)
       return m

   draft = purchases(symbolic=True)
   assert draft.is_symbolic
   assert list(draft.price) == [2, 5, 3]
   assert draft.price[1].sym
   draft.show()
   print(draft.bill.latex())

With ``sym=True``, each selected price keeps its symbol. Use
``float(draft.price[1])`` to read the assigned second price. Omit
``_=[2, 5, 3]`` in the symbolic version if the quotes are unavailable.

The objective is :math:`\min (\sum_t \pi_t q_t + 1)`, where
:math:`q_t` is the order in period :math:`t`. Multiplication creates an
indexed affine expression. ``sigma`` reduces it to the scalar required by
``inf``. With several axes, ``sigma(expression, over=m.period)`` reduces
only the period axis. Apply ``sigma`` to a variable or affine expression.

Check whether a model can be solved
-----------------------------------

A symbolic parameter blocks numerical operations even when all its values
are assigned. A symbol used only inside a function, constraint or objective
also counts. For example, ``inf(theta * units)`` needs no separate
registration of ``theta``.

.. code-block:: python

   try:
       draft.opt()
   except SymbolicProgramError as error:
       print(error)

   assert draft.n_formulations == draft.n_solutions == 0

The same error protects numerical matrices, model reduction, LP and MPS
export, solver adapters, and solution import and export. Rebuilding with
``symbolic=False`` gives a numerical program. Run the next block in a
working directory where the solver may write ``purchases.mps``.

.. code-block:: python

   plan = purchases(symbolic=False)
   assert not plan.is_symbolic
   plan.opt()
   assert plan.solution.asdict()["order"] == [4, 1, 4]
   assert plan.obj() == 26

The buyer fills the two cheapest periods and buys the remaining unit in
the afternoon. The bill is :math:`4(2)+1(5)+4(3)+1=26`.

Modeling limits
---------------

* ``P(sym=True)`` records the expression as written. Gana does not cancel
  factors, infer signs or substitute values to make a model solvable.
* ``theta`` from ``gana.syms`` is a parameter. Use ``T`` for bounded
  parametric variables. A symbolic coefficient may scale a ``T`` in a
  constraint. Give distinct intervals different names or LaTeX labels
  before forming the expression. Anonymous intervals share a default
  label. Objectives still exclude ``T`` terms, and products of decisions
  remain unsupported.
* Scaling ``x <= y`` by ``theta`` creates the relation
  :math:`\theta(x-y)\leq 0`. It has the same meaning as the original
  only for positive factors. A negative factor gives the reverse
  inequality and zero removes the restriction.

See the :doc:`architecture decision <../architecture/symbolic-parameters>`
for details on model updates and the numerical boundary.
