.. _installation:

How to Install Gana
===================

What you are going to need:

1. A computer
2. Internet access
3. Will power

Install Gana in the Python environment where you will run your program.
The package includes the HiGHS solver.

.. code-block:: bash

   python -m pip install gana

Check the installation
----------------------

How many whole boxes do we need to hold 2.5 units if each box holds
one unit? Run this in Python in a writable directory.

.. code-block:: python

   from gana import Prg, V, inf

   p = Prg("boxes")
   p.boxes = V(itg=True)
   p.required = p.boxes >= 2.5
   p.cost = inf(4 * p.boxes)
   p.opt()
   print(p.boxes.output(aslist=True), p.obj())

Expect three boxes and a cost of 12. HiGHS also writes ``boxes.mps``.
Continue to :doc:`How to Write a Math Program <elements>`.

Choose a Python version
-----------------------

Use standard CPython 3.12 through 3.15 on Linux, Windows and Apple silicon.
On Intel Macs, use 3.12 or 3.13 for compatible Numba wheels.
Download Python from `python.org <https://www.python.org/downloads/>`_.

Create a separate environment
-----------------------------

On Linux or macOS, run the following commands in the project directory.

.. code-block:: bash

   python3.13 -m venv .venv
   source .venv/bin/activate
   python -m pip install gana

On Windows, use PowerShell. Calling the environment’s Python directly
also works when script activation is disabled.

.. code-block:: powershell

   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install gana

.. _ides:

Run a notebook
--------------

Choose the same interpreter in your editor or notebook kernel. In a
hosted notebook, run ``%pip install gana`` if Gana is missing. Restart the
kernel after changing versions. Check the version used by the kernel
with ``from importlib.metadata import version`` and ``version("gana")``.

The examples here follow the documentation version. If you are using a
released package, choose the matching documentation version. For a source
checkout, use ``python -m pip install .`` in the repository root.

Troubleshooting
---------------

A compatible wheel includes the native extension. A source build needs
`Rust and Cargo <https://www.rust-lang.org/tools/install>`_ 1.88 or newer
and a platform linker. If Python cannot import Gana, use
``python -m pip show gana`` to check the interpreter and installation path.

For a licensed alternative to HiGHS or for multiparametric problems,
see :doc:`How to Choose a Solver <solver>`.
