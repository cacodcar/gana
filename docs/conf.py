# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import sys
import tomllib
from datetime import datetime
from pathlib import Path


sys.setrecursionlimit(10000)


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
# These setting are specific to the package

project = 'Gana'
copyright = str(datetime.now().year)
author = 'Rahul Kakodkar'
# Read the measured source version; publishing metadata changes separately.
release = tomllib.loads(
    (Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text()
)['project']['version']


html_logo = "_static/gana-logo-light.png"
html_title = "Gana"
html_theme_options = {
    # These are specific to the package
    "repository_url": "https://github.com/cacodcar/gana",
    "logo": {
        "image_dark": "_static/gana-logo-dark.png",
        # "text": html_title,  # Uncomment to try text with logo
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/cacodcar/gana",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/gana/",
            "icon": "https://img.shields.io/pypi/dw/gana",
            "type": "url",
        },
    ],
    # "announcement": (
    #     "Put Announcement Here. "
    # ),
    # These are general
    "path_to_docs": "docs",
    "repository_branch": "main",
    "use_edit_page_button": True,
    "use_source_button": True,
    "use_issues_button": True,
    "use_repository_button": True,
    "use_download_button": True,
    # sidenotes are put using the format [^sn1]
    # [^sn1]: text for sidenote 1
    "use_sidenotes": True,
    "launch_buttons": {
        "thebe": True,
        "binderhub_url": "https://mybinder.org",
        "colab_url": "https://colab.research.google.com/",
        "notebook_interface": "classic",  # or "jupyterlab"
        "binder_branch": "main",
        "path_to_docs": "docs/",
        # "deepnote_url": "https://deepnote.com",
    },
}


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration
# These settings can be be copy pasted and are not package specific

master_doc = 'index'


extensions = [
    # Allows executing and rendering Jupyter notebooks using MyST-NB
    # Example:
    # .. jupyter-execute::
    #    print("Hello from a notebook cell")
    "myst_nb",
    # Automatically documents Python modules from docstrings
    # Example: .. automodule:: my_package.mymodule
    "sphinx.ext.autodoc",
    # Allows cross-referencing objects in other projects
    # Example: :ref:`python:os.path` (links to Python stdlib docs)
    "sphinx.ext.intersphinx",
    # Adds links to highlighted source code for documented Python objects
    # Example: [source] links next to classes/functions
    "sphinx.ext.viewcode",
    # Generates summary tables for modules/classes/functions
    # Often used with autosummary_generate=True in conf.py
    "sphinx.ext.autosummary",
    # Adds a "copy" button to code blocks for easy copy-paste
    "sphinx_copybutton",
    # Enables Thebe live code cells in the docs
    # Example: .. jupyter-execute:: (cells become live in HTML)
    "sphinx_thebe",
    # Adds collapsible toggle buttons for content (like details/summary)
    # Example:
    # .. toggle::
    #    Hidden content here
    "sphinx_togglebutton",
    # Add support for bibliographies and citations using .bib files
    # Example usage: :cite:`doe2020`
    # "sphinxcontrib.bibtex",
    # Include TODO notes in your docs without breaking the build
    # Example: .. todo:: Add more examples for the API
    "sphinx.ext.todo",
    # Provides design components like cards, grids, buttons, alerts
    # Example: .. card:: This is a card with some text.
    "sphinx_design",
    # Automatically include and display example scripts or notebooks
    # Example: .. example-code:: examples/example_script.py
    "sphinx_examples",
    # Adds tabbed content for side-by-side examples
    # Example:
    # .. tabs::
    #    .. tab:: Python
    #       print("Hello World")
    #    .. tab:: Bash
    #       echo "Hello World"
    "sphinx_tabs.tabs",
    # Adds Open Graph metadata for social sharing (Twitter, LinkedIn, etc.)
    # Example config:
    # ogp_site_url = "https://mydocs.example.com/"
    # ogp_image = "https://mydocs.example.com/logo.png"
    "sphinxext.opengraph",
]

myst_enable_extensions = [
    # Support for LaTeX math environments like \begin{equation}...\end{equation}
    "amsmath",
    # Enable definition lists (key : value syntax)
    # Example:
    # Term
    #   Definition
    "deflist",
    # Render admonitions (notes, warnings, tips) in HTML
    # Example: !!! note "Tip"
    "html_admonition",
    # Enable images in HTML output with extended Markdown syntax
    # Example: ![alt text](image.png)
    "html_image",
    # Automatically convert URLs into links
    # "linkify",
    # Support $...$ inline math and $$...$$ display math
    "dollarmath",
    # Support colon-fenced code blocks
    # Example:
    # :::python
    # print("Hello")
    "colon_fence",
    # Improve quotation marks in rendered HTML (smart quotes)
    "smartquotes",
    # Enable text replacements, like (C) → ©
    "replacements",
    # Enable substitution syntax for custom placeholders
    # Example: {substitution_name}
    "substitution",
]

add_module_names = False

autosummary_context = {
    "skip_module_names": True,
}



exclude_patterns = [
    '_build',
    'Thumbs.db',
    '.DS_Store',
    'jupyter_execute',
    '**.ipynb_checkpoints',
]

autosummary_generate = True
# Document Gana definitions and explicit public exports, rather than every
# imported NumPy, pandas, or solver implementation symbol.
autosummary_imported_members = False
autosummary_ignore_module_all = False
autodoc_inherit_docstrings = True
autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
    'inherited-members': True,
}
autodoc_member_order = 'bysource'

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# Work around inactive sidebar toggle handlers in some book-theme builds.
# MyST-NB registers the same parser for Markdown and notebook sources.
source_suffix = {".rst": 'restructuredtext', ".md": 'myst-nb', ".ipynb": 'myst-nb'}

suppress_warnings = [
    "ref.python",  # suppress all ambiguous cross-reference warnings in Python domain
]

# thebe_config = {"codemirror-theme": "ayu-dark"} # does not work


# -----# Bibtex configuration-------------------------------------------------------
# bibtex_bibfiles = ["refs.bib", "frameworks.bib"]
# bibtex_default_style = "unsrt"


# Include Python syntax that users can write in a Gana model. Methods
# inherited from Gana's element base also belong on the concrete API pages.
_model_operators = {
    "__abs__", "__add__", "__and__", "__call__", "__contains__", "__eq__",
    "__float__", "__floordiv__", "__ge__", "__getitem__", "__gt__", "__iter__",
    "__le__", "__len__", "__lt__", "__mod__", "__mul__", "__ne__", "__neg__",
    "__or__", "__pos__", "__pow__", "__radd__", "__rfloordiv__", "__rmod__",
    "__rmul__", "__rpow__", "__rsub__", "__rtruediv__", "__sub__",
    "__truediv__", "__xor__",
}


def include_model_operator(app, what, name, obj, skip, options):
    """Show documented modeling operators in the API reference."""
    if what != "class" or not getattr(obj, "__doc__", None):
        return None
    module = getattr(obj, "__module__", "")
    if module == "gana.block.program" and name == "__setattr__":
        return False
    if name in _model_operators and (
        module.startswith(("gana.sets.", "gana.value."))
        or module == "gana.block.solution"
    ):
        return False
    return None


sys.path.insert(0, str(Path(__file__).resolve().parent))
from docutils.utils.math.latex2mathml import tex2mathml
from _examples import STUDIES, GanaLexer, GanaNotebookLexer, battery_results, battery_views


def homepage_math(app, pagename, templatename, context, doctree):
    """The equations in the homepage template are absent from the doctree."""
    if pagename == app.config.root_doc:
        context.update(has_maths_elements=True, tex2mathml=tex2mathml)


def setup(app):
    app.connect("html-page-context", homepage_math, priority=400)
    app.add_lexer("python", GanaLexer)
    app.add_lexer("ipython3", GanaNotebookLexer)
    app.connect("autodoc-skip-member", include_model_operator)


# Import only local build configuration; package APIs come from the installation.
sys.path.insert(0, str(Path(__file__).resolve().parent / "_shared"))
from family_docs import configure

configure(globals(), Path(__file__).resolve().parent)

# Keep the page actions and move navigation and search to the header.
html_sidebars = {"**": []}
html_theme_options["article_header_start"] = []
html_theme_options["article_header_end"] = ["gana-tools.html"]
myst_heading_anchors = 3

# Generate the copyable snippets from source. Solves run in the docs checks.
html_context["battery_views"] = list(battery_views())
html_context["battery_results"] = battery_results()
html_context["studies"] = STUDIES
