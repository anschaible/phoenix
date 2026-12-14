# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html


# -- Project information -----------------------------------------------------

project = 'phoenix'
copyright = '2025, Anna Lena Schaible'
author = 'Anna Lena Schaible'

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "nbsphinx",
    "nbsphinx_link",
    "sphinx_mdinclude",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_rtd_theme",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = []

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []

# The README, included as the introduction, shows the logo from the repository's root.
html_extra_path = ["../phoenix_logo.png"]

# The notebooks fit models for many minutes and need a trained surrogate: show them with the
# outputs they were saved with instead of running them during the build.
nbsphinx_execute = "never"
# Document the modules without importing the heavy optional dependencies (Agama, autocvd).
autodoc_mock_imports = ["agama", "autocvd"]

# The docstrings use the Google ("Args:") and NumPy ("Parameters" + dashes) styles, and a few
# NumPy-style sections of their own.
napoleon_custom_sections = ["Model", "Posterior family", "Preconditioning",
                            "Why not `sample_df_potential`"]


def _escape_absolute_values(app, what, name, obj, options, lines):
    """The docstrings write absolute values as |x|, which reST reads as a substitution."""
    import re
    for i, line in enumerate(lines):
        lines[i] = re.sub(r"(?<![\\|`])\|([^|`\s][^|`]*?)\|(?![|_`])", r"\\|\1\\|", line)


def setup(app):
    """Registers the docstring hook above."""
    app.connect("autodoc-process-docstring", _escape_absolute_values)
