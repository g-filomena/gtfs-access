"""Sphinx configuration for the gtfs-access documentation."""

from __future__ import annotations

import sys
from pathlib import Path

# -- Path setup --------------------------------------------------------------

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

import gtfs_access  # noqa: E402

# -- Project information -----------------------------------------------------

project = "gtfs-access"
copyright = "2026, Gabriele Filomena"
author = "Gabriele Filomena"
release = gtfs_access.__version__
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "nbsphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
]

# GitHub-style anchors for Markdown headings.
myst_heading_anchors = 3

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "geopandas": ("https://geopandas.org/en/stable", None),
    "shapely": ("https://shapely.readthedocs.io/en/stable", None),
    "networkx": ("https://networkx.org/documentation/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
intersphinx_timeout = 10
intersphinx_disabled_reftypes = ["*"]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints", "**/cache"]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

# The notebooks need local GTFS feeds and OpenStreetMap downloads: they are stored with their
# outputs and never run during the build.
nbsphinx_execute = "never"
nbsphinx_allow_errors = False
nbsphinx_widgets_path = ""

# -- Options for HTML output -------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "github_url": "https://github.com/g-filomena/gtfs_access",
    "navigation_depth": 4,
    "show_prev_next": True,
    "show_toc_level": 2,
}

# -- Extension configuration -------------------------------------------------

autosummary_generate = True
autosummary_imported_members = False

autodoc_typehints = "none"
autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
