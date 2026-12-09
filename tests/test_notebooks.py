"""The notebooks use only functions that exist, and their code parses.

They download data and take minutes, so they are not run here; this catches a function
renamed or removed in the package and left behind in a notebook.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

import gtfs_access as ga

NOTEBOOKS = sorted((Path(__file__).parents[1] / "docs" / "notebooks").glob("*.ipynb"))


def _code(notebook: Path) -> list[str]:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_code_parses_and_uses_existing_functions(notebook):
    for source in _code(notebook):
        lines = [line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))]
        ast.parse("\n".join(lines))
        for name in re.findall(r"\bga\.([A-Za-z_][A-Za-z0-9_]*)", source):
            assert hasattr(ga, name), f"{notebook.name} uses ga.{name}, which does not exist"


def test_there_are_notebooks():
    assert NOTEBOOKS
