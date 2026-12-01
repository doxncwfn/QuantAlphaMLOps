"""The package metadata declares what `qam` imports at run time: a non-dev install (`pip install .`) must run
`qam portfolio`, whose strategies import scipy."""
from __future__ import annotations

import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PORTFOLIO = REPO / "src" / "qam" / "portfolio"


def _top_level_imports(folder: Path) -> set[str]:
    names = set()
    for file in folder.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


def _dist(requirement: str) -> str:
    return re.split(r"[\s<>=!~\[;]", requirement, maxsplit=1)[0].lower().replace("_", "-")


def test_portfolio_runtime_imports_are_declared_dependencies():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    declared = {_dist(r) for r in project["dependencies"]}
    third_party = _top_level_imports(PORTFOLIO) - set(sys.stdlib_module_names) - {"qam", "__future__"}
    assert "scipy" in third_party  # the check below covers the import that used to be dev-only
    to_dist = importlib.metadata.packages_distributions()
    undeclared = {}
    for module in sorted(third_party):
        dists = {d.lower().replace("_", "-") for d in to_dist.get(module, [module])}
        if not dists & declared:
            undeclared[module] = sorted(dists)
    assert not undeclared, f"imported under src/qam/portfolio but not in [project] dependencies: {undeclared}"


def test_requirements_txt_mirrors_dependencies_plus_tracking():
    # Kept for a future Modal image, which would install requirements.txt rather than the package metadata: a drift
    # would break `qam` only there.
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    expected = [*project["dependencies"], *project["optional-dependencies"]["tracking"]]
    lines = (REPO / "requirements.txt").read_text().splitlines()
    listed = [line.split("#")[0].strip() for line in lines]
    assert [r for r in listed if r] == expected
