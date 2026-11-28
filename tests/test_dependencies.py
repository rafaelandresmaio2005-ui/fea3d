"""Every library in ambiente/requirements.in is declared in pyproject.toml and imports."""

import importlib
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Distribution name (as written in requirements.in) -> top-level import name.
IMPORT_NAMES = {
    "PySide6": "PySide6",
    "PySide6-QtAds": "PySide6QtAds",
    "pyvista": "pyvista",
    "pyvistaqt": "pyvistaqt",
    "pydantic": "pydantic",
    "pint": "pint",
    "pyyaml": "yaml",
    "numpy": "numpy",
    "scipy": "scipy",
    "numba": "numba",
    "pyamg": "pyamg",
    "trimesh": "trimesh",
    "manifold3d": "manifold3d",
    "meshio": "meshio",
    "lib3mf": "lib3mf",
    "pytetwild": "pytetwild",
    "gmsh": "gmsh",
    "scikit-fem": "skfem",
    "weasyprint": "weasyprint",
    "jinja2": "jinja2",
    "pyserial": "serial",
    "pytest": "pytest",
    "ruff": "ruff",
}


def _normalize(name: str) -> str:
    """PEP 503 name normalization (PySide6_QtAds == pyside6-qtads)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _names(requirements: list[str]) -> set[str]:
    names = set()
    for line in requirements:
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(_normalize(re.split(r"[\s\[<>=!~;@]", line, maxsplit=1)[0]))
    return names


def _requirements_in() -> set[str]:
    text = (ROOT / "ambiente" / "requirements.in").read_text(encoding="utf-8")
    return _names(text.splitlines())


def _pyproject_requirements() -> set[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = [req for group in project["optional-dependencies"].values() for req in group]
    return _names(project["dependencies"] + extras)


def test_requirements_in_matches_pyproject():
    assert _requirements_in() == _pyproject_requirements()


def test_every_requirement_has_an_import_name():
    assert _requirements_in() == {_normalize(name) for name in IMPORT_NAMES}


@pytest.mark.parametrize("module", sorted(IMPORT_NAMES.values()))
def test_library_imports(module):
    importlib.import_module(module)
