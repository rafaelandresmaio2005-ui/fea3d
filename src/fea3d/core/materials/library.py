"""The material library: YAML files of materials, checked when they are read.

The library that ships with FEA3D (``data/materials.yaml``) has PLA, PETG, ABS, ASA and
TPU, all marked as not calibrated. A user may add files of their own: a material with the
same id as one already read replaces it, so a calibrated PLA overrides the generic one.
Every material is checked for stability (see :mod:`.elasticity`) when it is read.

``fea3d-materials [file.yaml ...]`` lists the library and checks the user's files.
"""

import argparse
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Self

import numpy as np
import yaml
from pydantic import ValidationError, model_validator

from fea3d.core.materials.elasticity import stability_problems, stiffness_matrix
from fea3d.core.schemas.base import Schema, require_unique
from fea3d.core.schemas.material import Material
from fea3d.core.yaml_io import from_yaml

DEFAULT_LIBRARY = Path(__file__).parent / "data" / "materials.yaml"


class MaterialError(ValueError):
    """A material file cannot be read or holds an inadmissible material."""


class MaterialFile(Schema):
    """Contents of one library file."""

    materials: list[Material]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        require_unique((m.id for m in self.materials), "material")
        return self


class MaterialLibrary:
    """Materials by id, read from one or more files (later files override earlier ones)."""

    def __init__(self, materials: dict[str, Material], sources: dict[str, Path]):
        self._materials = dict(materials)
        self._sources = dict(sources)

    def __getitem__(self, material_id: str) -> Material:
        try:
            return self._materials[material_id]
        except KeyError:
            known = ", ".join(self._materials) or "none"
            raise KeyError(f"no material '{material_id}' (known: {known})") from None

    def __contains__(self, material_id: object) -> bool:
        return material_id in self._materials

    def __iter__(self) -> Iterator[Material]:
        return iter(self._materials.values())

    def __len__(self) -> int:
        return len(self._materials)

    @property
    def ids(self) -> list[str]:
        return list(self._materials)

    def source(self, material_id: str) -> Path:
        """File the material was read from."""
        return self._sources[material_id]

    @property
    def uncalibrated(self) -> list[str]:
        return [m.id for m in self if not m.calibrated]


def read_material_file(path: str | Path) -> list[Material]:
    """Materials of one file, each checked for stability."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise MaterialError(f"{path}: cannot be read ({error.strerror})") from None
    try:
        materials = from_yaml(MaterialFile, text).materials
    except yaml.YAMLError as error:
        raise MaterialError(f"{path}: not valid YAML: {error}") from None
    except ValidationError as error:
        raise MaterialError(f"{path}: {error}") from None
    for material in materials:
        if problems := stability_problems(material.elasticity):
            raise MaterialError(
                f"{path}: material '{material.id}' is not stable: " + "; ".join(problems)
            )
    return materials


def load_library(*paths: str | Path, include_default: bool = True) -> MaterialLibrary:
    """The default library, then each file in ``paths`` (same id: the later one wins)."""
    files = ([DEFAULT_LIBRARY] if include_default else []) + [Path(p) for p in paths]
    materials: dict[str, Material] = {}
    sources: dict[str, Path] = {}
    for path in files:
        for material in read_material_file(path):
            materials[material.id] = material
            sources[material.id] = path
    return MaterialLibrary(materials, sources)


def format_library(library: MaterialLibrary) -> str:
    lines = []
    for m in library:
        el = m.elasticity
        smallest = float(np.linalg.eigvalsh(stiffness_matrix(el)).min())
        mark = "calibrated" if m.calibrated else "NOT calibrated"
        lines += [
            f"{m.id}: {m.name}",
            f"  model {m.model_type.value}, {mark}, from {library.source(m.id).name}",
            f"  E1 {el.E1:g}, E2 {el.E2:g}, E3 {el.E3:g} MPa;"
            f" G12 {el.G12:g}, G13 {el.G13:g}, G23 {el.G23:g} MPa",
            f"  stable: stiffness positive definite (smallest eigenvalue {smallest:.4g} MPa)",
        ]
    if library.uncalibrated:
        lines.append(
            f"warning: {len(library.uncalibrated)} of {len(library)} materials are not "
            "calibrated; their results are only a first estimate"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-materials",
        description="List the material library and check user material files (YAML).",
    )
    parser.add_argument("files", nargs="*", type=Path, help="user files, read after the default")
    parser.add_argument("--no-default", action="store_true", help="skip the default library")
    args = parser.parse_args(argv)
    try:
        library = load_library(*args.files, include_default=not args.no_default)
    except MaterialError as error:
        print(f"fea3d-materials: {error}", file=sys.stderr)
        return 1
    print(format_library(library))
    return 0


if __name__ == "__main__":
    sys.exit(main())
