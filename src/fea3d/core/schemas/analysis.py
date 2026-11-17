"""Analysis settings: fidelity level and design targets."""

from enum import StrEnum
from typing import Annotated

from annotated_types import Ge

from fea3d.core.schemas.base import Schema
from fea3d.core.units import PositiveLength


class FidelityLevel(StrEnum):
    N1 = "N1"  # homogenised regions, tetrahedra
    N2 = "N2"  # G-code voxels with local bead orientation, hexahedra


class AnalysisSettings(Schema):
    level: FidelityLevel = FidelityLevel.N1
    target_safety_factor: Annotated[float, Ge(1)]
    allowable_deflection: PositiveLength | None = None
