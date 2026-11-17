"""Pydantic schemas for projects, materials, load cases and results.

Every physical value is a float in the internal units of :mod:`fea3d.core.units`.
"""

from fea3d.core.schemas.analysis import AnalysisSettings, FidelityLevel
from fea3d.core.schemas.base import Schema
from fea3d.core.schemas.loads import (
    FixedSupport,
    ForceLoad,
    Load,
    LoadCase,
    PressureLoad,
    SlidingSupport,
    Support,
)
from fea3d.core.schemas.material import (
    Hyperelasticity,
    HyperelasticLaw,
    Material,
    ModelType,
    OrthotropicElasticity,
    Plasticity,
    Strength,
)
from fea3d.core.schemas.printing import Orientation, PrintSettings
from fea3d.core.schemas.project import SCHEMA_VERSION, Project
from fea3d.core.schemas.results import (
    CriticalPoint,
    LoadCaseResult,
    Region,
    Results,
    SafetyFactorRange,
)

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisSettings",
    "CriticalPoint",
    "FidelityLevel",
    "FixedSupport",
    "ForceLoad",
    "HyperelasticLaw",
    "Hyperelasticity",
    "Load",
    "LoadCase",
    "LoadCaseResult",
    "Material",
    "ModelType",
    "Orientation",
    "OrthotropicElasticity",
    "Plasticity",
    "PressureLoad",
    "PrintSettings",
    "Project",
    "Region",
    "Results",
    "SafetyFactorRange",
    "Schema",
    "SlidingSupport",
    "Strength",
    "Support",
]
