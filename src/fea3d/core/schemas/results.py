"""Result summaries. Full fields (stress, displacement, SF per element) go to a VTK file."""

from enum import StrEnum
from typing import Annotated, Self

from annotated_types import Gt
from pydantic import Field, model_validator

from fea3d.core.schemas.analysis import FidelityLevel
from fea3d.core.schemas.base import Name, Schema, require_unique
from fea3d.core.units import Length, NonNegativeLength, NonNegativeStress, Stress

PositiveFloat = Annotated[float, Gt(0)]


class Region(StrEnum):
    WALLS = "walls"
    TOP_BOTTOM = "top_bottom"
    INFILL = "infill"


class SafetyFactorRange(Schema):
    """The safety factor is reported as a range, not a single number."""

    low: PositiveFloat
    nominal: PositiveFloat
    high: PositiveFloat

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.low <= self.nominal <= self.high:
            raise ValueError("safety factor range must satisfy low <= nominal <= high")
        return self


class CriticalPoint(Schema):
    position: tuple[Length, Length, Length]
    region: Region
    safety_factor: PositiveFloat
    local_stress: tuple[Stress, Stress, Stress, Stress, Stress, Stress] = Field(
        description="Stress in the local axes, Voigt order: s11, s22, s33, t23, t13, t12"
    )


class LoadCaseResult(Schema):
    load_case: Name
    safety_factor: SafetyFactorRange
    max_displacement: NonNegativeLength
    max_von_mises: NonNegativeStress
    critical_points: tuple[CriticalPoint, ...] = ()


class Results(Schema):
    level: FidelityLevel
    load_cases: Annotated[tuple[LoadCaseResult, ...], Field(min_length=1)]
    fields_file: str | None = Field(
        default=None, description="VTK file with the full result fields, relative to the project"
    )

    @model_validator(mode="after")
    def _unique_load_cases(self) -> Self:
        require_unique([r.load_case for r in self.load_cases], "load case result")
        return self
