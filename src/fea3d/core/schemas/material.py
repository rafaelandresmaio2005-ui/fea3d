"""Material schema: orthotropic elasticity, Tsai-Wu strengths and the model type.

Local axes: 1 along the bead, 2 across the bead in the layer plane, 3 along Z
(layer stacking). Stability of the elastic constants (positive-definite
stiffness) is checked by the material module, not here.
"""

from enum import StrEnum
from typing import Annotated, Self

from annotated_types import Ge, Gt, Le
from pydantic import Field, model_validator

from fea3d.core.schemas.base import Identifier, Name, Schema
from fea3d.core.units import Fraction, NonNegativeStress, PositiveDensity, PositiveStress, Stress


class ModelType(StrEnum):
    """How the material is modelled (see the specification, "Materials and model types")."""

    LINEAR_ORTHOTROPIC = "linear_orthotropic"  # PLA, ABS/ASA
    ELASTOPLASTIC = "elastoplastic"  # PETG: yields before breaking
    HYPERELASTIC = "hyperelastic"  # TPU: large strains


class HyperelasticLaw(StrEnum):
    NEO_HOOKEAN = "neo_hookean"
    YEOH = "yeoh"
    OGDEN = "ogden"


class OrthotropicElasticity(Schema):
    """The nine elastic constants in the local axes 1-2-3."""

    E1: PositiveStress
    E2: PositiveStress
    E3: PositiveStress
    G12: PositiveStress
    G13: PositiveStress
    G23: PositiveStress
    nu12: float
    nu13: float
    nu23: float


class Strength(Schema):
    """Tsai-Wu strengths, all as positive magnitudes (compressive ones included)."""

    Xt: PositiveStress
    Xc: PositiveStress
    Yt: PositiveStress
    Yc: PositiveStress
    Zt: PositiveStress
    Zc: PositiveStress
    R: PositiveStress = Field(description="Shear strength in the 2-3 plane")
    S: PositiveStress = Field(description="Shear strength in the 1-3 plane")
    T: PositiveStress = Field(description="Shear strength in the 1-2 plane")


class Plasticity(Schema):
    """Bilinear elastic-plastic behaviour (isotropic hardening)."""

    yield_stress: PositiveStress
    hardening_modulus: NonNegativeStress


class Hyperelasticity(Schema):
    """Hyperelastic law. ``coefficients`` are C10 (Neo-Hookean), C10, C20, C30 (Yeoh)
    or mu_i (Ogden, paired with the dimensionless ``alphas``)."""

    law: HyperelasticLaw
    coefficients: Annotated[tuple[Stress, ...], Field(min_length=1)]
    alphas: tuple[float, ...] = ()
    shore_a: Annotated[float, Ge(0), Le(100)] | None = Field(
        default=None, description="Shore A hardness; only a starting point for the coefficients"
    )

    @model_validator(mode="after")
    def _check_coefficients(self) -> Self:
        n = len(self.coefficients)
        if self.law is HyperelasticLaw.NEO_HOOKEAN and n != 1:
            raise ValueError(f"neo_hookean needs 1 coefficient (C10), got {n}")
        if self.law is HyperelasticLaw.YEOH and n != 3:
            raise ValueError(f"yeoh needs 3 coefficients (C10, C20, C30), got {n}")
        if self.law is HyperelasticLaw.OGDEN:
            if len(self.alphas) != n:
                raise ValueError(f"ogden needs one alpha per coefficient, got {len(self.alphas)}")
        elif self.alphas:
            raise ValueError(f"alphas are only used by the ogden law, not {self.law}")
        return self


class Measured(Schema):
    """A constant measured on specimens (pedido 36): mean, spread and the 5 % fractile."""

    mean: float
    std: float = Field(ge=0)
    count: int = Field(ge=1)
    characteristic: float | None = None

    @property
    def cov(self) -> float:
        return self.std / self.mean if self.mean else 0.0


class ReductionFactors(Schema):
    """Factors (<= 1) applied to the strengths for what the tests did not cover (pedido 36):
    long-term load (creep), ageing (UV, heat), and the model's own uncertainty."""

    long_term: Annotated[float, Gt(0), Le(1)] = 1.0
    ageing: Annotated[float, Gt(0), Le(1)] = 1.0
    model: Annotated[float, Gt(0), Le(1)] = 1.0

    @property
    def total(self) -> float:
        return self.long_term * self.ageing * self.model


class Calibration(Schema):
    """Where the material's values come from (pedido 36): the measured constants by name
    (E1, E2, E3, Xt, Yt, Zt...) and the date and source of the tests."""

    measured: dict[str, Measured] = Field(default_factory=dict)
    reductions: ReductionFactors = ReductionFactors()
    source: str = ""
    date: str = ""


class ConditionPoint(Schema):
    """Stiffness and strength at one service condition, relative to 23 °C and dry."""

    at: float  # °C, or % relative humidity
    stiffness: Annotated[float, Gt(0)]
    strength: Annotated[float, Gt(0)]


class ServiceConditions(Schema):
    """How the material changes with temperature and humidity (pedido 37): piecewise
    linear between the points (clamped at the ends). Without points: no change."""

    temperature: tuple[ConditionPoint, ...] = ()
    humidity: tuple[ConditionPoint, ...] = ()
    provisional: bool = True  # literature values, not measured on this filament


class Material(Schema):
    id: Identifier
    name: Name
    model_type: ModelType
    calibrated: bool = False
    density: PositiveDensity
    elasticity: OrthotropicElasticity
    strength: Strength
    interlayer_bond_factor: Annotated[Fraction, Gt(0)] = Field(
        default=1.0, description="Quality of the bond between layers (1 = perfect)"
    )
    plasticity: Plasticity | None = None
    hyperelasticity: Hyperelasticity | None = None
    calibration: Calibration | None = None
    service: ServiceConditions = ServiceConditions()

    @model_validator(mode="after")
    def _check_model_type(self) -> Self:
        needs_plasticity = self.model_type is ModelType.ELASTOPLASTIC
        needs_hyperelasticity = self.model_type is ModelType.HYPERELASTIC
        if needs_plasticity != (self.plasticity is not None):
            raise ValueError("plasticity is required for elastoplastic materials and only for them")
        if needs_hyperelasticity != (self.hyperelasticity is not None):
            raise ValueError(
                "hyperelasticity is required for hyperelastic materials and only for them"
            )
        return self
