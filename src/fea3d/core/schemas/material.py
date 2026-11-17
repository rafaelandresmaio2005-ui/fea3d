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
