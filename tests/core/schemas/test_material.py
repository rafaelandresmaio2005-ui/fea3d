"""Material schema: model type rules and hyperelastic coefficients."""

import pytest
from pydantic import ValidationError

from fea3d.core.schemas import (
    Hyperelasticity,
    HyperelasticLaw,
    Material,
    ModelType,
    OrthotropicElasticity,
    Plasticity,
    Strength,
)

ELASTICITY = OrthotropicElasticity(
    E1=3200, E2=2900, E3=2600, G12=1100, G13=1000, G23=950, nu12=0.33, nu13=0.32, nu23=0.35
)
STRENGTH = Strength(Xt=50, Xc=70, Yt=40, Yc=60, Zt=25, Zc=55, R=20, S=20, T=25)
PLASTICITY = Plasticity(yield_stress=40, hardening_modulus=200)
HYPERELASTICITY = Hyperelasticity(law=HyperelasticLaw.NEO_HOOKEAN, coefficients=(2.5,), shore_a=95)


def _material(model_type: ModelType, **changes) -> Material:
    fields = {
        "id": "test_material",
        "name": "Test material",
        "model_type": model_type,
        "density": 1.24e-9,
        "elasticity": ELASTICITY,
        "strength": STRENGTH,
    }
    return Material(**(fields | changes))


def test_linear_orthotropic_material():
    material = _material(ModelType.LINEAR_ORTHOTROPIC)
    assert material.calibrated is False
    assert material.interlayer_bond_factor == 1


def test_each_model_type_needs_its_own_parameters():
    _material(ModelType.ELASTOPLASTIC, plasticity=PLASTICITY)
    _material(ModelType.HYPERELASTIC, hyperelasticity=HYPERELASTICITY)
    with pytest.raises(ValidationError, match="plasticity is required"):
        _material(ModelType.ELASTOPLASTIC)
    with pytest.raises(ValidationError, match="hyperelasticity is required"):
        _material(ModelType.HYPERELASTIC)
    with pytest.raises(ValidationError, match="plasticity is required"):
        _material(ModelType.LINEAR_ORTHOTROPIC, plasticity=PLASTICITY)


@pytest.mark.parametrize(
    ("law", "coefficients", "alphas", "ok"),
    [
        (HyperelasticLaw.NEO_HOOKEAN, (2.5,), (), True),
        (HyperelasticLaw.NEO_HOOKEAN, (2.5, 0.1), (), False),
        (HyperelasticLaw.YEOH, (2.5, -0.1, 0.01), (), True),
        (HyperelasticLaw.YEOH, (2.5,), (), False),
        (HyperelasticLaw.OGDEN, (1.0, 0.2), (2.0, -2.0), True),
        (HyperelasticLaw.OGDEN, (1.0, 0.2), (2.0,), False),
        (HyperelasticLaw.NEO_HOOKEAN, (2.5,), (2.0,), False),
    ],
)
def test_hyperelastic_coefficients(law, coefficients, alphas, ok):
    if ok:
        Hyperelasticity(law=law, coefficients=coefficients, alphas=alphas)
    else:
        with pytest.raises(ValidationError):
            Hyperelasticity(law=law, coefficients=coefficients, alphas=alphas)


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "PLA Generic"},
        {"name": "  "},
        {"density": 0},
        {"interlayer_bond_factor": 0},
        {"interlayer_bond_factor": 1.2},
    ],
)
def test_invalid_material_fields(changes):
    with pytest.raises(ValidationError):
        _material(ModelType.LINEAR_ORTHOTROPIC, **changes)


def test_strengths_must_be_positive():
    with pytest.raises(ValidationError):
        Strength(Xt=50, Xc=-70, Yt=40, Yc=60, Zt=25, Zc=55, R=20, S=20, T=25)


def test_schemas_are_immutable():
    material = _material(ModelType.LINEAR_ORTHOTROPIC)
    with pytest.raises(ValidationError):
        material.density = 1e-9
