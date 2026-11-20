"""Tsai-Wu safety factors on stress states with known answers, and critical points."""

import math

import numpy as np
import pytest

from fea3d.core.failure.tsai_wu import (
    TsaiWu,
    critical_points,
    element_safety,
    safety_range,
)
from fea3d.core.geometry.regions import Region
from fea3d.core.materials.elasticity import (
    isotropic,
    rotate_stiffness,
    rotation_about_z,
    stiffness_matrix,
)
from fea3d.core.schemas.material import Strength

STRENGTH = Strength(Xt=50, Xc=70, Yt=40, Yc=60, Zt=25, Zc=55, R=20, S=22, T=25)
CRITERION = TsaiWu.from_strength(STRENGTH)
BEAD = stiffness_matrix(isotropic(3000, 0.35))


def voigt(**components) -> np.ndarray:
    names = ("s11", "s22", "s33", "t23", "t13", "t12")
    return np.array([components.get(n, 0.0) for n in names])


@pytest.mark.parametrize(
    ("component", "value", "strength"),
    [
        ("s11", 10, 50),
        ("s11", -10, 70),
        ("s22", 10, 40),
        ("s22", -10, 60),
        ("s33", 5, 25),
        ("s33", -5, 55),
        ("t23", 4, 20),
        ("t13", -4, 22),
        ("t12", 5, 25),
    ],
)
def test_uniaxial_and_pure_shear_reach_the_strength(component, value, strength):
    """Pedido 14's acceptance tests: one component alone fails at its own strength."""
    sf = CRITERION.safety_factor(voigt(**{component: value}))
    assert sf == pytest.approx(strength / abs(value))


def test_safety_factor_solves_the_quadratic():
    stress = voigt(s11=12, s22=-8, s33=3, t12=6, t13=-2)
    sf = CRITERION.safety_factor(stress)
    scaled = sf * stress
    index = CRITERION.linear @ scaled + scaled @ CRITERION.quadratic @ scaled
    assert index == pytest.approx(1)


def test_biaxial_tension_with_interaction():
    # s11 = s22 = s: the interaction term F12 = -1/2 sqrt(F11 F22) enters.
    F1, F2 = 1 / 50 - 1 / 70, 1 / 40 - 1 / 60
    F11, F22 = 1 / (50 * 70), 1 / (40 * 60)
    F12 = -0.5 * math.sqrt(F11 * F22)
    a, b = F11 + F22 + 2 * F12, F1 + F2
    expected = (-b + math.sqrt(b * b + 4 * a)) / (2 * a)
    assert CRITERION.safety_factor(voigt(s11=1, s22=1)) == pytest.approx(expected)


def test_no_stress_is_safe_and_scaling_is_exact():
    assert CRITERION.safety_factor(np.zeros(6)) == np.inf
    stress = voigt(s11=7, t12=3, s33=-2)
    sf = CRITERION.safety_factor(stress)
    assert CRITERION.safety_factor(2 * stress) == pytest.approx(sf / 2)
    # Strengths twice as high: twice the safety factor.
    assert CRITERION.scaled(np.full(6, 2.0)).safety_factor(stress) == pytest.approx(2 * sf)


def test_interlayer_bond_lowers_the_z_strengths():
    weak = TsaiWu.from_strength(STRENGTH, interlayer_factor=0.5)
    assert weak.safety_factor(voigt(s33=5)) == pytest.approx(12.5 / 5)
    assert weak.safety_factor(voigt(t13=2)) == pytest.approx(11 / 2)
    assert weak.safety_factor(voigt(s11=10)) == pytest.approx(5)  # along the bead: untouched
    assert weak.safety_factor(voigt(s33=-5)) == pytest.approx(11)  # compression: untouched


def test_failure_mode():
    assert CRITERION.failure_mode(voigt(s33=10, s11=5)) == 2  # between layers
    assert CRITERION.failure_mode(voigt(t12=20, s11=1)) == 5


def test_element_safety_walls_cross_ply_and_infill():
    # Element 0: wall, bead along global x; 1: the same stress, bead along y;
    # 2: cross-ply solid (layers along x and y); 3: infill.
    stress = np.tile(voigt(s11=10), (4, 1))
    axes = np.stack([np.eye(3), rotation_about_z(90), np.eye(3), np.eye(3)])
    regions = np.array([Region.WALL, Region.WALL, Region.SOLID, Region.INFILL])
    cross = np.array([False, False, True, False])
    infill = 0.1 * BEAD
    safety = element_safety(stress, axes, regions, cross, CRITERION, BEAD, infill)
    # Along the bead: Xt = 50; across it: Yt = 40; cross-ply: the weaker ply.
    assert safety.safety_factor[:3] == pytest.approx([5, 4, 4])
    # Infill one tenth as stiff: one tenth as strong.
    assert safety.safety_factor[3] == pytest.approx(0.5)
    np.testing.assert_allclose(safety.local_stress[1], voigt(s22=10), atol=1e-12)


def test_critical_points_are_spread_out():
    centroids = np.array([[0, 0, 0], [0.5, 0, 0], [10, 0, 0], [20, 0, 0], [20.2, 0, 0]], float)
    sf = np.array([1.0, 1.1, 3.0, 2.0, 2.05])
    from fea3d.core.failure.tsai_wu import ElementSafety

    safety = ElementSafety(sf, np.tile(voigt(s33=1), (5, 1)), np.full(5, 2))
    regions = np.full(5, Region.WALL)
    points = critical_points(safety, centroids, regions, count=3, spacing=2.0)
    assert [p.element for p in points] == [0, 3, 2]
    assert points[0].mode == "between layers (Z)"
    assert points[0].region is Region.WALL


def test_safety_range():
    assert safety_range(2.0, calibrated=False) == pytest.approx((1.4, 2.0, 2.6))
    assert safety_range(2.0, calibrated=True) == pytest.approx((1.8, 2.0, 2.2))


def test_turned_bead_sees_the_stress_in_its_own_axes():
    # 45 degree bead under uniaxial global x stress: half along, half across, plus shear.
    R = rotation_about_z(45)
    stress = voigt(s11=10)
    safety = element_safety(
        stress[None], R[None], np.array([Region.WALL]), np.array([False]), CRITERION, BEAD, BEAD
    )
    np.testing.assert_allclose(safety.local_stress[0], voigt(s11=5, s22=5, t12=-5), atol=1e-12)
    assert rotate_stiffness(BEAD, R).shape == (6, 6)
