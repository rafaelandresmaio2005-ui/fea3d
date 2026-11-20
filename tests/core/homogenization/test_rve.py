"""Effective stiffness of each pattern: inside the Voigt/Reuss bounds, symmetries, beads."""

import numpy as np
import pytest

from fea3d.core.homogenization.patterns import PATTERNS, PatternCell
from fea3d.core.homogenization.rve import effective_stiffness, family_stiffness
from fea3d.core.materials.elasticity import (
    in_plane_average,
    isotropic,
    rotate_stiffness,
    rotation_about_z,
    stiffness_matrix,
)
from fea3d.core.schemas import OrthotropicElasticity

PLA = OrthotropicElasticity(
    E1=3200, E2=2900, E3=2600, G12=1100, G13=1000, G23=950, nu12=0.33, nu13=0.32, nu23=0.35
)
BEAD = stiffness_matrix(PLA)


@pytest.fixture(scope="module")
def results():
    """Every pattern at about 30 %, on coarse cells to keep the tests quick."""
    return {name: effective_stiffness(name, 0.3, BEAD, voxels_per_line=2) for name in PATTERNS}


@pytest.mark.parametrize("name", list(PATTERNS))
def test_every_pattern_lies_between_voigt_and_reuss(results, name):
    """Pedido 11's acceptance test, for the five patterns."""
    result = results[name]
    assert result.bound_problems() == []
    assert not result.lower.any()  # with void the Reuss bound is zero
    assert np.linalg.eigvalsh(result.stiffness).min() > 0
    np.testing.assert_allclose(result.stiffness, result.stiffness.T, atol=1e-6)


def test_square_patterns_are_the_same_along_x_and_y(results):
    for name in ("grid", "rectilinear", "gyroid"):
        ex, ey, _ = results[name].moduli
        assert ex == pytest.approx(ey, rel=0.02), name


def test_known_weaknesses(results):
    # A square grid barely resists in-plane shear: its squares turn into rhombi.
    assert results["grid"].shear_moduli[2] < 0.1 * results["triangles"].shear_moduli[2]
    # Rectilinear layers only touch where the lines cross: weak along Z.
    assert results["rectilinear"].moduli[2] < 0.5 * results["rectilinear"].moduli[0]
    # Grid walls run straight up: stiff along Z.
    assert results["grid"].moduli[2] > results["grid"].moduli[0]


def test_bead_direction_matters():
    # A bead twice as stiff along its own axis: rectilinear gets much stiffer in the plane
    # (its lines run along x and y) and hardly along Z.
    plain = effective_stiffness("rectilinear", 0.3, BEAD, voxels_per_line=2)
    stiffer = OrthotropicElasticity(**{**PLA.model_dump(), "E1": 6400.0})
    stronger = effective_stiffness("rectilinear", 0.3, stiffness_matrix(stiffer), 2)
    assert stronger.moduli[0] > 1.5 * plain.moduli[0]
    assert stronger.moduli[2] == pytest.approx(plain.moduli[2], rel=0.1)


def test_family_stiffness_turns_the_bead():
    cell = PatternCell(
        np.ones((2, 2, 2), dtype=int),
        np.array([[0.0, 1, 0], [np.nan, np.nan, np.nan]]),
    )
    void, along_y, averaged = family_stiffness(BEAD, cell)
    assert void is None
    np.testing.assert_allclose(along_y, rotate_stiffness(BEAD, rotation_about_z(90)), atol=1e-9)
    np.testing.assert_allclose(averaged, in_plane_average(BEAD), atol=1e-9)


def test_cubic_is_three_fold_symmetric_about_the_vertical():
    iso = stiffness_matrix(isotropic(2000, 0.35))
    cubic = effective_stiffness("cubic", 0.4, iso, voxels_per_line=2)
    ex, ey, _ = cubic.moduli
    assert ex == pytest.approx(ey, rel=0.03)
    assert cubic.density == pytest.approx(0.4, abs=0.03)


def test_low_resolution_is_flagged(results):
    assert any("voxels across the line" in w for w in results["grid"].warnings)
    assert effective_stiffness("grid", 0.3, BEAD).warnings == []


def test_in_plane_average():
    average = in_plane_average(BEAD)
    for angle in (10, 33, 90):
        rotated = rotate_stiffness(average, rotation_about_z(angle))
        np.testing.assert_allclose(rotated, average, atol=1e-9)
    assert average[5, 5] == pytest.approx((average[0, 0] - average[0, 1]) / 2)
    assert average[2, 2] == pytest.approx(BEAD[2, 2])  # Z untouched
    cross_ply = in_plane_average(BEAD, angles=(0, 90))
    expected = (BEAD + rotate_stiffness(BEAD, rotation_about_z(90))) / 2
    np.testing.assert_allclose(cross_ply, expected, atol=1e-9)
    iso = stiffness_matrix(isotropic(2000, 0.3))
    np.testing.assert_allclose(in_plane_average(iso), iso, atol=1e-9)
