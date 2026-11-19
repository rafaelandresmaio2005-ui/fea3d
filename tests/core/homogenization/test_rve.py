"""Gyroid infill: density, resolution, effective stiffness inside the bounds, command."""

import numpy as np
import pytest

from fea3d.core.homogenization.patterns import Gyroid, get_pattern
from fea3d.core.homogenization.rve import (
    choose_resolution,
    effective_stiffness,
    format_table,
    main,
    power_law,
)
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
SOLID = in_plane_average(stiffness_matrix(PLA))


@pytest.mark.parametrize("density", [0.05, 0.1, 0.25, 0.5])
def test_gyroid_density_is_exact(density):
    phases = Gyroid().voxels(24, density)
    assert phases.mean() == pytest.approx(density, abs=1 / 24**3)


def test_gyroid_is_periodic_and_symmetric():
    d = Gyroid().distance(24)
    # The gyroid maps to itself under (x, y, z) -> (y, z, x) and is periodic.
    np.testing.assert_allclose(np.sort(d.ravel()), np.sort(np.transpose(d, (1, 2, 0)).ravel()))
    assert Gyroid().line_width(24, 0.3) > Gyroid().line_width(24, 0.1)


def test_unknown_pattern_and_bad_density():
    assert get_pattern("Gyroid").name == "gyroid"
    with pytest.raises(ValueError, match="unknown infill pattern 'honeycomb'"):
        get_pattern("honeycomb")
    with pytest.raises(ValueError, match="density"):
        Gyroid().voxels(8, 0)


def test_resolution_grows_as_lines_thin():
    gyroid = Gyroid()
    assert choose_resolution(gyroid, 0.5) == 32
    assert choose_resolution(gyroid, 0.2) > choose_resolution(gyroid, 0.4)
    assert choose_resolution(gyroid, 0.01) == 96


@pytest.fixture(scope="module")
def gyroid_30():
    return effective_stiffness("gyroid", 0.3, SOLID, resolution=24)


def test_gyroid_lies_between_voigt_and_reuss(gyroid_30):
    """Pedido 11's acceptance test."""
    assert gyroid_30.bound_problems() == []
    lower, upper = gyroid_30.bounds()
    assert not lower.any()  # with void the Reuss bound is zero
    np.testing.assert_allclose(upper, gyroid_30.density * SOLID)
    # Far below Voigt: the gyroid bends, it does not stretch like a solid block.
    assert gyroid_30.moduli[0] < 0.5 * gyroid_30.density * 1 / np.linalg.inv(SOLID)[0, 0]


def test_gyroid_stiffness_shape(gyroid_30):
    ex, ey, ez = gyroid_30.moduli
    # Square symmetry in the layer plane (to the voxel ties of a coarse cell).
    assert ex == pytest.approx(ey, rel=0.01)
    assert ez > ex  # near-horizontal parts of the surface print thicker
    assert np.linalg.eigvalsh(gyroid_30.stiffness).min() > 0
    assert gyroid_30.density == pytest.approx(0.3, abs=1e-4)


def test_stiffness_rises_with_density():
    low = effective_stiffness("gyroid", 0.2, SOLID, resolution=24)
    high = effective_stiffness("gyroid", 0.4, SOLID, resolution=24)
    assert high.moduli[0] > 2 * low.moduli[0]
    assert np.linalg.eigvalsh(high.stiffness - low.stiffness).min() > 0


def test_low_resolution_is_flagged():
    result = effective_stiffness("gyroid", 0.1, SOLID, resolution=16)
    assert result.line_voxels < 4
    assert result.warnings[0].startswith("only ")


def test_power_law_fit():
    densities = [0.1, 0.2, 0.4]
    a, m = power_law(densities, [0.5 * d**1.5 for d in densities])
    assert (a, m) == pytest.approx((0.5, 1.5))


def test_table(gyroid_30):
    text = format_table([gyroid_30])
    assert text.startswith("gyroid: solid phase E = ")
    assert " 30.0%" in text
    row = next(line for line in text.splitlines() if " 30.0%" in line)
    assert row.endswith("ok")


def test_command(capsys):
    assert main(["--densities", "30,50", "--resolution", "16"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("PLA (generic, not calibrated)\n")
    assert "fit: Ex/Es = " in out
    assert main(["--pattern", "honeycomb"]) == 1
    assert "unknown infill pattern" in capsys.readouterr().err
    assert main(["--material", "nylon", "--densities", "30"]) == 1
    assert "no material 'nylon'" in capsys.readouterr().err


def test_in_plane_average():
    C = stiffness_matrix(PLA)
    average = in_plane_average(C)
    for angle in (10, 33, 90):
        np.testing.assert_allclose(
            rotate_stiffness(average, rotation_about_z(angle)), average, atol=1e-9
        )
    assert average[5, 5] == pytest.approx((average[0, 0] - average[0, 1]) / 2)
    assert average[2, 2] == pytest.approx(C[2, 2])  # Z untouched
    cross_ply = in_plane_average(C, angles=(0, 90))
    np.testing.assert_allclose(cross_ply, (C + rotate_stiffness(C, rotation_about_z(90))) / 2)
    iso = stiffness_matrix(isotropic(2000, 0.3))
    np.testing.assert_allclose(in_plane_average(iso), iso, atol=1e-9)
