"""Healing of the layer interfaces (pedido 35)."""

import numpy as np
import pytest

from fea3d.core.materials.elasticity import stiffness_matrix
from fea3d.core.solver.voxel import hex_mesh, voxel_stiffness
from fea3d.core.thermal.healing import (
    Healing,
    InterfaceHealing,
    bond_stiffness,
    isothermal_healing,
    strength_factor,
    summary,
    voxel_below,
)
from fea3d.core.thermal.model import PrintConditions, ThermalMaterial, simulate, thermal_grid
from fea3d.core.verification.n2_beam import BEAD

from .test_thermal import voxels


def test_shift_factors():
    wlf = Healing()
    assert wlf.shift(wlf.reference_temperature) == pytest.approx(1.0)
    assert wlf.shift(200.0) > 1.0 > wlf.shift(240.0)  # slower when colder

    def log_wlf(t):
        d = t - wlf.glass_transition
        return -17.44 * d / (51.6 + d)

    assert wlf.shift(200.0) == pytest.approx(10 ** (log_wlf(200.0) - log_wlf(220.0)))
    assert np.isinf(wlf.shift(wlf.glass_transition - 60))  # past the WLF pole: frozen
    arrhenius = Healing(law="arrhenius")
    expected = np.exp(180e3 / 8.314462618 * (1 / 473.15 - 1 / 493.15))
    assert arrhenius.shift(200.0) == pytest.approx(expected)
    with pytest.raises(ValueError, match="unknown healing law"):
        Healing(law="magic").shift(100.0)


def test_isothermal_healing_grows_as_the_fourth_root():
    h = Healing()
    t_rep = float(h.reptation_time(180.0))
    assert isothermal_healing(h, 180.0, t_rep / 16) == pytest.approx(0.5)
    assert isothermal_healing(h, 180.0, 10 * t_rep) == 1.0
    assert isothermal_healing(h, 50.0, 1e9) == 0.0  # below Tg nothing moves


def test_interfaces_heal_as_the_integral_says():
    """Two voxels held at constant temperature: the observer gives the isothermal value."""
    grid = voxels([[0, 0, 0], [0, 0, 1]])
    welds = InterfaceHealing(grid)
    assert list(welds.below) == [-1, 0]
    T = np.array([150.0, 150.0])
    active = np.array([True, True])
    for _ in range(100):
        welds(0.0, 0.01, T, active)
    expected = isothermal_healing(welds.healing, 150.0, 1.0)
    assert welds.degree == pytest.approx([1.0, expected])
    assert 0 < expected < 1


def test_a_layer_laid_on_a_cold_one_welds_less():
    grid = voxels([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1]])
    thermal = thermal_grid(grid, ThermalMaterial())
    conditions = PrintConditions(convection=60e-6)
    activation = np.array([0.0, 1.0, 0.0, 60.0])  # the second column waits a minute
    welds = InterfaceHealing(grid)
    simulate(thermal, activation, conditions, end=90.0, observers=[welds])
    quick, late = welds.degree[1], welds.degree[3]
    assert late < quick
    stats = summary(welds.degree, grid)
    assert stats["interfaces"] == 2
    assert stats["minimum"] == pytest.approx(late)


def test_the_bond_softens_only_across_the_layers():
    C = np.broadcast_to(stiffness_matrix(BEAD), (2, 6, 6)).copy()
    soft = bond_stiffness(C, [1.0, 0.0], Healing(stiffness_floor=0.8))
    assert soft[0] == pytest.approx(C[0])
    assert soft[1, 0, 0] == pytest.approx(C[1, 0, 0])  # along the bead: untouched
    assert soft[1, 2, 2] == pytest.approx(0.8 * C[1, 2, 2])
    assert soft[1, 4, 4] == pytest.approx(0.8 * C[1, 4, 4])
    assert soft[1, 0, 2] == pytest.approx(np.sqrt(0.8) * C[1, 0, 2])
    assert np.all(np.linalg.eigvalsh(soft[1]) > 0)
    assert strength_factor([1.2, 0.4, -1]) == pytest.approx([1.0, 0.4, 0.0])


def test_n2_bricks_take_the_bond():
    grid = voxels([[0, 0, 0], [0, 0, 1]])
    mesh = hex_mesh(grid)
    bead = stiffness_matrix(BEAD)
    full = voxel_stiffness(grid, mesh, bead)
    weak = voxel_stiffness(grid, mesh, bead, bond=np.array([1.0, 0.0]))
    assert weak[0] == pytest.approx(full[0])
    assert weak[1, 2, 2] < full[1, 2, 2]
    assert list(voxel_below(grid)) == [-1, 0]
