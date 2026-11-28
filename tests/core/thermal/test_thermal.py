"""Thermal model of the print (pedido 34): cooling cases with known solutions."""

import numpy as np
import pytest

from fea3d.core.geometry.voxelize import VoxelGrid
from fea3d.core.thermal.model import (
    PrintConditions,
    ThermalMaterial,
    deposition_times,
    simulate,
    stable_step,
    thermal_grid,
)

SIZE, LAYER = 0.5, 0.2
PLA = ThermalMaterial()


def voxels(ijk, size=SIZE, layer=LAYER) -> VoxelGrid:
    ijk = np.asarray(ijk, dtype=np.int32)
    m = len(ijk)
    volume = np.full(m, size * size * layer)
    return VoxelGrid(
        origin=np.zeros(2),
        size=size,
        z_bounds=np.arange(ijk[:, 2].max() + 2) * layer,
        index=ijk,
        volume=volume,
        mass=volume * PLA.density,
        angle=np.zeros(m),
        coherence=np.ones(m),
        feature=np.zeros(m, np.uint16),
        feature_names=("Inner wall",),
    )


def test_one_voxel_cools_exponentially_in_air():
    """Lumped body: T = T_air + (T0 - T_air) exp(-h A t / (rho c V))."""
    grid = voxels([[0, 0, 0]])
    thermal = thermal_grid(grid, PLA)
    conditions = PrintConditions(nozzle=220, air=30, convection=25e-6, bed_contact=0.0)
    result = simulate(thermal, np.zeros(1), conditions, PLA, end=20.0, dt=0.01, watch=[0])
    area = thermal.outer_area[0] - thermal.bed_area[0]  # the bottom sits on the bed
    rate = conditions.convection * area / thermal.capacity[0]
    exact = 30 + 190 * np.exp(-rate * result.times)
    assert result.history[0] == pytest.approx(exact, rel=1e-3)


def test_a_column_cools_through_the_bed_like_a_slab():
    """50 layers laid at once on a cold bed, insulated elsewhere: the 1-D slab solution
    T = T_bed + (T0 - T_bed) sum 4/((2n+1) pi) sin(k_n x) exp(-k_n² a t), k_n = (2n+1) pi/2L."""
    n = 50
    grid = voxels([[0, 0, k] for k in range(n)])
    thermal = thermal_grid(grid, PLA)
    conditions = PrintConditions(nozzle=200, bed=40, air=40, convection=0.0, bed_contact=1.0)
    top = n - 1
    result = simulate(thermal, np.zeros(n), conditions, PLA, end=300.0, watch=[top])
    L = n * LAYER
    x = L - LAYER / 2
    a = PLA.diffusivity

    def exact(t):
        total = 0.0
        for j in range(200):
            k = (2 * j + 1) * np.pi / (2 * L)
            total += 4 / ((2 * j + 1) * np.pi) * np.sin(k * x) * np.exp(-k * k * a * t)
        return 40 + 160 * total

    for t in (60.0, 150.0, 300.0):
        step = int(np.argmin(np.abs(result.times - t)))
        assert result.history[top][step] == pytest.approx(exact(result.times[step]), rel=0.02)


def test_voxels_appear_when_laid_and_heat_their_neighbours():
    grid = voxels([[0, 0, 0], [0, 0, 1]])
    thermal = thermal_grid(grid, PLA)
    conditions = PrintConditions(convection=25e-6, bed_contact=200e-6)
    result = simulate(thermal, np.array([0.0, 10.0]), conditions, PLA, end=12.0, watch=[0, 1])
    first, second = result.history[0], result.history[1]
    before = result.times < 10.0
    assert np.isnan(second[before]).all()  # not there yet
    k = int(np.flatnonzero(~before)[0])
    assert second[k] == 220.0
    assert first[k + 2] > first[k - 1]  # the new hot layer reheats the one below
    assert result.peak_after_deposition[0] > PLA.glass_transition or result.time_above_tg[0] > 0


def test_stable_step_is_about_a_third_of_a_second_for_pla():
    grid = voxels([[i, j, k] for i in range(3) for j in range(3) for k in range(3)])
    dt = stable_step(thermal_grid(grid, PLA), PrintConditions())
    assert 0.1 < dt < 0.5


def test_deposition_times_follow_the_toolpath():
    from types import SimpleNamespace

    grid = voxels([[0, 0, 0], [3, 0, 0], [0, 0, 1]])
    # Two lines on layer 0 (10 s each at 1 mm/s... 10 mm long), one on layer 1.
    toolpath = SimpleNamespace(
        starts=np.array([[0, 0.25, 0.1], [0, 0.25, 0.1], [0, 0.25, 0.3]], float),
        ends=np.array([[0.5, 0.25, 0.1], [2.0, 0.25, 0.1], [0.5, 0.25, 0.3]], float),
        extrusion=np.array([1.0, 1.0, 1.0]),
        speed=np.array([0.05, 0.1, 0.05]),
    )
    times = deposition_times(toolpath, grid)
    assert times[0] == pytest.approx(10.0)  # end of the first segment
    assert times[1] == pytest.approx(30.0)  # nearest the second
    assert times[2] == pytest.approx(40.0)
    scaled = deposition_times(toolpath, grid, total=80.0)
    assert scaled == pytest.approx(2 * times)
