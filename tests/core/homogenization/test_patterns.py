"""The five infill patterns as voxel cells: density, families, frames and slicer names."""

import math

import numpy as np
import pytest

from fea3d.core.homogenization.patterns import (
    PATTERNS,
    Cubic,
    Gyroid,
    Rectilinear,
    get_pattern,
    pattern_for_slicer,
)


@pytest.mark.parametrize("name", list(PATTERNS))
@pytest.mark.parametrize("density", [0.1, 0.3, 0.6])
def test_density_is_close_to_the_target(name, density):
    cell = PATTERNS[name].cell(density)
    assert cell.density == pytest.approx(density, abs=0.03)
    assert cell.phases.max() == len(cell.directions)
    assert cell.line_voxels >= 3


@pytest.mark.parametrize("name", list(PATTERNS))
def test_frames_are_rotations_and_beads_lie_in_the_layer(name):
    cell = PATTERNS[name].cell(0.3)
    np.testing.assert_allclose(cell.frame.T @ cell.frame, np.eye(3), atol=1e-12)
    assert np.linalg.det(cell.frame) == pytest.approx(1)
    for direction in cell.directions:
        if not np.isnan(direction).any():
            assert np.linalg.norm(direction) == pytest.approx(1)
            assert direction @ cell.up == pytest.approx(0, abs=1e-12)


def test_gyroid_density_is_exact_and_symmetric():
    gyroid = Gyroid()
    assert gyroid.cell(0.25).density == pytest.approx(0.25, abs=1e-5)
    d = gyroid.distance(24)
    # (x, y, z) -> (y, z, x) maps the gyroid surface to itself.
    np.testing.assert_allclose(np.sort(d.ravel()), np.sort(np.transpose(d, (1, 2, 0)).ravel()))
    assert np.isnan(gyroid.cell(0.3).directions).all()  # one averaged family


def test_lower_density_needs_a_larger_cell():
    for pattern in PATTERNS.values():
        assert pattern.cell(0.1).phases.size > pattern.cell(0.4).phases.size


def test_grid_cell():
    cell = get_pattern("grid").cell(0.2)
    side = cell.phases.shape[0]
    width = cell.line_voxels
    assert cell.density == pytest.approx(1 - (1 - width / side) ** 2)
    # Each layer is the same; family 1 runs along x, family 2 along y.
    assert (cell.phases[:, :, 0] == cell.phases[:, :, 1]).all()
    np.testing.assert_array_equal(cell.directions, [[1, 0, 0], [0, 1, 0]])


def test_triangles_cell_has_three_families_at_60_degrees():
    cell = get_pattern("triangles").cell(0.3)
    angles = np.degrees(np.arctan2(cell.directions[:, 1], cell.directions[:, 0]))
    assert angles == pytest.approx([0, 60, 120])
    nx, ny, _ = cell.phases.shape
    assert ny / nx == pytest.approx(math.sqrt(3), rel=0.02)


def test_cubic_cell_stands_on_a_corner():
    cell = Cubic().cell(0.3)
    # The cube diagonal is vertical.
    np.testing.assert_allclose(cell.up, np.ones(3) / math.sqrt(3))
    assert cell.phases.shape[0] == cell.phases.shape[1] == cell.phases.shape[2]
    # Each family's bead lies in its own wall (normal to cube axis k).
    for k, direction in enumerate(cell.directions):
        assert direction[k] == pytest.approx(0, abs=1e-12)


def test_rectilinear_cell_alternates_layers():
    cell = Rectilinear(layer_ratio=0.4).cell(0.25)
    nz = cell.phases.shape[2]
    assert nz % 2 == 0
    lower, upper = cell.phases[:, :, : nz // 2], cell.phases[:, :, nz // 2 :]
    assert set(np.unique(lower)) == {0, 1}
    assert set(np.unique(upper)) == {0, 2}
    assert cell.density == pytest.approx(0.25, abs=0.01)
    assert nz // 2 == round(cell.line_voxels * 0.4)
    assert Rectilinear(0.4).key() != Rectilinear(0.5).key()


def test_bad_input():
    with pytest.raises(ValueError, match="unknown infill pattern 'honeycomb'"):
        get_pattern("honeycomb")
    for density in (0, 1, 1.5):
        with pytest.raises(ValueError, match="density"):
            get_pattern("grid").cell(density)
    with pytest.raises(ValueError, match="layer ratio"):
        Rectilinear(0)


def test_slicer_names():
    assert pattern_for_slicer("gyroid") == (PATTERNS["gyroid"], "")
    assert pattern_for_slicer("zig-zag")[0].name == "rectilinear"
    pattern, note = pattern_for_slicer("crosshatch")
    assert pattern.name == "rectilinear"
    assert note == "cross hatch approximated by rectilinear"
    assert pattern_for_slicer("Adaptive Cubic")[0].name == "cubic"
    assert pattern_for_slicer("lightning") == (None, "no RVE for the 'lightning' infill pattern")
