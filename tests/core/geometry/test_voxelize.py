"""Voxels of the toolpath (pedido 23): volume and mass kept, fractions, bead directions."""

import math
from pathlib import Path

import numpy as np
import pytest

from fea3d.core.geometry import voxelize as voxelize_module
from fea3d.core.geometry.voxelize import layer_bounds, main, voxelize
from fea3d.core.slicer.gcode_reader import read_toolpath, read_toolpath_file

AREA = math.pi / 4 * 1.75**2  # mm² of 1.75 mm filament


def gcode(*body: str, density: str = "1.24") -> list[str]:
    return [
        "; CONFIG_BLOCK_START",
        f"; filament_density = {density}",
        "; filament_diameter = 1.75,1.75",
        "; CONFIG_BLOCK_END",
        "M83",
        *body,
    ]


def layer(z: float, *moves: str, width: float = 0.4, feature: str = "Outer wall") -> list[str]:
    return [
        "; CHANGE_LAYER",
        f"; Z_HEIGHT: {z}",
        "; LAYER_HEIGHT: 0.2",
        f"; FEATURE: {feature}",
        f"; LINE_WIDTH: {width}",
        f"G1 Z{z} F600",
        *moves,
    ]


def test_a_straight_line_keeps_its_volume_and_direction():
    lines = gcode(*layer(0.2, "G1 X0.1 Y0.25", "G1 X2.1 Y0.25 E0.1"))
    grid = voxelize(read_toolpath(lines), size=0.5)
    assert grid.total_volume() == pytest.approx(0.1 * AREA)
    assert grid.total_mass() == pytest.approx(0.1 * AREA * 1.24 / 1000)
    assert set(grid.index[:, 2]) == {0}
    np.testing.assert_allclose(grid.angle, 0, atol=1e-9)
    np.testing.assert_allclose(grid.coherence, 1)
    np.testing.assert_allclose(grid.z_bounds, [0, 0.2])
    np.testing.assert_allclose(grid.heights, 0.2)
    # Every voxel the line crosses fully gets the same share of plastic.
    full = grid.volume[grid.volume > 0.9 * grid.volume.max()]
    np.testing.assert_allclose(full, full[0], rtol=1e-9)


def test_diagonal_line():
    grid = voxelize(read_toolpath(gcode(*layer(0.2, "G1 X0 Y0", "G1 X3 Y3 E0.2"))), size=0.5)
    np.testing.assert_allclose(grid.angle, math.pi / 4, atol=1e-9)
    np.testing.assert_allclose(grid.directions[:, :2], math.sqrt(0.5), atol=1e-9)


def test_crossing_layers_in_one_voxel_have_no_main_direction():
    lines = gcode(
        *layer(0.2, "G1 X0 Y0.25", "G1 X2 Y0.25 E0.1"),
        *layer(0.4, "G1 X0.25 Y0", "G1 X0.25 Y2 E0.1"),
    )
    toolpath = read_toolpath(lines)
    by_layer = voxelize(toolpath, size=0.5)
    first, second = by_layer.index[:, 2] == 0, by_layer.index[:, 2] == 1
    np.testing.assert_allclose(by_layer.angle[first], 0, atol=1e-9)
    np.testing.assert_allclose(np.abs(by_layer.angle[second]), math.pi / 2, atol=1e-9)
    together = voxelize(toolpath, size=0.5, layers_per_voxel=2)
    np.testing.assert_allclose(together.z_bounds, [0, 0.4])
    corner = np.all(np.isclose(together.centres[:, :2], 0.25), axis=1)
    assert corner.sum() == 1
    assert together.coherence[corner][0] == pytest.approx(0, abs=1e-9)
    assert together.total_volume() == pytest.approx(by_layer.total_volume())


def test_a_wide_line_is_spread_across_its_width():
    # 1 mm wide along X, centred on the boundary between two rows of voxels.
    lines = gcode(*layer(0.2, "G1 X0 Y1", "G1 X2 Y1 E0.2", width=1.0))
    grid = voxelize(read_toolpath(lines), size=0.5)
    rows = {j: grid.volume[grid.index[:, 1] == j].sum() for j in np.unique(grid.index[:, 1])}
    assert len(rows) == 2
    a, b = rows.values()
    assert a == pytest.approx(b)


def test_fraction_of_a_solid_layer_is_one():
    # Lines 0.5 mm apart, 0.5 mm wide, 0.2 mm high, with the plastic of a full layer.
    moves = []
    for n in range(8):
        y = 0.25 + 0.5 * n
        moves += [f"G1 X0 Y{y}", f"G1 X4 Y{y} E{4 * 0.5 * 0.2 / AREA:.6f}"]
    grid = voxelize(read_toolpath(gcode(*layer(0.2, *moves, width=0.5))), size=0.5)
    np.testing.assert_allclose(grid.fraction, 1, rtol=1e-4)


def test_mass_uses_the_density_of_each_filament():
    lines = gcode(
        *layer(0.2, "G1 X0 Y0", "G1 X2 Y0 E0.1", "T1", "G1 X2 Y2 E0.1"),
        density="1.24,1.04",
    )
    grid = voxelize(read_toolpath(lines), size=0.5)
    assert grid.total_mass() == pytest.approx(0.1 * AREA * (1.24 + 1.04) / 1000)


def test_line_types_and_masks():
    lines = gcode(
        *layer(0.2, "G1 X0 Y0.25", "G1 X2 Y0.25 E0.1", feature="Outer wall"),
        "; FEATURE: Custom",
        "G1 X0 Y5",
        "G1 X2 Y5 E0.3",
    )
    toolpath = read_toolpath(lines)
    grid = voxelize(toolpath, size=0.5)
    names = {grid.feature_names[f] for f in grid.feature}
    assert names == {"Outer wall", "Custom"}
    walls_only = voxelize(toolpath, size=0.5, mask=~toolpath.feature_mask("Custom"))
    assert walls_only.total_volume() == pytest.approx(0.1 * AREA)


def test_the_main_line_type_of_a_voxel():
    lines = gcode(
        *layer(0.2, "G1 X0 Y0.25", "G1 X0.5 Y0.25 E0.01", feature="Outer wall"),
        "; FEATURE: Sparse infill",
        "G1 X0 Y0.3",
        "G1 X0.5 Y0.3 E0.03",
    )
    grid = voxelize(read_toolpath(lines), size=0.5)
    assert len(grid) == 1
    assert grid.feature_names[grid.feature[0]] == "Sparse infill"


def test_layers_without_markers_and_grouped_layers():
    lines = ["M83"]
    for n in range(1, 6):
        lines += [f"G1 Z{0.2 * n:.1f}", "G1 X0 Y0", "G1 X1 Y0 E0.05"]
    toolpath = read_toolpath(lines)
    assert toolpath.layers == 0
    np.testing.assert_allclose(layer_bounds(toolpath), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # Two layers per voxel, and the fifth layer on its own at the top.
    np.testing.assert_allclose(layer_bounds(toolpath, 2), [0, 0.4, 0.8, 1.0])
    assert voxelize(toolpath, layers_per_voxel=2).total_volume() == pytest.approx(5 * 0.05 * AREA)


def test_chunks_give_the_same_voxels(monkeypatch):
    moves = []
    for n in range(40):
        moves += [f"G1 X0 Y{0.3 * n:.1f}", f"G1 X{3 + n % 5} Y{0.3 * n + 1:.1f} E0.05"]
    toolpath = read_toolpath(gcode(*layer(0.2, *moves), *layer(0.4, *moves)))
    whole = voxelize(toolpath)
    monkeypatch.setattr(voxelize_module, "CHUNK_SEGMENTS", 7)
    chunked = voxelize(toolpath)
    np.testing.assert_array_equal(whole.index, chunked.index)
    np.testing.assert_allclose(whole.volume, chunked.volume)
    np.testing.assert_allclose(whole.coherence, chunked.coherence, atol=1e-9)
    np.testing.assert_array_equal(whole.feature, chunked.feature)


def test_bad_input():
    toolpath = read_toolpath(gcode(*layer(0.2, "G1 X0 Y0", "G1 X1 Y0 E0.1")))
    with pytest.raises(ValueError, match="positive"):
        voxelize(toolpath, size=0)
    with pytest.raises(ValueError, match="no layers"):
        voxelize(read_toolpath(["M83", "G1 X1 E1"]))


def test_vtu_and_command_line(tmp_path, capsys):
    path = tmp_path / "part.gcode"
    path.write_text("\n".join(gcode(*layer(0.2, "G1 X0 Y0", "G1 X2 Y0 E0.1"))), encoding="utf-8")
    out = tmp_path / "voxels.vtu"
    assert main([str(path), "--vtu", str(out), "--size", "0.5"]) == 0
    text = capsys.readouterr().out
    assert "voxels with material" in text
    import meshio

    mesh = meshio.read(out)
    grid = voxelize(read_toolpath_file(path))
    assert mesh.cells[0].data.shape == (len(grid), 8)
    np.testing.assert_allclose(mesh.cell_data["fraction"][0], grid.fraction)
    assert main([str(tmp_path / "missing.gcode")]) == 1


SAMPLE = Path(__file__).parents[3] / "amostras" / "travel_case_plate_1.gcode.3mf"


@pytest.mark.skipif(not SAMPLE.exists(), reason="no travel_case G-code in amostras/")
def test_voxels_weigh_what_the_slicer_says():
    """Pedido 23's criterion, on the real P2S print: 24.20 g in Bambu Studio."""
    toolpath = read_toolpath_file(SAMPLE, plate=1)
    grid = voxelize(toolpath, size=0.5)
    # Measured 23 Nov 2026: 537 387 voxels, 24.196 g (the slicer rounds to 0.01 g).
    assert grid.total_mass() == pytest.approx(toolpath.declared["filament_g"], abs=0.006)
    assert grid.shape[2] == 80
    solid = grid.feature == grid.feature_names.index("Internal solid infill")
    assert np.median(grid.fraction[solid]) == pytest.approx(1, abs=0.05)
    assert np.median(grid.coherence[solid]) > 0.95  # one direction per layer
