"""Tetrahedral mesh with regions and bead axes: a box meshed by fTetWild, plus the axis
rules checked point by point."""

import math

import meshio
import numpy as np
import pytest
import trimesh

from fea3d.core.geometry import tetwild_worker
from fea3d.core.geometry.regions import Region, RegionSettings, segment
from fea3d.core.geometry.tetmesh import (
    TetMesh,
    build_tetmesh,
    check_tetmesh,
    element_axes,
    element_regions,
    format_tetmesh,
    layer_directions,
    save_axes_picture,
    tetrahedralize,
)

SETTINGS = RegionSettings(
    layer_height=0.2,
    first_layer_height=0.2,
    wall_loops=2,
    outer_wall_width=0.45,
    inner_wall_width=0.45,
    top_layers=3,
    bottom_layers=3,
    infill_direction=30.0,
    solid_infill_direction=45.0,
)


def block(x=20.0, y=20.0, z=4.0) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(x, y, z))
    mesh.apply_translation((x / 2, y / 2, z / 2))
    return mesh


@pytest.fixture(scope="module")
def box_mesh():
    mesh = block()
    tetmesh, notes = build_tetmesh(mesh, segment(mesh, SETTINGS), edge_length=2.0)
    return mesh, tetmesh, notes


def angle_of(axes: np.ndarray) -> np.ndarray:
    """Direction of axis 1 in degrees, folded to [0, 180)."""
    return np.degrees(np.arctan2(axes[:, 1, 0], axes[:, 0, 0])) % 180


def test_box_mesh_is_valid(box_mesh):
    mesh, tetmesh, notes = box_mesh
    assert check_tetmesh(tetmesh, mesh.volume) == []
    assert notes == []
    assert (tetmesh.volumes() > 0).all()
    assert tetmesh.volumes().sum() == pytest.approx(1600, rel=0.01)
    assert tetmesh.quality().min() > 0.1
    assert sum(tetmesh.region_volumes().values()) == pytest.approx(tetmesh.volumes().sum())


def test_axes_are_rotations_with_axis_3_up(box_mesh):
    _, tetmesh, _ = box_mesh
    axes = tetmesh.axes
    np.testing.assert_allclose(np.linalg.det(axes), 1)
    np.testing.assert_allclose(axes[:, :, 2], np.broadcast_to([0, 0, 1], (len(axes), 3)))
    np.testing.assert_allclose(axes[:, 2, 0], 0)  # axis 1 lies in the layer
    # Axis 2 = axis 3 x axis 1.
    np.testing.assert_allclose(axes[:, :, 1], np.cross(axes[:, :, 2], axes[:, :, 0]), atol=1e-12)


def test_solid_elements_of_a_coarse_mesh_are_cross_ply(box_mesh):
    _, tetmesh, _ = box_mesh
    solid = tetmesh.regions == Region.SOLID
    tall = np.ptp(tetmesh.nodes[tetmesh.tets][:, :, 2], axis=1) >= 0.4
    assert solid.any()
    assert (tetmesh.cross_ply == (solid & tall)).all()
    # All cross-ply elements share one axis 1, the direction of the even layers.
    assert angle_of(tetmesh.axes[tetmesh.cross_ply]) == pytest.approx(45)


def test_regions_and_fractions(box_mesh):
    _, tetmesh, _ = box_mesh
    np.testing.assert_allclose(tetmesh.fractions.sum(axis=1), 1)
    assert set(np.unique(tetmesh.regions)) <= {Region.WALL, Region.SOLID, Region.INFILL}
    # The region is the one with the largest fraction.
    largest = tetmesh.fractions.max(axis=1)
    own = tetmesh.fractions[np.arange(len(tetmesh)), tetmesh.regions - 1]
    np.testing.assert_allclose(own, largest)
    # Wall elements sit within one element of a side face.
    xy = tetmesh.centroids[tetmesh.regions == Region.WALL, :2]
    assert len(xy) > 0
    assert np.minimum(xy, 20 - xy).min(axis=1).max() < 2.0


def test_vtk_file_has_the_regions_and_axes(box_mesh, tmp_path):
    _, tetmesh, _ = box_mesh
    path = tmp_path / "box.vtu"
    tetmesh.save_vtu(path)
    read = meshio.read(path)
    assert read.cells_dict["tetra"].shape == tetmesh.tets.shape
    data = {k: v[0] for k, v in read.cell_data.items()}
    for key in ("region", "layer", "axis_1", "axis_2", "axis_3", "fraction_wall", "quality"):
        assert key in data
    np.testing.assert_allclose(data["axis_1"], tetmesh.axes[:, :, 0])
    assert data["region"].tolist() == tetmesh.regions.tolist()


def test_picture_of_a_cut(box_mesh, tmp_path):
    _, tetmesh, _ = box_mesh
    path = tmp_path / "cut.png"
    save_axes_picture(tetmesh, path, z=2.0)
    assert path.stat().st_size > 10_000
    with pytest.raises(ValueError, match="no elements at z = 9"):
        save_axes_picture(tetmesh, tmp_path / "none.png", z=9.0)


def test_picture_shows_the_layer_at_the_cut(box_mesh, tmp_path):
    _, tetmesh, _ = box_mesh
    path = tmp_path / "cut.png"
    save_axes_picture(tetmesh, path, z=0.3, segmentation=SEGMENTATION)
    assert path.stat().st_size > 10_000


def test_layer_directions_of_a_cut():
    regions = np.array([Region.WALL, Region.SOLID, Region.INFILL])
    axis_1 = np.array([[0.0, 1, 0], [1, 1, 0], [1, 0, 0]]) / [[1], [np.sqrt(2)], [1]]
    unchanged, note = layer_directions(regions, axis_1, 0.3, None)
    np.testing.assert_allclose(unchanged, axis_1)
    assert note == ""
    # Layer 1 (0.2-0.4 mm) is odd: its solid lines run at 135 degrees.
    turned, note = layer_directions(regions, axis_1, 0.3, SEGMENTATION)
    assert note == "layer 1: solid lines at 135°"
    assert angle_of(_as_axes(turned)) == pytest.approx([90, 135, 0])
    # Layer 2 is even: 45 degrees.
    turned, note = layer_directions(regions, axis_1, 0.5, SEGMENTATION)
    assert note == "layer 2: solid lines at 45°"
    assert angle_of(_as_axes(turned))[1] == pytest.approx(45)
    # Outside the part: nothing changes.
    assert layer_directions(regions, axis_1, 9.0, SEGMENTATION)[1] == ""


def _as_axes(axis_1: np.ndarray) -> np.ndarray:
    axes = np.zeros((len(axis_1), 3, 3))
    axes[:, :, 0] = axis_1
    return axes


def test_report(box_mesh):
    mesh, tetmesh, notes = box_mesh
    text = format_tetmesh("box", tetmesh, mesh.volume, notes)
    assert text.startswith("box\n")
    assert "valid mesh" in text
    assert "mix two or more regions" in text


# Axis rules, without fTetWild.

SEGMENTATION = segment(block(), SETTINGS)


def directions(points, regions, heights=None) -> np.ndarray:
    _, axes, _ = element_axes(
        np.array(points, dtype=float), np.array(regions), SEGMENTATION, heights
    )
    return angle_of(axes)


def test_walls_follow_the_outline():
    angles = directions([[0.3, 10, 2], [10, 0.3, 2], [19.7, 7, 2], [10, 19.8, 2]], [1, 1, 1, 1])
    assert angles == pytest.approx([90, 0, 90, 0])


def test_solid_layers_alternate():
    # Layer 0 (0-0.2 mm) at 45 degrees, layer 1 at 135, layer 2 at 45 again.
    angles = directions([[10, 10, 0.1], [10, 10, 0.3], [10, 10, 0.5]], [2, 2, 2])
    assert angles == pytest.approx([45, 135, 45])


def test_tall_solid_elements_are_cross_ply():
    # 0.39 mm tall: within two layers, keeps its layer's direction; 0.4 mm: both directions.
    points = [[10, 10, 0.3], [10, 10, 0.3], [10, 10, 0.5]]
    heights = np.array([0.39, 0.4, 2.0])
    _, axes, cross_ply = element_axes(np.array(points), np.array([2, 2, 2]), SEGMENTATION, heights)
    assert cross_ply.tolist() == [False, True, True]
    assert angle_of(axes) == pytest.approx([135, 45, 45])
    # Walls and infill are never cross-ply.
    _, _, flags = element_axes(np.array(points), np.array([1, 3, 3]), SEGMENTATION, heights)
    assert not flags.any()


def test_infill_uses_the_pattern_direction():
    assert directions([[10, 10, 2]], [3]) == pytest.approx([30])


def test_centroids_slightly_outside_take_the_nearest_layer():
    layers, _, _ = element_axes(
        np.array([[10.0, 10, 4.05], [10, 10, -0.05]]), np.array([2, 2]), SEGMENTATION
    )
    assert layers.tolist() == [19, 0]


def test_element_regions_sample_a_lattice():
    nodes = np.array(
        [
            [10, 10, 2],
            [11, 10, 2],
            [10, 11, 2],
            [10, 10, 3],  # inside the infill
            [0.1, 10, 2],
            [0.6, 10, 2],
            [0.1, 11, 2],
            [0.1, 10, 3],  # in the wall band
            [5, 5, 0.3],
            [6, 5, 0.3],
            [5, 6, 0.3],
            [5, 5, 1.6],  # across the bottom shell
        ],
        dtype=float,
    )
    tets = np.arange(12).reshape(3, 4)
    regions, fractions = element_regions(nodes, tets, SEGMENTATION)
    # The third element is half shell, half infill on the lattice: the tie goes to the
    # centroid (z 0.625, in the infill).
    assert regions.tolist() == [Region.INFILL, Region.WALL, Region.INFILL]
    assert fractions[0].tolist() == [0, 0, 1]
    assert fractions[1].tolist() == [1, 0, 0]
    # The fractions count 20 lattice points: the volume below z = 0.6 (the bottom shell)
    # is 1 - (1.0 / 1.3)^3 = 54.5 % of this element.
    assert fractions[2][0] == 0
    assert fractions[2][1] == pytest.approx(0.545, abs=0.05)
    assert fractions[2].sum() == pytest.approx(1)


def test_points_outside_the_outline_count_as_wall():
    nodes = np.array([[-0.05, 10, 2], [0.2, 10, 2], [-0.05, 10.3, 2], [-0.05, 10, 2.3]])
    regions, fractions = element_regions(nodes, np.array([[0, 1, 2, 3]]), SEGMENTATION)
    assert regions.tolist() == [Region.WALL]
    assert fractions[0].tolist() == [1, 0, 0]


# Failures of fTetWild.


def test_crash_is_retried_then_made_without_optimization(monkeypatch):
    calls = []

    def flaky(vertices, faces, **options):
        calls.append(options["optimize"])
        if len(calls) < 3:
            raise tetwild_worker.TetWildError("fTetWild crashed (signal 11)")
        nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        return {"nodes": nodes, "tets": np.array([[0, 1, 2, 3]])}

    monkeypatch.setattr(tetwild_worker, "run", flaky)
    _, tets, notes = tetrahedralize(block())
    assert calls == [True, True, False]
    assert len(tets) == 1
    assert notes[-1] == "the mesh was made without fTetWild's optimization"
    assert notes[0] == "fTetWild failed (fTetWild crashed (signal 11))"


def test_repeated_failure_is_raised(monkeypatch):
    def broken(vertices, faces, **options):
        raise tetwild_worker.TetWildError("no")

    monkeypatch.setattr(tetwild_worker, "run", broken)
    with pytest.raises(tetwild_worker.TetWildError):
        tetrahedralize(block())


def test_problems_are_reported():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 5, 5]], dtype=float)
    one = {
        "tets": np.array([[0, 1, 2, 3]]),
        "regions": np.array([1]),
        "layers": np.array([0]),
        "axes": np.eye(3)[None],
        "fractions": np.array([[1.0, 0, 0]]),
        "cross_ply": np.array([False]),
    }
    flat = TetMesh(nodes, **one)
    problems = check_tetmesh(flat, solid_volume=1.0)
    assert any("differs from the solid's" in p for p in problems)
    assert "1 nodes belong to no element" in problems
    assert math.isclose(flat.volumes()[0], 1 / 6)
    bad_axes = TetMesh(nodes[:4], **{**one, "axes": -np.eye(3)[None]})
    assert "some local axes are not a proper rotation" in check_tetmesh(bad_axes, 1 / 6)
    empty = TetMesh(
        nodes,
        np.zeros((0, 4), int),
        np.zeros(0, int),
        np.zeros(0, int),
        np.zeros((0, 3, 3)),
        np.zeros((0, 3)),
        np.zeros(0, bool),
    )
    assert check_tetmesh(empty, 1) == ["the mesh has no elements"]
