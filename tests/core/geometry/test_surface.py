"""Picking faces on a surface mesh: growing, area, normal and flatness."""

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.surface import SurfaceMesh

SECTIONS = 32


def _box() -> SurfaceMesh:
    return SurfaceMesh(trimesh.creation.box(extents=(10, 20, 30)))


def _cylinder() -> SurfaceMesh:
    return SurfaceMesh(trimesh.creation.cylinder(radius=5, height=10, sections=SECTIONS))


def plate_with_hole() -> trimesh.Trimesh:
    """40 x 30 x 5 mm plate, centred, with a vertical 10 mm hole through it."""
    plate = trimesh.creation.box(extents=(40, 30, 5))
    hole = trimesh.creation.cylinder(radius=5, height=10, sections=SECTIONS)
    return plate.difference(hole)


def _triangle_facing(surface: SurfaceMesh, direction) -> int:
    """Index of a triangle whose normal points along ``direction``."""
    hits = np.flatnonzero(surface.mesh.face_normals @ np.asarray(direction, float) > 0.999)
    return int(hits[0])


@pytest.mark.parametrize(
    ("direction", "area"),
    [((0, 0, 1), 200), ((0, 0, -1), 200), ((1, 0, 0), 600), ((0, -1, 0), 300)],
)
def test_box_side_is_one_flat_face(direction, area):
    box = _box()
    face = box.grow_face(_triangle_facing(box, direction))
    selection = box.describe(face)
    assert face.size == 2
    assert selection.area == pytest.approx(area)
    np.testing.assert_allclose(selection.normal, direction, atol=1e-12)
    assert selection.is_flat


def test_round_side_of_a_cylinder_is_one_face():
    cylinder = _cylinder()
    seed = int(np.flatnonzero(np.abs(cylinder.mesh.face_normals[:, 2]) < 1e-9)[0])
    side = cylinder.describe(cylinder.grow_face(seed, max_angle_deg=20))
    polygon_perimeter = SECTIONS * 2 * 5 * np.sin(np.pi / SECTIONS)
    assert side.triangles.size == 2 * SECTIONS
    assert side.area == pytest.approx(polygon_perimeter * 10)
    assert side.normal is None  # normals all round cancel out
    assert not side.is_flat


def test_small_angle_limit_selects_a_single_facet():
    cylinder = _cylinder()
    seed = int(np.flatnonzero(np.abs(cylinder.mesh.face_normals[:, 2]) < 1e-9)[0])
    facet = cylinder.describe(cylinder.grow_face(seed, max_angle_deg=5))
    assert facet.triangles.size == 2
    assert facet.is_flat


def test_caps_stop_at_the_sharp_edge():
    cylinder = _cylinder()
    top = cylinder.describe(cylinder.grow_face(_triangle_facing(cylinder, (0, 0, 1))))
    assert top.area == pytest.approx(SECTIONS / 2 * 25 * np.sin(2 * np.pi / SECTIONS))
    np.testing.assert_allclose(top.normal, (0, 0, 1), atol=1e-12)


def test_hole_in_a_plate():
    plate = SurfaceMesh(plate_with_hole())
    assert plate.mesh.is_watertight
    top = plate.describe(plate.grow_face(_triangle_facing(plate, (0, 0, 1))))
    hole_area = SECTIONS / 2 * 25 * np.sin(2 * np.pi / SECTIONS)
    assert top.area == pytest.approx(40 * 30 - hole_area)
    assert top.is_flat

    # A wall triangle of the hole: horizontal normal, pointing towards the axis.
    centres = plate.mesh.triangles_center
    normals = plate.mesh.face_normals
    inward = np.einsum("ij,ij->i", normals[:, :2], -centres[:, :2])
    seed = int(np.flatnonzero((np.abs(normals[:, 2]) < 1e-9) & (inward > 0))[0])
    hole = plate.describe(plate.grow_face(seed))
    assert hole.area == pytest.approx(SECTIONS * 2 * 5 * np.sin(np.pi / SECTIONS) * 5)
    assert hole.normal is None


def test_two_faces_together():
    box = _box()
    top = box.grow_face(_triangle_facing(box, (0, 0, 1)))
    side = box.grow_face(_triangle_facing(box, (1, 0, 0)))
    both = box.describe(np.concatenate([top, side]))
    assert both.area == pytest.approx(800)
    expected = np.array([600, 0, 200]) / np.hypot(600, 200)
    np.testing.assert_allclose(both.normal, expected, atol=1e-12)
    assert both.max_deviation_deg == pytest.approx(np.degrees(np.arccos(expected[2])))
    assert not both.is_flat


def test_centroid_of_a_face():
    box = _box()
    top = box.describe(box.grow_face(_triangle_facing(box, (0, 0, 1))))
    np.testing.assert_allclose(top.centroid, (0, 0, 15), atol=1e-12)


def test_load_merges_duplicate_vertices_from_stl(tmp_path):
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=(10, 20, 30)).export(path)  # STL repeats vertices
    box = SurfaceMesh.load(path)
    assert len(box.vertices) == 8
    assert box.grow_face(0).size == 2


def test_invalid_input():
    box = _box()
    with pytest.raises(IndexError):
        box.grow_face(12)
    with pytest.raises(ValueError, match="no triangles"):
        box.describe([])
    with pytest.raises(IndexError):
        box.describe([99])
    with pytest.raises(ValueError, match="no triangles"):
        SurfaceMesh(trimesh.Trimesh())
