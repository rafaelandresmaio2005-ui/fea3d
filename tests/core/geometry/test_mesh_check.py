"""Diagnosis of meshes: closed, oriented, crossing, clean."""

import io

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.mesh_check import (
    MeshReport,
    Topology,
    check_mesh,
    face_heights,
    intersecting_pairs,
    merge_vertices,
    repeated_faces,
    winding_numbers,
)

from .conftest import box, flipped, join, self_crossing


def test_valid_cube(cube):
    report = check_mesh(cube)
    assert report.is_solid
    assert report.closed
    assert report.problems() == []
    assert report.volume == pytest.approx(1000)
    assert report.area == pytest.approx(600)
    assert (report.faces, report.vertices, report.bodies) == (12, 8, 1)


def test_stl_vertices_are_merged_without_counting_as_a_defect(cube):
    data = cube.export(file_type="stl")
    loaded = trimesh.load(io.BytesIO(data), file_type="stl", process=False)
    assert len(loaded.vertices) == 36
    report = check_mesh(loaded)
    assert report.merged_vertices == 28
    assert report.is_solid


def test_merge_tolerance_joins_float32_noise():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1 + 4e-6, 0, 0]])
    merged, faces, removed = merge_vertices(vertices, np.array([[0, 1, 2], [0, 3, 2]]))
    assert removed == 1
    assert len(merged) == 3
    assert faces.tolist() == [[0, 1, 2], [0, 1, 2]]
    _, _, removed = merge_vertices(vertices, np.array([[0, 1, 2]]), tolerance=1e-6)
    assert removed == 0


def test_hole():
    report = check_mesh(box(skip=("top",)))
    assert report.boundary_edges == 4
    assert report.open_bodies == 1
    assert report.volume is None
    assert not report.closed
    assert not report.is_solid
    assert "4 edges with a single triangle (the surface is open)" in report.problems()


def test_flipped_triangles(cube):
    report = check_mesh(flipped(cube, [0, 1]))
    assert report.inconsistent_edges > 0
    assert report.closed
    assert not report.is_solid


def test_inside_out_body(cube):
    report = check_mesh(flipped(cube))
    assert report.inverted_bodies == 1
    assert report.volume == pytest.approx(-1000)
    assert not report.is_solid


def test_cavity_is_not_inside_out(with_cavity):
    report = check_mesh(with_cavity)
    assert report.inverted_bodies == 0
    assert report.bodies == 2
    assert report.is_solid
    assert report.volume == pytest.approx(1000 - 64)


def test_cancelling_triangles(stacked_with_membrane):
    report = check_mesh(stacked_with_membrane)
    assert report.cancelling_faces == 4
    # The four sides of the shared square and its diagonal.
    assert report.non_manifold_edges == 5
    assert not report.is_solid


def test_repeated_and_degenerate_triangles(cube):
    faces = np.concatenate([cube.faces, cube.faces[:2], [[0, 0, 1]]])
    report = check_mesh(trimesh.Trimesh(cube.vertices, faces, process=False))
    assert report.duplicate_faces == 2
    assert report.degenerate_faces == 1


def test_repeated_faces_keeps_the_majority_orientation():
    faces = np.array([[0, 1, 2], [1, 2, 0], [2, 1, 0], [0, 1, 2], [3, 4, 5]])
    keep, duplicates, cancelling = repeated_faces(faces)
    # Three copies one way and one the other: one pair cancels, one copy stays.
    assert keep.tolist() == [True, False, False, False, True]
    assert (duplicates, cancelling) == (1, 2)


def test_thin_triangle_is_degenerate():
    vertices = np.array([[0, 0, 0], [10, 0, 0], [5, 1e-9, 0], [0, 5, 0]])
    heights = face_heights(vertices, np.array([[0, 1, 2], [0, 1, 3]]))
    # Right triangle 10 x 5: its smallest height is on the hypotenuse.
    assert heights[0] < 1e-6
    assert heights[1] == pytest.approx(50 / np.hypot(10, 5))


def test_unused_vertices(cube):
    vertices = np.concatenate([cube.vertices, [[50, 50, 50]]])
    report = check_mesh(trimesh.Trimesh(vertices, cube.faces, process=False))
    assert report.unused_vertices == 1
    assert report.is_solid


def test_edge_with_four_triangles(edge_to_edge):
    report = check_mesh(edge_to_edge)
    assert report.non_manifold_edges == 1
    assert not report.closed


def test_bodies_touching_at_a_corner():
    report = check_mesh(join(box(), box(offset=(10, 10, 10))))
    assert report.non_manifold_vertices == 1
    assert report.non_manifold_edges == 0
    assert not report.closed


def test_overlapping_bodies(overlapping):
    report = check_mesh(overlapping)
    assert report.overlapping_bodies == 1
    assert report.self_intersections == 0
    assert report.closed
    assert not report.is_solid


def test_self_intersection():
    report = check_mesh(self_crossing())
    assert report.self_intersections > 0
    assert report.bodies == 1
    assert not report.is_solid


def test_separate_bodies_are_valid():
    report = check_mesh(join(box(), box(offset=(20, 0, 0))))
    assert report.is_solid
    assert report.bodies == 2
    assert report.volume == pytest.approx(2000)


def test_trusting_the_mesh_connectivity(edge_to_edge):
    # Separate copies of the shared vertices: two closed bodies that touch.
    report = check_mesh(edge_to_edge, merge=False)
    assert report.is_solid
    assert report.bodies == 2


def test_empty_mesh():
    report = check_mesh(trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    assert report.problems() == ["the mesh has no triangles"]
    assert not report.is_solid


def test_crossing_pairs():
    flat = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=float)
    upright = np.array([[1, 1, -1], [1, 1, 1], [3, -1, 0]], dtype=float)
    vertices = np.concatenate([flat, upright])
    assert intersecting_pairs(vertices, np.array([[0, 1, 2], [3, 4, 5]])).tolist() == [[0, 1]]
    # Touching only: the upright triangle stands on the flat one's edge.
    standing = np.array([[2, 0, 0], [3, 0, 0], [2.5, -1, 1]], dtype=float)
    vertices = np.concatenate([flat, standing])
    assert len(intersecting_pairs(vertices, np.array([[0, 1, 2], [3, 4, 5]]))) == 0
    # Same plane: not tested.
    coplanar = flat + np.array([1.0, 1.0, 0.0])
    vertices = np.concatenate([flat, coplanar])
    assert len(intersecting_pairs(vertices, np.array([[0, 1, 2], [3, 4, 5]]))) == 0


def test_crossing_when_the_cut_runs_along_edges(overlapping):
    # Aligned cubes: the cuts run exactly along the triangles' edges and diagonals.
    assert len(intersecting_pairs(overlapping.vertices, overlapping.faces)) > 0


def test_no_crossings_on_a_fine_sphere():
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=20)
    assert len(intersecting_pairs(sphere.vertices, sphere.faces)) == 0


def test_winding_numbers(with_cavity):
    labels = Topology(np.asarray(with_cavity.faces)).bodies
    points = np.array([[1, 1, 1], [5, 5, 5], [20, 0, 0]])
    winding = winding_numbers(points, with_cavity.vertices, with_cavity.faces, labels)
    assert winding.sum(axis=1) == pytest.approx([1, 0, 0], abs=1e-9)


def test_radial_pairs_split_solids_touching_along_an_edge(edge_to_edge):
    vertices, faces, _ = merge_vertices(edge_to_edge.vertices, edge_to_edge.faces)
    topo = Topology(faces)
    pairs = topo.radial_pairs(vertices)
    assert len(pairs) == 2
    # Each pair joins two triangles of the same cube.
    assert all(topo.bodies[a] == topo.bodies[b] for a, b in pairs[:, [0, 2]])
    assert np.all(pairs[:, 0] // 12 == pairs[:, 2] // 12)


def test_radial_pairs_skip_odd_edges(cube):
    # A third triangle on an edge of the cube (a fin): no consistent pairing.
    vertices = np.concatenate([cube.vertices, [[5, -5, 0]]])
    faces = np.concatenate([cube.faces, [[0, 1, 8]]])
    topo = Topology(faces)
    assert topo.radial_pairs(vertices).shape == (0, 4)


def test_report_is_frozen(cube):
    report = check_mesh(cube)
    assert isinstance(report, MeshReport)
    with pytest.raises(AttributeError):
        report.faces = 3
