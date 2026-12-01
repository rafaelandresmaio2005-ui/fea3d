"""Alt+click picks only the flat part of a face (fix after a user test, 30 Nov 2026)."""

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.surface import SurfaceMesh


def side_triangle(mesh: trimesh.Trimesh) -> int:
    return int(np.flatnonzero(np.abs(mesh.face_normals[:, 2]) < 0.1)[0])


def test_a_round_side_is_one_face_but_not_one_flat_part():
    cylinder = trimesh.creation.cylinder(radius=10, height=5, sections=32)
    surface = SurfaceMesh(cylinder)
    seed = side_triangle(cylinder)
    whole = surface.grow_face(seed, 20.0)  # neighbours 11.25 degrees apart: all the side
    assert len(whole) == 2 * 32
    flat = surface.grow_flat(seed, 5.0)  # only the strip the click was on
    assert len(flat) == 2
    assert seed in flat
    np.testing.assert_allclose(surface.mesh.face_normals[flat] @ surface.mesh.face_normals[seed], 1)


def test_a_flat_face_is_the_same_either_way():
    box = trimesh.creation.box(extents=(10, 20, 5))
    surface = SurfaceMesh(box)
    for seed in range(len(box.faces)):
        np.testing.assert_array_equal(surface.grow_flat(seed), surface.grow_face(seed))


def test_a_wall_stops_at_its_rounded_corners():
    # A plate with rounded vertical edges: a flat wall, then facets that turn away.
    corner = trimesh.creation.cylinder(radius=2, height=5, sections=24)
    box = trimesh.creation.box(extents=(20, 4, 5))
    part = trimesh.util.concatenate(
        [box] + [corner.copy().apply_translation((x, 0, 0)) for x in (-10, 10)]
    )
    surface = SurfaceMesh(part)
    seed = int(np.flatnonzero(part.face_normals[:, 1] > 0.99)[0])
    flat = surface.grow_flat(seed)
    assert np.all(part.face_normals[flat][:, 1] > np.cos(np.radians(5)))
    with pytest.raises(IndexError):
        surface.grow_flat(len(part.faces))
