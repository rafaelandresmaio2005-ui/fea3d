"""Defective meshes for the mesh check and repair tests.

Boxes are built from quads so that the triangulation of every side is known: two boxes
that share a side then have identical (or exactly opposite) triangles there.
"""

import numpy as np
import pytest
import trimesh

# Corners of a unit cube, and its sides as quads with outward normals.
CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=float,
)
SIDES = {
    "bottom": [0, 3, 2, 1],
    "top": [4, 5, 6, 7],
    "front": [0, 1, 5, 4],
    "back": [2, 3, 7, 6],
    "left": [0, 4, 7, 3],
    "right": [1, 2, 6, 5],
}


def quads_to_triangles(quads) -> np.ndarray:
    quads = np.asarray(quads)
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def box(size=10.0, offset=(0.0, 0.0, 0.0), skip=()) -> trimesh.Trimesh:
    """Cube with sides of ``size`` mm from ``offset``, without the sides in ``skip``."""
    quads = [q for name, q in SIDES.items() if name not in skip]
    vertices = CORNERS * size + np.asarray(offset, dtype=float)
    return trimesh.Trimesh(vertices, quads_to_triangles(quads), process=False)


def join(*meshes: trimesh.Trimesh) -> trimesh.Trimesh:
    """All triangles of ``meshes`` in one mesh, without merging vertices."""
    vertices = np.concatenate([m.vertices for m in meshes])
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes[:-1]])
    faces = np.concatenate([m.faces + o for m, o in zip(meshes, offsets, strict=True)])
    return trimesh.Trimesh(vertices, faces, process=False)


def flipped(mesh: trimesh.Trimesh, which=None) -> trimesh.Trimesh:
    faces = np.array(mesh.faces)
    which = slice(None) if which is None else which
    faces[which] = faces[which][:, ::-1]
    return trimesh.Trimesh(mesh.vertices, faces, process=False)


def self_crossing() -> trimesh.Trimesh:
    """A 10 mm box whose top centre is pushed down through the bottom: one body that
    crosses itself."""
    mesh = trimesh.creation.box(extents=(10, 10, 10)).subdivide().subdivide()
    vertices = np.array(mesh.vertices)
    centre = np.flatnonzero(np.all(np.abs(vertices - [0, 0, 5]) < 1e-9, axis=1))
    vertices[centre, 2] = -8
    return trimesh.Trimesh(vertices, mesh.faces, process=False)


@pytest.fixture
def cube() -> trimesh.Trimesh:
    return box()


@pytest.fixture
def stacked_with_membrane() -> trimesh.Trimesh:
    """Two cubes stacked, each with its own side where they meet: the shared side is a pair
    of identical triangles with opposite orientation (as in a real STL from the user)."""
    return join(box(), box(offset=(0, 0, 10)))


@pytest.fixture
def side_by_side() -> trimesh.Trimesh:
    """Two cubes touching along one side, with different triangulations there."""
    other = box(offset=(10, 0, 0), skip=("left",))
    q = SIDES["left"]  # split along the other diagonal
    faces = np.concatenate([other.faces, [[q[0], q[1], q[3]], [q[1], q[2], q[3]]]])
    return join(box(), trimesh.Trimesh(other.vertices, faces, process=False))


@pytest.fixture
def edge_to_edge() -> trimesh.Trimesh:
    """Two cubes touching along one edge only."""
    return join(box(), box(offset=(10, 10, 0)))


@pytest.fixture
def overlapping() -> trimesh.Trimesh:
    """Two cubes crossing each other: 1000 + 1000 - 125 mm^3 of material."""
    return join(box(), box(offset=(5, 5, 5)))


@pytest.fixture
def with_cavity() -> trimesh.Trimesh:
    """A cube with a 4 mm cubic cavity (inner surface pointing into the cavity)."""
    return join(box(), flipped(box(4, offset=(3, 3, 3))))
