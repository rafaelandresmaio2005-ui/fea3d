"""From the part to the solver: element materials, picked faces and load cases."""

import numpy as np
import pytest
import trimesh
from skfem import MeshTet

from fea3d.core.geometry.regions import Region
from fea3d.core.geometry.tetmesh import TetMesh
from fea3d.core.geometry.tetwild_worker import orient_tets
from fea3d.core.materials.elasticity import (
    in_plane_average,
    isotropic,
    rotate_stiffness,
    rotation_about_z,
    stiffness_matrix,
)
from fea3d.core.schemas.loads import FixedSupport, ForceLoad, LoadCase, PressureLoad
from fea3d.core.solver.model import (
    boundaries_for_load_case,
    element_stiffness,
    facets_for_faces,
    skfem_mesh,
)
from fea3d.core.solver.static import SolverError, facet_normals, solve_static
from fea3d.core.verification.cantilever import EXAMPLE_PLA

BEAD = stiffness_matrix(EXAMPLE_PLA)
INFILL = stiffness_matrix(isotropic(200, 0.3))


def box_parts(size=(20.0, 10.0, 6.0), divisions=(4, 2, 2)):
    """The surface of a box (12 triangles) and a tetrahedral mesh of it."""
    surface = trimesh.creation.box(extents=size)
    surface.apply_translation(np.array(size) / 2)
    axes = [np.linspace(0, s, n + 1) for s, n in zip(size, divisions, strict=True)]
    mesh = MeshTet.init_tensor(*axes)
    return surface, mesh


def triangles_facing(surface: trimesh.Trimesh, direction) -> list[int]:
    return np.flatnonzero(surface.face_normals @ np.asarray(direction, float) > 0.99).tolist()


def tetmesh_of(mesh: MeshTet, regions, cross_ply=None, angle=0.0) -> TetMesh:
    n = mesh.nelements
    nodes = mesh.p.T.copy()
    tets = orient_tets(nodes, mesh.t.T.copy())
    return TetMesh(
        nodes,
        tets,
        np.asarray(regions),
        np.zeros(n, dtype=int),
        np.broadcast_to(rotation_about_z(angle), (n, 3, 3)).copy(),
        np.zeros((n, 3)),
        np.zeros(n, dtype=bool) if cross_ply is None else np.asarray(cross_ply),
    )


def test_element_stiffness_by_region():
    _, mesh = box_parts()
    n = mesh.nelements
    regions = np.array([Region.WALL, Region.SOLID, Region.SOLID, Region.INFILL] * (n // 4))
    cross = np.array([False, True, False, False] * (n // 4))
    tetmesh = tetmesh_of(mesh, regions, cross, angle=30)
    C = element_stiffness(tetmesh, BEAD, INFILL)
    R = rotation_about_z(30)
    np.testing.assert_allclose(C[0], rotate_stiffness(BEAD, R))
    np.testing.assert_allclose(C[1], rotate_stiffness(in_plane_average(BEAD, (0, 90)), R))
    np.testing.assert_allclose(C[2], rotate_stiffness(BEAD, R))
    np.testing.assert_allclose(C[3], rotate_stiffness(INFILL, R))
    assert skfem_mesh(tetmesh).nelements == n


def test_mixed_elements_average_their_regions():
    """An element that holds wall and infill gets each, in its own axes, by its share."""
    _, mesh = box_parts()
    n = mesh.nelements
    tetmesh = tetmesh_of(mesh, np.full(n, Region.INFILL))
    fractions = np.tile([0.25, 0.25, 0.5], (n, 1))
    own = np.stack(
        [
            np.broadcast_to(rotation_about_z(0), (n, 3, 3)),  # walls along x
            np.broadcast_to(rotation_about_z(45), (n, 3, 3)),  # solid layer at 45
            np.broadcast_to(rotation_about_z(45), (n, 3, 3)),  # infill direction
        ],
        axis=1,
    )
    tall = np.arange(n) % 2 == 0
    mixed = TetMesh(
        tetmesh.nodes, tetmesh.tets, tetmesh.regions, tetmesh.layers, tetmesh.axes,
        fractions, np.zeros(n, bool), own.copy(), tall,
    )  # fmt: skip
    C = element_stiffness(mixed, BEAD, INFILL)
    R0, R45 = rotation_about_z(0), rotation_about_z(45)
    for k, solid in ((0, in_plane_average(BEAD, (0, 90))), (1, BEAD)):
        expected = (
            0.25 * rotate_stiffness(BEAD, R0)
            + 0.25 * rotate_stiffness(solid, R45)
            + 0.5 * rotate_stiffness(INFILL, R45)
        )
        np.testing.assert_allclose(C[k], expected)


def test_picked_faces_become_mesh_facets():
    surface, mesh = box_parts()
    left = facets_for_faces(mesh, surface, triangles_facing(surface, [-1, 0, 0]))
    centres = mesh.p[:, mesh.facets[:, left]].mean(axis=1)
    assert len(left) == 2 * 2 * 2  # 2 x 2 squares of 2 triangles on the 10 x 6 face
    assert np.allclose(centres[0], 0)
    normal, area = facet_normals(mesh, left)
    np.testing.assert_allclose(normal, np.broadcast_to([-1, 0, 0], normal.shape), atol=1e-12)
    assert area.sum() == pytest.approx(60)


def test_facets_on_an_edge_go_to_the_face_they_lie_in():
    surface, mesh = box_parts()
    top = facets_for_faces(mesh, surface, triangles_facing(surface, [0, 0, 1]))
    side = facets_for_faces(mesh, surface, triangles_facing(surface, [0, -1, 0]))
    assert len(np.intersect1d(top, side)) == 0
    assert facet_normals(mesh, top)[1].sum() == pytest.approx(200)


def test_bad_face_ids():
    surface, mesh = box_parts()
    with pytest.raises(SolverError, match="face ids must be below 12"):
        facets_for_faces(mesh, surface, [12])


def test_load_case_end_to_end():
    surface, mesh = box_parts()
    case = LoadCase(
        name="push",
        supports=(FixedSupport(name="base", faces=tuple(triangles_facing(surface, [-1, 0, 0]))),),
        loads=(
            ForceLoad(
                name="pull",
                faces=tuple(triangles_facing(surface, [1, 0, 0])),
                force=("120 N", "0 N", "0 N"),
            ),
            PressureLoad(
                name="squeeze",
                faces=tuple(triangles_facing(surface, [0, 0, 1])),
                pressure="0.1 MPa",
            ),
        ),
    )
    boundaries = boundaries_for_load_case(mesh, surface, case)
    assert [b.kind for b in boundaries] == ["fixed", "force", "pressure"]
    tetmesh = tetmesh_of(mesh, np.full(mesh.nelements, Region.WALL))
    result = solve_static(mesh, element_stiffness(tetmesh, BEAD, INFILL), boundaries)
    # 120 N along x plus 0.1 MPa x 200 mm^2 = 20 N down.
    np.testing.assert_allclose(result.applied, [120, 0, -20], atol=1e-9)
    assert result.equilibrium_error < 1e-8
    assert result.nodal_displacement[:, 0].max() > 0
