"""Bolts (pedido 26): the hole's axis and bearing faces, the rigid spider (RBE2), the
preload, and several load cases."""

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.holes import HoleError, fit_hole
from fea3d.core.materials.elasticity import isotropic, stiffness_matrix
from fea3d.core.schemas.loads import Bolt, FixedSupport, ForceLoad, LoadCase
from fea3d.core.solver.model import boundaries_for_load_case
from fea3d.core.solver.static import facet_normals, solve_static
from fea3d.core.verification.cases import _gmsh_mesh

pytest.importorskip("gmsh")

LENGTH, WIDTH, THICK, HOLE_X, RADIUS = 40.0, 12.0, 4.0, 32.0, 2.5
STEEL_LIKE = stiffness_matrix(isotropic(2000.0, 0.35))


@pytest.fixture(scope="module")
def bar():
    """A bar clamped at x = 0 with a round hole through it near the other end."""

    def build(gmsh):
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, LENGTH, WIDTH, THICK)
        hole = occ.addCylinder(HOLE_X, WIDTH / 2, -1, 0, 0, THICK + 2, RADIUS)
        occ.cut([(3, box)], [(3, hole)])
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 1.2)

    mesh = _gmsh_mesh(build)
    facets = mesh.boundary_facets()
    normal, _ = facet_normals(mesh, facets)
    triangles = mesh.facets[:, facets].T.copy()
    corners = mesh.p.T[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    wrong = np.einsum("ij,ij->i", cross, normal) < 0
    triangles[wrong] = triangles[wrong][:, ::-1]
    surface = trimesh.Trimesh(mesh.p.T, triangles, process=False)
    stiffness = np.broadcast_to(STEEL_LIKE, (mesh.nelements, 6, 6)).copy()
    return mesh, surface, stiffness


def faces_where(surface, test) -> tuple[int, ...]:
    centres, normals = surface.triangles_center, surface.face_normals
    return tuple(int(i) for i in np.flatnonzero(test(centres, normals)))


def wall(surface):
    def on_wall(c, n):
        r = np.hypot(c[:, 0] - HOLE_X, c[:, 1] - WIDTH / 2)
        return (r < RADIUS + 0.2) & (np.abs(n[:, 2]) < 0.1)

    return faces_where(surface, on_wall)


def clamp(surface):
    return FixedSupport(name="clamp", faces=faces_where(surface, lambda c, n: n[:, 0] < -0.99))


def test_the_hole_is_found(bar):
    _, surface, _ = bar
    hole = fit_hole(surface, wall(surface), washer=8.0)
    assert abs(abs(hole.axis[2]) - 1) < 1e-6
    assert hole.radius == pytest.approx(RADIUS, rel=0.02)
    assert hole.length == pytest.approx(THICK, rel=1e-3)
    assert hole.centre[:2] == pytest.approx([HOLE_X, WIDTH / 2], abs=0.05)
    # Washer 8 mm: an annulus at each end, cut where the bar ends at x = 40 (4 + 2.5 > 8/2).
    ring = np.pi * (4.0**2 - RADIUS**2)
    for area in hole.bearing_areas:
        assert area == pytest.approx(ring, rel=0.15)


def test_flat_faces_are_not_a_hole(bar):
    _, surface, _ = bar
    with pytest.raises(HoleError, match="not the wall of a round hole"):
        fit_hole(surface, faces_where(surface, lambda c, n: n[:, 2] > 0.99))


def test_the_bolt_carries_its_force_as_a_rigid_spider(bar):
    mesh, surface, stiffness = bar
    case = LoadCase(
        name="pull down",
        supports=(clamp(surface),),
        bolts=(Bolt(name="M5", faces=wall(surface), force=(0.0, 0.0, -50.0)),),
    )
    result = solve_static(mesh, stiffness, boundaries_for_load_case(mesh, surface, case), 1)
    assert result.equilibrium_error < 1e-6
    assert result.applied == pytest.approx([0, 0, -50])
    # The wall of the hole moves as a rigid body: the displacement of its points is an
    # affine (translation + small rotation) function of their position.
    hole = fit_hole(surface, wall(surface))
    points = np.unique(surface.faces[list(wall(surface))])
    xyz = surface.vertices[points]
    u = result.nodal_displacement[points]
    fit = np.column_stack([np.ones(len(xyz)), xyz - hole.centre])
    coefficients, *_ = np.linalg.lstsq(fit, u, rcond=None)
    assert np.abs(fit @ coefficients - u).max() < 1e-6 * np.abs(u).max()
    assert u[:, 2].mean() < 0


def test_a_holding_bolt_is_a_support(bar):
    mesh, surface, stiffness = bar
    tip = faces_where(surface, lambda c, n: n[:, 0] > 0.99)
    case = LoadCase(
        name="hang",
        bolts=(Bolt(name="M5", faces=wall(surface), holds=True),),
        loads=(ForceLoad(name="tip", faces=tip, force=(0.0, 0.0, -10.0)),),
    )
    result = solve_static(mesh, stiffness, boundaries_for_load_case(mesh, surface, case), 1)
    assert result.equilibrium_error < 1e-6


def test_preload_squeezes_the_part_and_balances(bar):
    mesh, surface, stiffness = bar
    case = LoadCase(
        name="tightened",
        supports=(clamp(surface),),
        bolts=(Bolt(name="M5", faces=wall(surface), preload=500.0, washer=8.0),),
    )
    result = solve_static(mesh, stiffness, boundaries_for_load_case(mesh, surface, case), 1)
    assert np.linalg.norm(result.applied) < 1e-9
    assert np.linalg.norm(result.reaction) < 1e-6 * 500
    # Squeezed through the thickness under the washer: sigma_zz is compressive there.
    centroids = mesh.p[:, mesh.t].mean(axis=1).T
    r = np.hypot(centroids[:, 0] - HOLE_X, centroids[:, 1] - WIDTH / 2)
    under = (r > RADIUS) & (r < 3.5)
    assert result.stress[under, 2].mean() < -0.1 * 500 / (np.pi * (4**2 - RADIUS**2))
