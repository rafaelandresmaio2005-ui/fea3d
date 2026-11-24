"""Level N2 solver (pedido 24): bricks per voxel, bead directions, supports, loads, N1 check."""

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.voxelize import VoxelGrid
from fea3d.core.materials.elasticity import compliance_matrix, stiffness_matrix
from fea3d.core.solver.static import Boundary, SolverError
from fea3d.core.solver.voxel import (
    MAX_FRACTION,
    faces_on_surface,
    hex_mesh,
    outer_faces,
    shape_tensor,
    solve_voxels,
    voxel_stiffness,
)
from fea3d.core.verification.n2_beam import BEAD, Bar, compare

SIZE, LAYER = 0.5, 0.2


def block(nx=20, ny=4, nz=10, angle=0.0, fraction=1.0, coherence=1.0, extra=()) -> VoxelGrid:
    """A box of voxels, all alike, plus ``extra`` (i, j, k) voxels."""
    ijk = [(i, j, k) for i in range(nx) for j in range(ny) for k in range(nz)] + list(extra)
    ijk = np.array(ijk, dtype=np.int32)
    m = len(ijk)
    volume = np.full(m, fraction * SIZE * SIZE * LAYER)
    return VoxelGrid(
        origin=np.zeros(2),
        size=SIZE,
        z_bounds=np.arange(ijk[:, 2].max() + 2) * LAYER,
        index=ijk,
        volume=volume,
        mass=volume * 1.24e-3,
        angle=np.full(m, angle),
        coherence=np.full(m, coherence),
        feature=np.zeros(m, np.uint16),
        feature_names=("Internal solid infill",),
    )


def side(faces, axis: int, sign: int) -> np.ndarray:
    return np.flatnonzero(faces.normals[:, axis] * sign > 0.5)


def pull(grid: VoxelGrid, force: float = 40.0, bead=BEAD):
    """Pull the block along X on rollers: a uniaxial stress state."""
    mesh = hex_mesh(grid)
    faces = outer_faces(mesh)
    x = faces.centres[:, 0]
    end = side(faces, 0, 1)
    end = end[x[end] > mesh.nodes[:, 0].max() - 1e-9]
    start = side(faces, 0, -1)
    start = start[x[start] < 1e-9]
    conditions = [
        Boundary("sliding", start),
        Boundary("sliding", side(faces, 1, -1)),
        Boundary("sliding", side(faces, 2, -1)),
        Boundary("force", end, np.array([force, 0, 0])),
    ]
    stiffness = voxel_stiffness(grid, mesh, stiffness_matrix(bead))
    return mesh, solve_voxels(mesh, stiffness, faces, conditions)


def test_uniaxial_tension_is_exact():
    mesh, result = pull(block())
    stress = 40 / (2 * 2)  # N over the 2 x 2 mm end
    compliance = compliance_matrix(BEAD)
    assert result.displacement[:, 0].max() == pytest.approx(10 * stress * compliance[0, 0])
    np.testing.assert_allclose(result.stress[:, 0], stress, rtol=1e-9)
    np.testing.assert_allclose(result.stress[:, 1:], 0, atol=1e-9)
    assert result.equilibrium_error < 1e-9
    assert len(mesh) == 20 * 4 * 10


def test_the_bead_direction_turns_the_material():
    along = pull(block(angle=0.0))[1].displacement[:, 0].max()
    across = pull(block(angle=np.pi / 2))[1].displacement[:, 0].max()
    compliance = compliance_matrix(BEAD)
    assert across / along == pytest.approx(compliance[1, 1] / compliance[0, 0])


def test_beads_crossing_in_a_voxel_use_the_layer_average():
    from fea3d.core.materials.elasticity import in_plane_average

    stretch = pull(block(coherence=0.0))[1].displacement[:, 0].max()
    expected = 10 * 10 * np.linalg.inv(in_plane_average(stiffness_matrix(BEAD)))[0, 0]
    assert stretch == pytest.approx(expected)


def test_fraction_of_plastic_scales_the_stiffness():
    full = pull(block())[1].displacement[:, 0].max()
    assert pull(block(fraction=0.5))[1].displacement[:, 0].max() == pytest.approx(2 * full)
    capped = pull(block(fraction=3.0))[1].displacement[:, 0].max()
    assert capped == pytest.approx(full / MAX_FRACTION)


def test_nearly_empty_voxels_are_not_elements():
    grid = block(nx=2, ny=2, nz=2)
    volume = grid.volume.copy()
    volume[0] = 0.001 * volume[0]
    thin = VoxelGrid(**{**grid.__dict__, "volume": volume})
    assert len(hex_mesh(thin)) == 7


def test_element_matrix_of_a_brick():
    P = shape_tensor(np.array([SIZE, SIZE, LAYER]))
    K = np.einsum("ab,abkl->kl", stiffness_matrix(BEAD), P)
    np.testing.assert_allclose(K, K.T, atol=1e-9)
    eigenvalues = np.linalg.eigvalsh(K)
    assert np.sum(eigenvalues < 1e-8 * eigenvalues.max()) == 6  # the rigid motions only


def test_stray_voxels_are_held_and_noted():
    # A voxel apart from the block, on the rollers of one side only.
    _, result = pull(block(extra=[(5, 10, 3)]))
    assert any("1 voxels in pieces the supports do not hold" in n for n in result.notes)
    assert result.equilibrium_error < 1e-9


def test_supports_that_let_the_part_fly():
    grid = block(nx=4, ny=2, nz=2)
    mesh = hex_mesh(grid)
    faces = outer_faces(mesh)
    stiffness = voxel_stiffness(grid, mesh, stiffness_matrix(BEAD))
    with pytest.raises(SolverError, match="no supports"):
        solve_voxels(mesh, stiffness, faces, [Boundary("force", side(faces, 0, 1), np.ones(3))])
    with pytest.raises(SolverError, match="move along x, move along y, turn about z"):
        solve_voxels(mesh, stiffness, faces, [Boundary("sliding", side(faces, 2, -1))])


def test_pressure_is_a_force_on_the_face():
    grid = block()
    mesh = hex_mesh(grid)
    faces = outer_faces(mesh)
    x = faces.centres[:, 0]
    end = side(faces, 0, 1)
    end = end[x[end] > 9.99]
    supports = [Boundary("fixed", side(faces, 0, -1)[x[side(faces, 0, -1)] < 1e-9])]
    stiffness = voxel_stiffness(grid, mesh, stiffness_matrix(BEAD))
    by_force = solve_voxels(
        mesh, stiffness, faces, [*supports, Boundary("force", end, np.array([-40.0, 0, 0]))]
    )
    by_pressure = solve_voxels(mesh, stiffness, faces, [*supports, Boundary("pressure", end, 10.0)])
    np.testing.assert_allclose(by_pressure.displacement, by_force.displacement, atol=1e-12)
    np.testing.assert_allclose(by_pressure.applied, [-40, 0, 0])


def test_faces_picked_on_the_part_surface():
    grid = block()
    mesh = hex_mesh(grid)
    faces = outer_faces(mesh)
    box = trimesh.creation.box(
        extents=(10, 2, 2), transform=trimesh.transformations.translation_matrix((5, 1, 1))
    )
    left = np.flatnonzero(box.face_normals[:, 0] < -0.9)
    picked = faces_on_surface(faces, box, left, tolerance=0.3)
    assert len(picked) == 4 * 10
    np.testing.assert_allclose(faces.centres[picked, 0], 0)
    with pytest.raises(SolverError, match="face ids"):
        faces_on_surface(faces, box, [99], tolerance=0.3)


def test_n2_agrees_with_n1_on_a_simple_part():
    """Pedido 24's criterion: a solid bar printed at 45/135 degrees, from its G-code."""
    for row in compare(Bar()):
        # Measured 24 Nov 2026: bending -0.57 %, pulling +0.44 %.
        assert abs(row.difference) < 0.02, row
        assert row.voxels == 60 * 12 * 15


def test_a_support_can_hold_only_some_axes():
    grid = block()
    mesh = hex_mesh(grid)
    faces = outer_faces(mesh)
    stiffness = voxel_stiffness(grid, mesh, stiffness_matrix(BEAD))
    x = faces.centres[:, 0]
    start = side(faces, 0, -1)
    start = start[x[start] < 1e-9]
    end = side(faces, 0, 1)
    end = end[x[end] > 9.99]
    rollers = [
        Boundary("sliding", side(faces, 1, -1)),
        Boundary("sliding", side(faces, 2, -1)),
        Boundary("force", end, np.array([40.0, 0, 0])),
    ]
    partial = solve_voxels(
        mesh, stiffness, faces, [Boundary("fixed", start, axes=(True, False, False)), *rollers]
    )
    sliding = solve_voxels(mesh, stiffness, faces, [Boundary("sliding", start), *rollers])
    np.testing.assert_allclose(partial.displacement, sliding.displacement, atol=1e-10)
