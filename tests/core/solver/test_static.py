"""The static solver against the cantilever of pedido 03 and exact uniform states."""

import numpy as np
import pytest
from skfem import MeshTet

from fea3d.core.materials.elasticity import (
    compliance_matrix,
    isotropic,
    rotate_stiffness,
    rotation_about_z,
    stiffness_matrix,
)
from fea3d.core.solver import static
from fea3d.core.solver.static import Boundary, SolverError, solve_static
from fea3d.core.verification.cantilever import (
    EXAMPLE_PLA,
    CantileverCase,
    fe_tip_deflection,
    static_solver_tip_deflection,
)

PLA = stiffness_matrix(EXAMPLE_PLA)


def block(size=(10.0, 4.0, 6.0), divisions=(4, 2, 3), rotation_deg=0.0) -> MeshTet:
    axes = [np.linspace(0, s, n + 1) for s, n in zip(size, divisions, strict=True)]
    mesh = MeshTet.init_tensor(*axes)
    if rotation_deg:
        R = rotation_about_z(rotation_deg)
        mesh = MeshTet(R @ mesh.p, mesh.t)
    return mesh


def faces(mesh: MeshTet, where) -> np.ndarray:
    facets = mesh.boundary_facets()
    centres = mesh.p[:, mesh.facets[:, facets]].mean(axis=1)
    return facets[where(*centres)]


def every(mesh: MeshTet, C: np.ndarray) -> np.ndarray:
    return np.broadcast_to(C, (mesh.nelements, 6, 6))


@pytest.mark.parametrize(("order", "divisions"), [(1, 2), (2, 1), (2, 2)])
def test_cantilever_matches_pedido_03(order, divisions):
    """Pedido 13's acceptance test: the beam of pedido 03 gives the same deflection."""
    case = CantileverCase(EXAMPLE_PLA)
    reference = fe_tip_deflection(case, divisions, order).tip_deflection
    assert static_solver_tip_deflection(case, divisions, order) == pytest.approx(
        reference, rel=1e-8
    )


def test_iterative_solver_matches_the_direct_one(monkeypatch):
    case = CantileverCase(EXAMPLE_PLA)
    direct = static_solver_tip_deflection(case, 2)
    monkeypatch.setattr(static, "DIRECT_LIMIT", 0)
    assert static_solver_tip_deflection(case, 2) == pytest.approx(direct, rel=1e-6)


def uniaxial(mesh: MeshTet, C: np.ndarray, p: float = 2.0, order: int = 2):
    """Sliding supports on x = 0, y = 0, z = 0 and pressure p on x = Lx."""
    lx = mesh.p[0].max()
    conditions = [
        Boundary("sliding", faces(mesh, lambda x, y, z: x < 1e-9)),
        Boundary("sliding", faces(mesh, lambda x, y, z: y < 1e-9)),
        Boundary("sliding", faces(mesh, lambda x, y, z: z < 1e-9)),
        Boundary("pressure", faces(mesh, lambda x, y, z: x > lx - 1e-9), p),
    ]
    return solve_static(mesh, every(mesh, C), conditions, order)


@pytest.mark.parametrize("order", [1, 2])
def test_uniaxial_compression_is_exact(order):
    mesh = block()
    result = uniaxial(mesh, PLA, p=2.0, order=order)
    # Uniform stress: -2 MPa along x, nothing else.
    np.testing.assert_allclose(
        result.stress, np.broadcast_to([-2, 0, 0, 0, 0, 0], (mesh.nelements, 6)), atol=1e-9
    )
    strain = compliance_matrix(EXAMPLE_PLA) @ [-2, 0, 0, 0, 0, 0]
    u = result.nodal_displacement
    np.testing.assert_allclose(u, mesh.p.T * strain[:3], atol=1e-12)
    # The supports push back with the 2 MPa x 4 x 6 mm^2 = 48 N.
    np.testing.assert_allclose(result.applied, [-48, 0, 0], atol=1e-9)
    np.testing.assert_allclose(result.reaction, [48, 0, 0], atol=1e-8)
    assert result.equilibrium_error < 1e-10


def test_hydrostatic_pressure():
    mesh = block()
    lx, ly, lz = mesh.p.max(axis=1)
    conditions = [
        Boundary("sliding", faces(mesh, lambda x, y, z: x < 1e-9)),
        Boundary("sliding", faces(mesh, lambda x, y, z: y < 1e-9)),
        Boundary("sliding", faces(mesh, lambda x, y, z: z < 1e-9)),
        Boundary("pressure", faces(mesh, lambda x, y, z: x > lx - 1e-9), 1.5),
        Boundary("pressure", faces(mesh, lambda x, y, z: y > ly - 1e-9), 1.5),
        Boundary("pressure", faces(mesh, lambda x, y, z: z > lz - 1e-9), 1.5),
    ]
    iso = stiffness_matrix(isotropic(2000, 0.3))
    result = solve_static(mesh, every(mesh, iso), conditions)
    expected = np.broadcast_to([-1.5, -1.5, -1.5, 0, 0, 0], (mesh.nelements, 6))
    np.testing.assert_allclose(result.stress, expected, atol=1e-9)
    assert result.von_mises == pytest.approx(np.zeros(mesh.nelements), abs=1e-8)


def test_sliding_on_inclined_faces():
    # The same uniaxial test with the block and its material turned 30 degrees about z:
    # the sliding faces are no longer along the axes.
    angle = 30.0
    mesh = block(rotation_deg=angle)
    R = rotation_about_z(angle)
    C = rotate_stiffness(PLA, R)
    normal = R[:, 0]  # the loaded end's outward normal
    corner = R @ [10.0, 0, 0]
    n_y = R[:, 1]
    conditions = [
        Boundary(
            "sliding", faces(mesh, lambda x, y, z: np.abs(x * normal[0] + y * normal[1]) < 1e-9)
        ),
        Boundary("sliding", faces(mesh, lambda x, y, z: np.abs(x * n_y[0] + y * n_y[1]) < 1e-9)),
        Boundary("sliding", faces(mesh, lambda x, y, z: z < 1e-9)),
        Boundary(
            "pressure",
            faces(
                mesh,
                lambda x, y, z: (
                    np.abs((x - corner[0]) * normal[0] + (y - corner[1]) * normal[1]) < 1e-9
                ),
            ),
            2.0,
        ),
    ]
    result = solve_static(mesh, every(mesh, C), conditions)
    from fea3d.core.materials.elasticity import stress_to_local

    local = stress_to_local(result.stress, np.broadcast_to(R, (mesh.nelements, 3, 3)))
    np.testing.assert_allclose(
        local, np.broadcast_to([-2, 0, 0, 0, 0, 0], (mesh.nelements, 6)), atol=1e-8
    )


def test_turned_material_gives_the_same_beam():
    # A beam along y with its material turned 90 degrees bends like the beam along x.
    case = CantileverCase(EXAMPLE_PLA)
    along_x = static_solver_tip_deflection(case, 1)
    mesh = MeshTet.init_tensor(
        np.linspace(0, 10, 2), np.linspace(0, 100, 11), np.linspace(0, 10, 2)
    )
    C = rotate_stiffness(PLA, rotation_about_z(90))
    conditions = [
        Boundary("fixed", faces(mesh, lambda x, y, z: y < 1e-9)),
        Boundary("force", faces(mesh, lambda x, y, z: y > 100 - 1e-9), np.array([0, 0, -100.0])),
    ]
    result = solve_static(mesh, every(mesh, C), conditions, order=2)
    tip = mesh.p[1] > 100 - 1e-9
    deflection = -result.nodal_displacement[tip, 2].mean()
    # Vertex mean, not the face integral: close, not identical.
    assert deflection == pytest.approx(along_x, rel=0.02)


def test_missing_supports_are_named():
    mesh = block()
    pressure = Boundary("pressure", faces(mesh, lambda x, y, z: x > 10 - 1e-9), 1.0)
    with pytest.raises(SolverError, match="no supports"):
        solve_static(mesh, every(mesh, PLA), [pressure])
    slide = Boundary("sliding", faces(mesh, lambda x, y, z: x < 1e-9))
    with pytest.raises(SolverError, match="free to move along y, move along z, turn about x"):
        solve_static(mesh, every(mesh, PLA), [slide, pressure])


def test_bad_input():
    mesh = block()
    with pytest.raises(SolverError, match="unknown boundary"):
        Boundary("glue", np.array([0]))
    with pytest.raises(SolverError, match="no facets"):
        Boundary("fixed", np.array([], dtype=int), name="wall")
    with pytest.raises(SolverError, match="three components"):
        Boundary("force", np.array([0]), 5.0)
    with pytest.raises(SolverError, match="one value"):
        Boundary("pressure", np.array([0]), np.ones(3))
    fixed = Boundary("fixed", faces(mesh, lambda x, y, z: x < 1e-9))
    with pytest.raises(SolverError, match="one 6x6 stiffness per element"):
        solve_static(mesh, PLA, [fixed])
    with pytest.raises(SolverError, match="order"):
        solve_static(mesh, every(mesh, PLA), [fixed], order=3)


def test_a_support_can_hold_only_some_axes():
    """Holding only Ux on the end is the same as letting it slide on it (pedido do Rafael)."""
    mesh = block()
    end = faces(mesh, lambda x, y, z: x < 1e-9)
    rollers = [
        Boundary("sliding", faces(mesh, lambda x, y, z: y < 1e-9)),
        Boundary("sliding", faces(mesh, lambda x, y, z: z < 1e-9)),
        Boundary("force", faces(mesh, lambda x, y, z: x > 10 - 1e-9), np.array([50.0, 0, 0])),
    ]
    partial = solve_static(
        mesh, every(mesh, PLA), [Boundary("fixed", end, axes=(True, False, False)), *rollers]
    )
    sliding = solve_static(mesh, every(mesh, PLA), [Boundary("sliding", end), *rollers])
    np.testing.assert_allclose(partial.displacement, sliding.displacement, atol=1e-10)
    with pytest.raises(SolverError, match="holds no axis"):
        Boundary("fixed", end, axes=(False, False, False))
