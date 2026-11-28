"""N2 solver at scale (pedido 25): block assembly, element operator, parallel multigrid."""

import numpy as np
import pytest
import scipy.sparse as sp

from fea3d.core.materials.elasticity import stiffness_matrix
from fea3d.core.solver import voxel
from fea3d.core.solver.multigrid import bsr_matvec
from fea3d.core.solver.n2_benchmark import cantilever, run, table
from fea3d.core.solver.static import Boundary
from fea3d.core.verification.n2_beam import BEAD


@pytest.fixture(scope="module")
def bar():
    grid = cantilever(4000)
    mesh = voxel.hex_mesh(grid)
    stiffness = voxel.voxel_stiffness(grid, mesh, stiffness_matrix(BEAD))
    faces = voxel.outer_faces(mesh)
    x = faces.centres[:, 0]
    length = mesh.nodes[:, 0].max()
    conditions = [
        Boundary("fixed", np.flatnonzero((faces.normals[:, 0] < -0.5) & (x < 1e-9))),
        Boundary(
            "force",
            np.flatnonzero((faces.normals[:, 0] > 0.5) & (x > length - 1e-9)),
            np.array([0.0, 0.0, -1.0]),
        ),
    ]
    return mesh, stiffness, faces, conditions


def test_block_assembly_is_the_element_sum(bar):
    mesh, stiffness, _, _ = bar
    K = voxel.assemble(mesh, stiffness)
    assert sp.isspmatrix_bsr(K)
    assert K.blocksize == (3, 3)
    # Rigid motions cost no energy, and the matrix is symmetric.
    motions = voxel.rigid_motions(mesh.nodes)
    assert np.abs(K @ motions).max() < 1e-9 * np.abs(K.data).max()
    assert abs(K - K.T).max() < 1e-9 * np.abs(K.data).max()


def test_element_operator_matches_the_matrix(bar):
    mesh, stiffness, _, _ = bar
    held = np.zeros((len(mesh.nodes), 3), dtype=bool)
    held[:40] = True
    held[40:60, 2] = True
    K = voxel.assemble(mesh, stiffness)
    voxel._hold(K.data, K.indptr, K.indices, held)
    operator = voxel.ElementOperator(mesh, stiffness, held)
    x = np.random.default_rng(1).standard_normal(K.shape[0])
    assert np.allclose(operator @ x, K @ x, rtol=1e-12, atol=1e-9 * np.abs(K @ x).max())


def test_any_block_shape_matvec():
    A = sp.random(30, 36, density=0.2, random_state=2, format="csr").tobsr(blocksize=(3, 6))
    A.sort_indices()
    x = np.arange(36, dtype=float)
    y = np.empty(30)
    bsr_matvec(A.indptr, A.indices, A.data, x, y)
    assert np.allclose(y, A @ x)


def test_iterative_path_agrees_with_the_direct_one(bar, monkeypatch):
    mesh, stiffness, faces, conditions = bar
    direct = voxel.solve_voxels(mesh, stiffness, faces, conditions)
    assert direct.iterations == 0
    monkeypatch.setattr(voxel, "DIRECT_LIMIT", 0)
    timings: dict[str, float] = {}
    iterative = voxel.solve_voxels(mesh, stiffness, faces, conditions, timings=timings)
    assert 0 < iterative.iterations < 100
    scale = np.abs(direct.displacement).max()
    assert np.abs(iterative.displacement - direct.displacement).max() < 1e-6 * scale
    assert iterative.equilibrium_error < 1e-6
    assert {"assembly", "amg setup", "solve"} <= set(timings)


def test_benchmark_bar_bends_as_a_beam():
    result = run(3000)
    assert 2000 < result.cells < 4500
    # Slender (L/H = 10): beam theory within the shear and clamping effects.
    assert result.deflection / result.beam_theory == pytest.approx(1.07, abs=0.05)
    text = table([result])
    assert "tip/beam" in text.splitlines()[0]
