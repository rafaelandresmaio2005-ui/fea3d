"""Periodic voxel homogenization against exact solutions and the Voigt/Reuss bounds."""

import numpy as np
import pytest

from fea3d.core.homogenization.voxel_fe import (
    B_BAR,
    bound_problems,
    element_stiffness,
    homogenize,
    reuss_bound,
    voigt_bound,
)
from fea3d.core.materials.elasticity import isotropic, stiffness_matrix

STIFF = stiffness_matrix(isotropic(3000, 0.3))
SOFT = stiffness_matrix(isotropic(300, 0.35))
ORTHO = np.linalg.inv(
    np.linalg.inv(stiffness_matrix(isotropic(1000, 0.3))) + np.diag([0, 2e-4, 5e-4, 0, 0, 1e-3])
)


def backus(stiffness, fractions, normal: int = 2) -> np.ndarray:
    """Exact stiffness of a laminate with layers normal to axis ``normal`` (Backus)."""
    out_of_plane = {0: [0, 4, 5], 1: [1, 3, 5], 2: [2, 3, 4]}[normal]
    N = out_of_plane
    T = [i for i in range(6) if i not in N]

    def nn_inverse(C):
        return np.linalg.inv(C[np.ix_(N, N)])

    pairs = list(zip(stiffness, fractions, strict=True))
    C_nn = np.linalg.inv(sum(f * nn_inverse(C) for C, f in pairs))
    C_tn = sum(f * C[np.ix_(T, N)] @ nn_inverse(C) for C, f in pairs) @ C_nn
    C_tt = (
        sum(
            f * (C[np.ix_(T, T)] - C[np.ix_(T, N)] @ nn_inverse(C) @ C[np.ix_(N, T)])
            for C, f in pairs
        )
        + C_tn @ np.linalg.inv(C_nn) @ C_tn.T
    )
    out = np.zeros((6, 6))
    out[np.ix_(N, N)], out[np.ix_(T, N)], out[np.ix_(N, T)], out[np.ix_(T, T)] = (
        C_nn,
        C_tn,
        C_tn.T,
        C_tt,
    )
    return out


def test_element_stiffness():
    k = element_stiffness(STIFF)
    np.testing.assert_allclose(k, k.T, atol=1e-9)
    eigenvalues = np.linalg.eigvalsh(k)
    assert (np.abs(eigenvalues) < 1e-8 * eigenvalues.max()).sum() == 6  # rigid motions
    translation = np.tile([1.0, 0, 0], 8)
    np.testing.assert_allclose(k @ translation, 0, atol=1e-9)
    # The integral of B gives the constant strain of a linear field exactly.
    corners = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    )
    u = (corners @ np.array([[0.1, 0, 0], [0, -0.2, 0], [0.3, 0, 0.05]]).T).ravel()
    np.testing.assert_allclose(B_BAR @ u, [0.1, -0.2, 0.05, 0, 0.3, 0], atol=1e-12)


def test_solid_cell_gives_the_material():
    result = homogenize(np.ones((6, 6, 6), dtype=int), [None, ORTHO])
    np.testing.assert_allclose(result.stiffness, ORTHO, rtol=1e-9, atol=1e-9)
    assert result.fractions == (0.0, 1.0)


@pytest.mark.parametrize("normal", [0, 1, 2])
def test_laminate_matches_backus(normal):
    phases = np.zeros((10, 10, 10), dtype=int)
    index = [slice(None)] * 3
    index[normal] = slice(0, 3)
    phases[tuple(index)] = 1
    result = homogenize(phases, [SOFT, ORTHO])
    expected = backus([SOFT, ORTHO], [0.7, 0.3], normal)
    np.testing.assert_allclose(result.stiffness, expected, rtol=1e-7, atol=1e-6)


def test_random_composite_lies_between_the_bounds():
    rng = np.random.default_rng(3)
    phases = (rng.random((12, 12, 12)) < 0.4).astype(int)
    stiffness = [SOFT, STIFF]
    result = homogenize(phases, stiffness)
    lower = reuss_bound(result.fractions, stiffness)
    upper = voigt_bound(result.fractions, stiffness)
    assert bound_problems(result.stiffness, lower, upper) == []
    # And strictly inside: the microstructure matters.
    assert np.linalg.eigvalsh(upper - result.stiffness).max() > 1
    assert np.linalg.eigvalsh(result.stiffness - lower).max() > 1
    np.testing.assert_allclose(result.stiffness, result.stiffness.T)


def test_bounds():
    fractions = (0.25, 0.75)
    np.testing.assert_allclose(voigt_bound(fractions, [SOFT, STIFF]), 0.25 * SOFT + 0.75 * STIFF)
    reuss = np.linalg.inv(0.25 * np.linalg.inv(SOFT) + 0.75 * np.linalg.inv(STIFF))
    np.testing.assert_allclose(reuss_bound(fractions, [SOFT, STIFF]), reuss)
    assert not reuss_bound(fractions, [None, STIFF]).any()  # void: no lower bound
    np.testing.assert_allclose(voigt_bound(fractions, [None, STIFF]), 0.75 * STIFF)
    too_stiff = 1.1 * voigt_bound(fractions, [SOFT, STIFF])
    lower, upper = reuss_bound(fractions, [SOFT, STIFF]), voigt_bound(fractions, [SOFT, STIFF])
    assert bound_problems(too_stiff, lower, upper) == [
        "C_eff is stiffer than the Voigt bound in some direction"
    ]
    assert bound_problems(0.5 * lower, lower, upper) == [
        "C_eff is softer than the Reuss bound in some direction"
    ]


@pytest.mark.parametrize("shape", [(10, 4, 6), (3, 9, 2)])
def test_rectangular_cells(shape):
    phases = np.zeros(shape, dtype=int)
    phases[:, :, : shape[2] // 2] = 1
    result = homogenize(phases, [SOFT, ORTHO])
    expected = backus([SOFT, ORTHO], [1 - result.fractions[1], result.fractions[1]], 2)
    np.testing.assert_allclose(result.stiffness, expected, rtol=1e-7, atol=1e-6)


def test_cubic_inclusion_has_cubic_symmetry():
    phases = np.zeros((10, 10, 10), dtype=int)
    phases[3:7, 3:7, 3:7] = 1
    C = homogenize(phases, [SOFT, STIFF]).stiffness
    assert C[0, 0] == pytest.approx(C[1, 1], rel=1e-6)
    assert C[0, 0] == pytest.approx(C[2, 2], rel=1e-6)
    assert C[3, 3] == pytest.approx(C[5, 5], rel=1e-6)


def test_loose_voxels_do_not_matter():
    slab = np.zeros((8, 8, 8), dtype=int)
    slab[:, :, :2] = 1
    loose = slab.copy()
    loose[4, 4, 5] = 1  # one voxel floating in the void
    plain = homogenize(slab, [None, STIFF])
    with_loose = homogenize(loose, [None, STIFF])
    assert with_loose.free_groups == 1
    assert plain.free_groups == 0
    # The loose voxel only adds its own (unloaded) volume.
    np.testing.assert_allclose(with_loose.stiffness[0, 0], plain.stiffness[0, 0], rtol=1e-6)
    # In-plane slab of 1/4 of the height: E / (1 - nu^2) of the layer.
    assert plain.stiffness[0, 0] == pytest.approx(0.25 * 3000 / (1 - 0.3**2), rel=1e-6)


def test_void_cell_and_bad_input():
    assert not homogenize(np.zeros((4, 4, 4), dtype=int), [None, STIFF]).stiffness.any()
    with pytest.raises(ValueError, match="3D grid"):
        homogenize(np.ones((4, 4), dtype=int), [None, STIFF])
    with pytest.raises(ValueError, match="every phase"):
        homogenize(np.full((4, 4, 4), 2), [None, STIFF])
