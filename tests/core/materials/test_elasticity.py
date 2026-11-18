"""Orthotropic stiffness, stability and rotation, against isotropic and transversely
isotropic materials and against direct tensor rotation."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fea3d.core.materials.elasticity import (
    VOIGT,
    UnstableMaterialError,
    bond_matrix,
    check_rotation,
    check_stability,
    compliance_matrix,
    global_moduli,
    isotropic,
    rotate_stiffness,
    stability_problems,
    stiffness_matrix,
    strain_to_local,
    stress_to_global,
    stress_to_local,
    transversely_isotropic,
)
from fea3d.core.schemas import OrthotropicElasticity

PLA = OrthotropicElasticity(
    E1=3200, E2=2900, E3=2600, G12=1100, G13=1000, G23=950, nu12=0.33, nu13=0.32, nu23=0.35
)
RANDOM_ROTATIONS = Rotation.random(20, random_state=7).as_matrix()


def rotation_about(axis: int, degrees: float) -> np.ndarray:
    vector = np.zeros(3)
    vector[axis] = np.radians(degrees)
    return Rotation.from_rotvec(vector).as_matrix()


def to_voigt(tensor: np.ndarray, engineering: bool = False) -> np.ndarray:
    factor = 2.0 if engineering else 1.0
    return np.array([tensor[i, j] * (factor if i != j else 1) for i, j in VOIGT])


def from_voigt(vector: np.ndarray, engineering: bool = False) -> np.ndarray:
    tensor = np.zeros((3, 3))
    for value, (i, j) in zip(vector, VOIGT, strict=True):
        if i != j and engineering:
            value = value / 2
        tensor[i, j] = tensor[j, i] = value
    return tensor


def random_symmetric(seed: int) -> np.ndarray:
    a = np.random.default_rng(seed).normal(size=(3, 3))
    return a + a.T


# Stiffness


def test_isotropic_stiffness_matches_lame():
    E, nu = 2000.0, 0.3
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    expected = np.zeros((6, 6))
    expected[:3, :3] = lam
    expected[np.diag_indices(3)] += 2 * mu
    expected[3:, 3:] = mu * np.eye(3)
    np.testing.assert_allclose(stiffness_matrix(isotropic(E, nu)), expected, atol=1e-9)


def test_stiffness_is_the_inverse_of_the_compliance():
    C = stiffness_matrix(PLA)
    np.testing.assert_allclose(C, C.T, rtol=1e-12)
    np.testing.assert_allclose(C @ compliance_matrix(PLA), np.eye(6), atol=1e-12)


def test_uniaxial_stress_gives_the_engineering_constants():
    # Stress 100 MPa along 1: eps1 = 100/E1, eps2 = -nu12 eps1, eps3 = -nu13 eps1.
    strain = compliance_matrix(PLA) @ [100, 0, 0, 0, 0, 0]
    assert strain[0] == pytest.approx(100 / 3200)
    assert -strain[1] / strain[0] == pytest.approx(0.33)
    assert -strain[2] / strain[0] == pytest.approx(0.32)
    # Along 2: nu21 = nu12 E2 / E1 (reciprocity).
    strain = compliance_matrix(PLA) @ [0, 100, 0, 0, 0, 0]
    assert -strain[0] / strain[1] == pytest.approx(0.33 * 2900 / 3200)


def test_transversely_isotropic_stiffness_has_an_isotropic_plane():
    el = transversely_isotropic(
        E_axial=3200, E_transverse=2600, nu_axial=0.33, nu_transverse=0.36, G_axial=1050
    )
    assert el.G23 == pytest.approx(2600 / (2 * 1.36))
    C = stiffness_matrix(el)
    assert C[1, 1] == pytest.approx(C[2, 2])
    assert C[0, 1] == pytest.approx(C[0, 2])
    assert C[4, 4] == pytest.approx(C[5, 5])
    # Isotropy of the 2-3 plane: C44 = (C22 - C23) / 2.
    assert C[3, 3] == pytest.approx((C[1, 1] - C[1, 2]) / 2)


def test_global_moduli_of_local_stiffness():
    moduli = global_moduli(stiffness_matrix(PLA))
    assert moduli.E == pytest.approx((3200, 2900, 2600))
    assert moduli.G == pytest.approx((950, 1000, 1100))


# Stability


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.49, -0.5, -0.99])
def test_admissible_isotropic_poisson_ratios(nu):
    assert stability_problems(isotropic(1000, nu)) == []


@pytest.mark.parametrize("nu", [0.5, 0.6, -1.0])
def test_inadmissible_isotropic_poisson_ratios(nu):
    with pytest.raises(UnstableMaterialError):
        stiffness_matrix(isotropic(1000, nu))


def test_poisson_ratio_too_large_for_the_moduli():
    el = PLA.model_copy(update={"E1": 1000, "E2": 100, "nu12": 3.5})
    problems = stability_problems(el)
    assert problems[0].startswith("|nu12| = 3.5 must be below sqrt(Ei/Ej) = 3.162")


def test_poisson_ratios_too_large_together():
    # Each pair is fine (|nu| < 1), the three together are not.
    el = isotropic(1000, 0.3).model_copy(update={"nu12": 0.6, "nu13": 0.6, "nu23": 0.6})
    problems = stability_problems(el)
    assert len(problems) == 1
    assert "too large together" in problems[0]
    with pytest.raises(UnstableMaterialError, match="too large together"):
        check_stability(el)


# Rotation


@pytest.mark.parametrize("R", RANDOM_ROTATIONS[:5])
def test_bond_matrix_rotates_like_the_stress_tensor(R):
    sigma = random_symmetric(1)
    rotated = R @ sigma @ R.T
    np.testing.assert_allclose(bond_matrix(R) @ to_voigt(sigma), to_voigt(rotated), atol=1e-12)
    np.testing.assert_allclose(stress_to_global(to_voigt(sigma), R), to_voigt(rotated), atol=1e-12)
    np.testing.assert_allclose(stress_to_local(to_voigt(rotated), R), to_voigt(sigma), atol=1e-12)


@pytest.mark.parametrize("R", RANDOM_ROTATIONS[:5])
def test_strains_rotate_with_engineering_shear(R):
    eps_local = random_symmetric(2) / 1000
    eps_global = R @ eps_local @ R.T
    local = strain_to_local(to_voigt(eps_global, engineering=True), R)
    np.testing.assert_allclose(from_voigt(local, engineering=True), eps_local, atol=1e-15)


@pytest.mark.parametrize("R", RANDOM_ROTATIONS[:5])
def test_rotated_stiffness_gives_the_rotated_stress(R):
    # sigma_global from C_global @ eps_global equals R sigma_local R^T.
    C = stiffness_matrix(PLA)
    eps_local = random_symmetric(3) / 1000
    sigma_local = from_voigt(C @ to_voigt(eps_local, engineering=True))
    eps_global = to_voigt(R @ eps_local @ R.T, engineering=True)
    sigma_global = from_voigt(rotate_stiffness(C, R) @ eps_global)
    np.testing.assert_allclose(sigma_global, R @ sigma_local @ R.T, atol=1e-9)
    # Same elastic energy in both frames.
    energy_local = to_voigt(sigma_local) @ to_voigt(eps_local, engineering=True)
    assert to_voigt(sigma_global) @ eps_global == pytest.approx(energy_local)


def test_isotropic_stiffness_does_not_change_with_rotation():
    C = stiffness_matrix(isotropic(2000, 0.3))
    np.testing.assert_allclose(
        rotate_stiffness(C, RANDOM_ROTATIONS), np.broadcast_to(C, (20, 6, 6)), atol=1e-9
    )


@pytest.mark.parametrize("degrees", [17, 45, 90, 133])
def test_transversely_isotropic_stiffness_turns_only_off_its_axis(degrees):
    C = stiffness_matrix(transversely_isotropic(3200, 2600, 0.33, 0.36, 1050))
    np.testing.assert_allclose(rotate_stiffness(C, rotation_about(0, degrees)), C, atol=1e-9)
    assert not np.allclose(rotate_stiffness(C, rotation_about(2, degrees)), C, atol=1e-3)


@pytest.mark.parametrize("degrees", [0, 15, 30, 45, 60, 90])
def test_off_axis_modulus_in_the_layer_plane(degrees):
    # Classical laminate formula for a bead at an angle theta to the global x axis.
    theta = np.radians(degrees)
    c, s = np.cos(theta), np.sin(theta)
    expected = 1 / (c**4 / 3200 + (1 / 1100 - 2 * 0.33 / 3200) * s**2 * c**2 + s**4 / 2900)
    C_global = rotate_stiffness(stiffness_matrix(PLA), rotation_about(2, degrees))
    assert global_moduli(C_global).E[0] == pytest.approx(expected)
    assert global_moduli(C_global).E[2] == pytest.approx(2600)


def test_quarter_turn_swaps_the_axes():
    moduli = global_moduli(rotate_stiffness(stiffness_matrix(PLA), rotation_about(2, 90)))
    assert moduli.E == pytest.approx((2900, 3200, 2600))
    assert moduli.G == pytest.approx((1000, 950, 1100))  # G23 <-> G13


def test_one_rotation_per_element():
    C = stiffness_matrix(PLA)
    many = rotate_stiffness(C, RANDOM_ROTATIONS)
    assert many.shape == (20, 6, 6)
    for R, C_global in zip(RANDOM_ROTATIONS, many, strict=True):
        np.testing.assert_allclose(C_global, rotate_stiffness(C, R), atol=1e-9)
        np.testing.assert_allclose(C_global, C_global.T, atol=1e-9)
        assert np.linalg.eigvalsh(C_global).min() > 0


def test_rotations_are_checked():
    with pytest.raises(ValueError, match="3 x 3"):
        check_rotation(np.eye(2))
    with pytest.raises(ValueError, match="orthonormal"):
        check_rotation(np.diag([1.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match="right-handed"):
        check_rotation(np.diag([1.0, 1.0, -1.0]))
    assert check_rotation(RANDOM_ROTATIONS).shape == (20, 3, 3)
