"""Orthotropic elasticity: stiffness, stability and rotation to global axes.

Conventions, used everywhere in FEA3D:

- **Local axes** 1-2-3: 1 along the bead, 2 across the bead in the layer plane, 3 along Z.
- **Voigt order** (11, 22, 33, 23, 13, 12), with engineering shear strains
  (gamma_23 = 2 eps_23), so that stress = C @ strain and the energy is stress @ strain / 2.
- **Poisson ratios** nu_ij = -eps_j / eps_i under stress along i, with
  nu_ji = nu_ij * E_j / E_i.
- **Rotations:** ``R`` has the local axes as columns, written in global coordinates
  (``R[:, 0]`` is direction 1). A local vector v becomes R @ v; a stress tensor becomes
  R @ sigma @ R.T. Any array of shape (..., 3, 3) works, one rotation per element.

Units are the internal ones (MPa); the functions do not depend on them.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fea3d.core.schemas.material import OrthotropicElasticity

#: Voigt index -> tensor indices.
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

# Tolerance for a rotation matrix: orthonormal and right-handed.
_ROTATION_TOLERANCE = 1e-6


class UnstableMaterialError(ValueError):
    """The elastic constants do not give a positive-definite stiffness."""


def compliance_matrix(el: OrthotropicElasticity) -> np.ndarray:
    """6x6 compliance S (strain = S @ stress) in the local axes."""
    s = np.zeros((6, 6))
    s[:3, :3] = [
        [1 / el.E1, -el.nu12 / el.E1, -el.nu13 / el.E1],
        [-el.nu12 / el.E1, 1 / el.E2, -el.nu23 / el.E2],
        [-el.nu13 / el.E1, -el.nu23 / el.E2, 1 / el.E3],
    ]
    s[3, 3] = 1 / el.G23
    s[4, 4] = 1 / el.G13
    s[5, 5] = 1 / el.G12
    return s


def stability_problems(el: OrthotropicElasticity) -> list[str]:
    """Why the constants are not physically admissible; empty when they are.

    The stiffness must be positive definite: every modulus positive,
    |nu_ij| < sqrt(E_i / E_j) for each pair, and
    1 - nu12 nu21 - nu23 nu32 - nu13 nu31 - 2 nu21 nu32 nu13 > 0.
    """
    problems = []
    moduli = {"E1": el.E1, "E2": el.E2, "E3": el.E3, "G12": el.G12, "G13": el.G13, "G23": el.G23}
    problems += [
        f"{name} = {value:g} MPa is not positive" for name, value in moduli.items() if value <= 0
    ]
    if problems:
        return problems
    pairs = [("nu12", el.nu12, el.E1, el.E2), ("nu13", el.nu13, el.E1, el.E3)]
    pairs.append(("nu23", el.nu23, el.E2, el.E3))
    for name, nu, ei, ej in pairs:
        limit = np.sqrt(ei / ej)
        if abs(nu) >= limit:
            problems.append(f"|{name}| = {abs(nu):g} must be below sqrt(Ei/Ej) = {limit:.4g}")
    nu21 = el.nu12 * el.E2 / el.E1
    nu31 = el.nu13 * el.E3 / el.E1
    nu32 = el.nu23 * el.E3 / el.E2
    delta = 1 - el.nu12 * nu21 - el.nu23 * nu32 - el.nu13 * nu31 - 2 * nu21 * nu32 * el.nu13
    if delta <= 0:
        problems.append(
            f"1 - nu12 nu21 - nu23 nu32 - nu13 nu31 - 2 nu21 nu32 nu13 = {delta:.4g} "
            "must be positive (the Poisson ratios are too large together)"
        )
    if not problems and np.linalg.eigvalsh(compliance_matrix(el)).min() <= 0:
        problems.append("the compliance matrix is not positive definite")
    return problems


def check_stability(el: OrthotropicElasticity) -> None:
    """Raise :class:`UnstableMaterialError` if the constants are not admissible."""
    if problems := stability_problems(el):
        raise UnstableMaterialError("; ".join(problems))


def stiffness_matrix(el: OrthotropicElasticity) -> np.ndarray:
    """6x6 stiffness C (stress = C @ strain) in the local axes; checks stability first."""
    check_stability(el)
    c = np.linalg.inv(compliance_matrix(el))
    return (c + c.T) / 2


def isotropic(E: float, nu: float) -> OrthotropicElasticity:
    """Isotropic material as the nine orthotropic constants (G = E / 2(1 + nu))."""
    if not -1 < nu < 0.5:
        raise UnstableMaterialError(f"an isotropic Poisson ratio must be in (-1, 0.5), got {nu}")
    G = E / (2 * (1 + nu))
    return OrthotropicElasticity(E1=E, E2=E, E3=E, G12=G, G13=G, G23=G, nu12=nu, nu13=nu, nu23=nu)


def transversely_isotropic(
    E_axial: float, E_transverse: float, nu_axial: float, nu_transverse: float, G_axial: float
) -> OrthotropicElasticity:
    """Transversely isotropic material whose special axis is 1 (the 2-3 plane is isotropic).

    ``nu_axial`` is nu12 = nu13, ``G_axial`` is G12 = G13 and G23 follows from the
    isotropy of the 2-3 plane: E_transverse / 2(1 + nu_transverse).
    """
    return OrthotropicElasticity(
        E1=E_axial,
        E2=E_transverse,
        E3=E_transverse,
        G12=G_axial,
        G13=G_axial,
        G23=E_transverse / (2 * (1 + nu_transverse)),
        nu12=nu_axial,
        nu13=nu_axial,
        nu23=nu_transverse,
    )


def check_rotation(R: np.ndarray) -> np.ndarray:
    """``R`` as a float array of shape (..., 3, 3), checked to be proper rotations."""
    R = np.asarray(R, dtype=float)
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"a rotation must be 3 x 3, got shape {R.shape}")
    identity = np.einsum("...ki,...kj->...ij", R, R)
    if not np.allclose(identity, np.eye(3), atol=_ROTATION_TOLERANCE):
        raise ValueError("the local axes must be orthonormal (R.T @ R = I)")
    if np.any(np.linalg.det(R) < 0):
        raise ValueError("the local axes must be right-handed (det R = +1)")
    return R


def bond_matrix(R: np.ndarray) -> np.ndarray:
    """(..., 6, 6) matrix M with stress_global = M @ stress_local (Voigt, see above).

    Strains (engineering shear) transform with inv(M).T, and the stiffness with
    M @ C @ M.T.
    """
    R = check_rotation(R)
    M = np.empty((*R.shape[:-2], 6, 6))
    for row, (i, j) in enumerate(VOIGT):
        for col, (k, m) in enumerate(VOIGT):
            value = R[..., i, k] * R[..., j, m]
            if k != m:
                value = value + R[..., i, m] * R[..., j, k]
            M[..., row, col] = value
    return M


def rotate_stiffness(C: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Stiffness in global axes, C_global = M C M^T, for one or many rotations ``R``."""
    M = bond_matrix(R)
    return M @ np.asarray(C, dtype=float) @ np.swapaxes(M, -1, -2)


def stress_to_global(stress: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Voigt stresses (..., 6) from local to global axes."""
    return np.einsum("...ij,...j->...i", bond_matrix(R), stress)


def stress_to_local(stress: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Voigt stresses (..., 6) from global to local axes (the inverse rotation is R.T)."""
    return np.einsum("...ij,...j->...i", bond_matrix(np.swapaxes(R, -1, -2)), stress)


def strain_to_local(strain: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Voigt strains (..., 6, engineering shear) from global to local axes: M^T @ strain."""
    return np.einsum("...ji,...j->...i", bond_matrix(R), strain)


@dataclass(frozen=True)
class DirectionalModuli:
    """Young's modulus along each global axis and shear moduli in the global planes."""

    E: tuple[float, float, float]
    G: tuple[float, float, float]  # G23, G13, G12


def global_moduli(C_global: np.ndarray) -> DirectionalModuli:
    """Apparent moduli along the global axes, from a (global) stiffness matrix."""
    S = np.linalg.inv(C_global)
    return DirectionalModuli(
        E=tuple(float(1 / S[i, i]) for i in range(3)),
        G=tuple(float(1 / S[i, i]) for i in range(3, 6)),
    )


def rotation_about_z(degrees: float | np.ndarray) -> np.ndarray:
    """Rotation(s) by ``degrees`` about +Z, as (..., 3, 3)."""
    angle = np.radians(np.asarray(degrees, dtype=float))
    c, s = np.cos(angle), np.sin(angle)
    R = np.zeros((*angle.shape, 3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1] = c, -s, s, c
    R[..., 2, 2] = 1
    return R


def in_plane_average(C: np.ndarray, angles: Sequence[float] | None = None) -> np.ndarray:
    """Average of C turned about Z (Voigt average over the bead directions).

    With no ``angles``, every direction in the layer plane counts the same: the result is
    transversely isotropic about Z (12 equally spaced angles average the 4th-order terms
    exactly). ``angles=(0, 90)`` gives a cross-ply stack of equal layers.
    """
    if angles is None:
        angles = np.arange(12) * 15.0
    rotated = rotate_stiffness(C, rotation_about_z(np.asarray(angles, dtype=float)))
    return rotated.mean(axis=0)
