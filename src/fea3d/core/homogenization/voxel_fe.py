"""Periodic homogenization of a voxel cell with finite elements.

The cell is an nx x ny x nz grid of unit cube voxels, each of one phase. A phase has a 6x6
stiffness (Voigt order and engineering shear as in :mod:`fea3d.core.materials.elasticity`)
or None for void. For each of the six unit macro strains E, the displacement is
u = E x + w with w periodic, and w solves the cell problem

    integral over the cell of B^T C (E + B w) = 0,

on trilinear hexahedra (8 nodes, 2 x 2 x 2 Gauss points). The effective stiffness is the
average stress, C_eff = (1/|Y|) integral of C (I + B chi):

    C_eff[:, j] = (1/V) sum over voxels of C (v E_j + Bbar w_e),  Bbar = integral of B.

The cell problem is solved by conjugate gradients with smoothed-aggregation AMG (pyamg),
with the three translations as near-null space. Each group of voxels connected to the
rest only through void moves freely: one of its nodes is held, which removes the
translation and leaves the answer unchanged. Results do not depend on the size of the
cell, only on its shape, so voxels have unit size.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyamg
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

# Corner offsets of a voxel, in the usual hexahedron order.
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)

#: Relative tolerance of the conjugate-gradient solves.
SOLVER_TOLERANCE = 1e-8


def _strain_matrix(xi: np.ndarray) -> np.ndarray:
    """6 x 24 strain-displacement matrix of a unit cube at local point xi in [-1, 1]^3."""
    signs = 2 * _CORNERS - 1
    grads = np.empty((3, 8))
    for d in range(3):
        others = [e for e in range(3) if e != d]
        shape = np.prod([1 + signs[:, e] * xi[e] for e in others], axis=0)
        # x = (xi + 1) / 2 on a unit cube, so d/dx = 2 d/dxi.
        grads[d] = 2 * signs[:, d] * shape / 8
    B = np.zeros((6, 24))
    for a in range(8):
        dx, dy, dz = grads[:, a]
        B[:, 3 * a : 3 * a + 3] = [
            [dx, 0, 0],
            [0, dy, 0],
            [0, 0, dz],
            [0, dz, dy],
            [dz, 0, dx],
            [dy, dx, 0],
        ]
    return B


_GAUSS = [np.array([a, b, c]) / np.sqrt(3) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
_B_GAUSS = [_strain_matrix(xi) for xi in _GAUSS]
#: Integral of B over a unit voxel (each Gauss point weighs 1/8 of its volume).
B_BAR = sum(_B_GAUSS) / 8


def element_stiffness(C: np.ndarray) -> np.ndarray:
    """24 x 24 stiffness of a unit voxel of stiffness C."""
    return sum(B.T @ C @ B for B in _B_GAUSS) / 8


@dataclass(frozen=True)
class CellResult:
    stiffness: np.ndarray  # 6 x 6 effective stiffness
    fractions: tuple[float, ...]  # volume fraction of each phase
    dofs: int
    iterations: tuple[int, ...]  # CG iterations of the six load cases
    free_groups: int  # groups of voxels connected to the rest only through void


def homogenize(phases: np.ndarray, stiffness: Sequence[np.ndarray | None]) -> CellResult:
    """Effective stiffness of a periodic voxel cell.

    ``phases`` is an (nx, ny, nz) integer array; ``stiffness[p]`` is the 6x6 stiffness of
    phase p, or None for void.
    """
    phases = np.asarray(phases)
    if phases.ndim != 3 or min(phases.shape) < 1:
        raise ValueError(f"the cell must be a 3D grid of voxels, got shape {phases.shape}")
    if phases.min() < 0 or phases.max() >= len(stiffness):
        raise ValueError("every phase needs a stiffness (or None for void)")
    shape = np.array(phases.shape)
    n_voxels = int(shape.prod())
    flat = phases.ravel()
    fractions = tuple(float(np.mean(flat == p)) for p in range(len(stiffness)))
    solid = np.flatnonzero(np.isin(flat, [p for p, C in enumerate(stiffness) if C is not None]))
    if len(solid) == 0:
        return CellResult(np.zeros((6, 6)), fractions, 0, (), 0)
    # Nodes of the solid voxels only, renumbered 0..m-1: void costs no memory.
    index = np.column_stack(np.unravel_index(solid, phases.shape, order="C"))
    corners = (index[:, None, :] + _CORNERS[None]) % shape  # periodic: n wraps to 0
    grid_nodes = np.ravel_multi_index(tuple(corners.reshape(-1, 3).T), phases.shape)
    used, nodes = np.unique(grid_nodes, return_inverse=True)
    nodes = nodes.reshape(-1, 8)
    n_nodes = len(used)
    solid_phase = flat[solid]

    rows, cols, values = [], [], []
    loads = np.zeros((3 * n_nodes, 6))
    direct = np.zeros((6, 6))  # sum of v C E over voxels: the part without w
    groups = []
    for phase, C in enumerate(stiffness):
        members = np.flatnonzero(solid_phase == phase)
        if C is None or len(members) == 0:
            continue
        C = np.asarray(C, dtype=float)
        dofs = (3 * nodes[members][:, :, None] + np.arange(3)).reshape(-1, 24)
        k = element_stiffness(C)
        rows.append(np.repeat(dofs, 24, axis=1).ravel())
        cols.append(np.tile(dofs, (1, 24)).ravel())
        values.append(np.tile(k.ravel(), len(members)))
        np.add.at(loads, dofs.ravel(), np.tile(-(B_BAR.T @ C), (len(members), 1)))
        direct += C * len(members)
        groups.append((C, dofs))
    size = 3 * n_nodes
    K = sp.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size)
    )
    # Hold one node of each connected group of voxels (its translation is free).
    _, labels = connected_components(K[::3, ::3], directed=False)
    held_nodes = np.unique(labels, return_index=True)[1]
    held = (3 * held_nodes[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(size), held)
    K_free = K[free][:, free]
    near_null = np.zeros((len(free), 3))
    near_null[np.arange(len(free)), free % 3] = 1
    solver = pyamg.smoothed_aggregation_solver(
        K_free, B=near_null, symmetry="symmetric", strength=("symmetric", {"theta": 0.0})
    )
    w = np.zeros((size, 6))
    iterations = []
    for j in range(6):
        residuals: list[float] = []
        w[free, j] = solver.solve(
            loads[free, j], tol=SOLVER_TOLERANCE, accel="cg", maxiter=2000, residuals=residuals
        )
        iterations.append(len(residuals))
    stress = direct.copy()
    for C, dofs in groups:
        stress += C @ B_BAR @ w[dofs].sum(axis=0)
    C_eff = stress / n_voxels
    return CellResult(
        (C_eff + C_eff.T) / 2, fractions, len(free), tuple(iterations), len(held_nodes) - 1
    )


def voigt_bound(fractions: Sequence[float], stiffness: Sequence[np.ndarray | None]) -> np.ndarray:
    """Upper bound: the volume average of the stiffnesses (void counts as zero)."""
    return sum(
        f * np.asarray(C) for f, C in zip(fractions, stiffness, strict=True) if C is not None
    )


def reuss_bound(fractions: Sequence[float], stiffness: Sequence[np.ndarray | None]) -> np.ndarray:
    """Lower bound: the inverse of the volume-averaged compliance (zero with any void)."""
    if any(C is None and f > 0 for f, C in zip(fractions, stiffness, strict=True)):
        return np.zeros((6, 6))
    compliance = sum(
        f * np.linalg.inv(C) for f, C in zip(fractions, stiffness, strict=True) if f > 0
    )
    return np.linalg.inv(compliance)


def bound_problems(C_eff: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> list[str]:
    """Why C_eff is not between the bounds (in the sense of positive semi-definite
    differences); empty when it is."""
    scale = np.abs(upper).max()
    tolerance = 1e-6 * scale
    problems = []
    if np.linalg.eigvalsh(upper - C_eff).min() < -tolerance:
        problems.append("C_eff is stiffer than the Voigt bound in some direction")
    if np.linalg.eigvalsh(C_eff - lower).min() < -tolerance:
        problems.append("C_eff is softer than the Reuss bound in some direction")
    return problems
