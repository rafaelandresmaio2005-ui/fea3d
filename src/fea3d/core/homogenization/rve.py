"""Effective stiffness of an infill pattern at one density.

The solid is the bead material, ``bead_stiffness`` in its local axes (1 along the bead,
3 up; see :mod:`fea3d.core.materials.elasticity`). In each family of lines of the pattern
the bead runs one way, so the bead stiffness is turned to that direction; in the gyroid
the line turns all the time, so the bead stiffness is averaged over every direction of
the layer plane. The void is empty. The result is in the pattern axes: x along the
slicer's infill direction, z up.

The cell needs about :data:`VOXELS_PER_LINE` voxels across the printed line. Checked on
the gyroid (19 Nov 2026): at 10 % the in-plane modulus moves 0.0193 -> 0.0209 -> 0.0215
E_s from 64 to 80 to 96 voxels per side; at 40 % it is converged at 48.
"""

from dataclasses import dataclass

import numpy as np

from fea3d.core.homogenization.patterns import Pattern, PatternCell, get_pattern
from fea3d.core.homogenization.voxel_fe import (
    CellResult,
    bound_problems,
    homogenize,
    reuss_bound,
    voigt_bound,
)
from fea3d.core.materials.elasticity import in_plane_average, rotate_stiffness

VOXELS_PER_LINE = 4.0


def family_stiffness(bead_stiffness: np.ndarray, cell: PatternCell) -> list[np.ndarray | None]:
    """Stiffness of each phase of ``cell`` in cell axes: [None (void), family 1, ...]."""
    up = cell.up
    phases: list[np.ndarray | None] = [None]
    for direction in cell.directions:
        if np.isnan(direction).any():
            # Averaged over the layer plane (about the vertical), then into cell axes.
            phases.append(rotate_stiffness(in_plane_average(bead_stiffness), cell.frame.T))
            continue
        axis_1 = direction / np.linalg.norm(direction)
        axes = np.column_stack([axis_1, np.cross(up, axis_1), up])
        phases.append(rotate_stiffness(bead_stiffness, axes))
    return phases


@dataclass(frozen=True)
class InfillStiffness:
    pattern: str
    density: float  # real solid fraction of the cell
    stiffness: np.ndarray  # 6x6 effective stiffness, pattern axes
    lower: np.ndarray  # Reuss bound, pattern axes
    upper: np.ndarray  # Voigt bound, pattern axes
    shape: tuple[int, int, int]
    line_voxels: float
    cell: CellResult

    @property
    def compliance(self) -> np.ndarray:
        return np.linalg.inv(self.stiffness)

    @property
    def moduli(self) -> tuple[float, float, float]:
        """Young's moduli along x, y, z (MPa)."""
        S = self.compliance
        return (1 / S[0, 0], 1 / S[1, 1], 1 / S[2, 2])

    @property
    def shear_moduli(self) -> tuple[float, float, float]:
        """G23, G13, G12 (MPa)."""
        S = self.compliance
        return (1 / S[3, 3], 1 / S[4, 4], 1 / S[5, 5])

    def bound_problems(self) -> list[str]:
        return bound_problems(self.stiffness, self.lower, self.upper)

    @property
    def warnings(self) -> list[str]:
        warnings = []
        if self.line_voxels < VOXELS_PER_LINE - 0.5:
            warnings.append(
                f"only {self.line_voxels:.1f} voxels across the line: the stiffness is "
                "underestimated"
            )
        if self.cell.free_groups:
            warnings.append(
                f"{self.cell.free_groups} groups of voxels are not attached to the rest"
            )
        return warnings


def effective_stiffness(
    pattern: Pattern | str,
    density: float,
    bead_stiffness: np.ndarray,
    voxels_per_line: float = VOXELS_PER_LINE,
) -> InfillStiffness:
    """Homogenized stiffness of ``pattern`` near ``density`` (0-1) of the bead material."""
    if isinstance(pattern, str):
        pattern = get_pattern(pattern)
    cell = pattern.cell(density, voxels_per_line)
    phases = family_stiffness(np.asarray(bead_stiffness, dtype=float), cell)
    result = homogenize(cell.phases, phases)

    def to_pattern(C: np.ndarray) -> np.ndarray:
        return rotate_stiffness(C, cell.frame)

    return InfillStiffness(
        pattern=pattern.name,
        density=cell.density,
        stiffness=to_pattern(result.stiffness),
        lower=to_pattern(reuss_bound(result.fractions, phases)),
        upper=to_pattern(voigt_bound(result.fractions, phases)),
        shape=tuple(int(s) for s in cell.phases.shape),
        line_voxels=cell.line_voxels,
        cell=result,
    )
