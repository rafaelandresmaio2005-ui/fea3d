"""Effective stiffness of an infill pattern as a function of its density.

The solid phase is the bead material. Inside an infill the beads run in every direction of
the layer plane (a gyroid line turns all the time), so the bead stiffness is averaged over
those directions (:func:`~fea3d.core.materials.elasticity.in_plane_average`): transversely
isotropic about Z. The void is empty.

The cell needs about :data:`VOXELS_PER_LINE` voxels across the printed line; the
resolution is the smallest of :data:`RESOLUTIONS` that gives that, so low densities (thin
lines) cost more. Checked on the gyroid (19 Nov 2026): at 10 % the in-plane modulus moves
0.0193 -> 0.0209 -> 0.0215 E_s from 64 to 80 to 96 voxels; at 40 % it is converged at 48.

``fea3d-rve --material pla --pattern gyroid --densities 10,20,30,40,50`` prints the table
and checks every result against the Voigt and Reuss bounds.
"""

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fea3d.core.homogenization.patterns import Pattern, get_pattern
from fea3d.core.homogenization.voxel_fe import (
    CellResult,
    bound_problems,
    homogenize,
    reuss_bound,
    voigt_bound,
)

RESOLUTIONS = (32, 48, 64, 80, 96)
VOXELS_PER_LINE = 4.0


@dataclass(frozen=True)
class InfillStiffness:
    pattern: str
    density: float  # solid fraction of the cell
    resolution: int
    stiffness: np.ndarray  # 6x6 effective stiffness, cell axes (x = infill direction, z up)
    solid_stiffness: np.ndarray
    line_voxels: float  # voxels across the printed line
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

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(Reuss, Voigt) bounds for this density."""
        phases = [None, self.solid_stiffness]
        fractions = self.cell.fractions
        return reuss_bound(fractions, phases), voigt_bound(fractions, phases)

    def bound_problems(self) -> list[str]:
        lower, upper = self.bounds()
        return bound_problems(self.stiffness, lower, upper)

    @property
    def warnings(self) -> list[str]:
        warnings = []
        if self.line_voxels < VOXELS_PER_LINE:
            warnings.append(
                f"only {self.line_voxels:.1f} voxels across the line: the stiffness is "
                "underestimated (use a higher resolution)"
            )
        if self.cell.free_groups:
            warnings.append(
                f"{self.cell.free_groups} groups of voxels are not attached to the rest"
            )
        return warnings


def choose_resolution(pattern: Pattern, density: float) -> int:
    """The smallest resolution with VOXELS_PER_LINE voxels across the line (or the largest)."""
    for n in RESOLUTIONS:
        if pattern.line_width(n, density) * n >= VOXELS_PER_LINE:
            return n
    return RESOLUTIONS[-1]


def effective_stiffness(
    pattern: Pattern | str,
    density: float,
    solid_stiffness: np.ndarray,
    resolution: int | None = None,
) -> InfillStiffness:
    """Homogenized stiffness of ``pattern`` at ``density`` (0-1) of a solid phase."""
    if isinstance(pattern, str):
        pattern = get_pattern(pattern)
    n = resolution or choose_resolution(pattern, density)
    phases = pattern.voxels(n, density)
    cell = homogenize(phases, [None, solid_stiffness])
    return InfillStiffness(
        pattern=pattern.name,
        density=cell.fractions[1],
        resolution=n,
        stiffness=cell.stiffness,
        solid_stiffness=np.asarray(solid_stiffness, dtype=float),
        line_voxels=pattern.line_width(n, density) * n,
        cell=cell,
    )


def power_law(densities: Sequence[float], ratios: Sequence[float]) -> tuple[float, float]:
    """(a, m) of the least-squares fit ratio = a * density**m (Gibson-Ashby form)."""
    m, log_a = np.polyfit(np.log(densities), np.log(ratios), 1)
    return float(math.exp(log_a)), float(m)


def format_table(results: Sequence[InfillStiffness]) -> str:
    solid = np.linalg.inv(results[0].solid_stiffness)
    e_solid = 1 / solid[0, 0]
    lines = [
        f"{results[0].pattern}: solid phase E = {e_solid:.0f} MPa in the layer plane, "
        f"{1 / solid[2, 2]:.0f} MPa along Z",
        "  density  cells   Ex      Ey      Ez     G23    G13    G12   (MPa)  Ex/Es   bounds",
    ]
    for r in results:
        ex, ey, ez = r.moduli
        g23, g13, g12 = r.shear_moduli
        check = "ok" if not r.bound_problems() else "OUT"
        lines.append(
            f"  {r.density:6.1%}  {r.resolution:4d}³ {ex:7.1f} {ey:7.1f} {ez:7.1f} "
            f"{g23:6.1f} {g13:6.1f} {g12:6.1f}         {ex / e_solid:6.4f}  {check}"
        )
        lines.extend(f"    warning: {w}" for w in r.warnings)
        lines.extend(f"    problem: {p}" for p in r.bound_problems())
    if len(results) >= 2:
        a, m = power_law([r.density for r in results], [r.moduli[0] / e_solid for r in results])
        lines.append(f"  fit: Ex/Es = {a:.3f} · density^{m:.2f}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from fea3d.core.materials.elasticity import in_plane_average, stiffness_matrix
    from fea3d.core.materials.library import MaterialError, load_library

    parser = argparse.ArgumentParser(
        prog="fea3d-rve",
        description="Effective stiffness of an infill pattern at several densities (RVE).",
    )
    parser.add_argument("--material", default="pla", help="material id in the library")
    parser.add_argument("--pattern", default="gyroid")
    parser.add_argument(
        "--densities", default="10,20,30,40,50", help="percentages, comma separated"
    )
    parser.add_argument("--resolution", type=int, help="voxels per cell side (default: automatic)")
    args = parser.parse_args(argv)
    try:
        densities = [float(d) / 100 for d in args.densities.split(",") if d.strip()]
        if not densities:
            raise ValueError("no densities given")
        pattern = get_pattern(args.pattern)
        material = load_library()[args.material]
        solid = in_plane_average(stiffness_matrix(material.elasticity))
        results = [effective_stiffness(pattern, d, solid, args.resolution) for d in densities]
    except (ValueError, KeyError, MaterialError) as error:
        message = error.args[0] if isinstance(error, KeyError) else error
        print(f"fea3d-rve: {message}", file=sys.stderr)
        return 1
    print(f"{material.name}")
    print(format_table(results))
    return 0 if all(not r.bound_problems() for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
