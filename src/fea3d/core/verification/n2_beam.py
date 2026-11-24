"""N2 against N1 on a simple part (pedido 24's criterion).

A solid bar is "printed" with the G-code of a slicer's solid infill: lines 0.5 mm wide,
layers 0.2 mm high, at 45 degrees in one layer and 135 in the next. Clamped at x = 0 and
loaded at x = L, it is solved twice:

- **N1:** quadratic tetrahedra over the bar's shape, every element with the cross-ply
  material of the two directions (the average of the bead at 45 and 135 degrees), as N1
  does for solid regions spanning several layers;
- **N2:** the toolpath laid into voxels (pedido 23), one brick per voxel and layer, each
  with its own bead direction (pedido 24).

With many layers the stack of alternating layers behaves like the averaged material, so
the two must agree: on the tip deflection under bending (Z) and under pulling (X).

``python -m fea3d.core.verification.n2_beam`` prints the comparison.
"""

import math
from dataclasses import dataclass

import numpy as np
from skfem import MeshTet

from fea3d.core.geometry.voxelize import VoxelGrid, voxelize
from fea3d.core.materials.elasticity import (
    in_plane_average,
    stiffness_matrix,
    transversely_isotropic,
)
from fea3d.core.slicer.gcode_reader import read_toolpath
from fea3d.core.solver.static import Boundary, solve_static
from fea3d.core.solver.voxel import hex_mesh, outer_faces, solve_voxels, voxel_stiffness

FILAMENT_AREA = math.pi / 4 * 1.75**2
#: A clearly anisotropic bead (MPa), so that the directions matter. Illustrative values.
BEAD = transversely_isotropic(
    E_axial=3500, E_transverse=2200, nu_axial=0.35, nu_transverse=0.38, G_axial=900
)


@dataclass(frozen=True)
class Bar:
    length: float = 30.0
    width: float = 6.0
    height: float = 3.0
    layer: float = 0.2
    line: float = 0.5
    angles: tuple[float, float] = (45.0, 135.0)

    @property
    def layers(self) -> int:
        return round(self.height / self.layer)


def _clip(point: np.ndarray, direction: np.ndarray, size: tuple[float, float]):
    """The part of the line ``point + t * direction`` inside [0, Lx] x [0, Ly], or None."""
    low, high = -np.inf, np.inf
    for axis in range(2):
        if abs(direction[axis]) < 1e-12:
            if not 0 <= point[axis] <= size[axis]:
                return None
            continue
        t0 = (0 - point[axis]) / direction[axis]
        t1 = (size[axis] - point[axis]) / direction[axis]
        low, high = max(low, min(t0, t1)), min(high, max(t0, t1))
    if high - low < 1e-9:
        return None
    return point + low * direction, point + high * direction


def bar_gcode(bar: Bar) -> list[str]:
    """Bambu-style G-code of the bar filled with parallel lines, alternating angles."""
    lines = [
        "; CONFIG_BLOCK_START",
        "; filament_density = 1.24",
        "; filament_diameter = 1.75",
        "; CONFIG_BLOCK_END",
        "M83",
    ]
    size = (bar.length, bar.width)
    corners = np.array([[0, 0], [bar.length, 0], [0, bar.width], [bar.length, bar.width]])
    for n in range(bar.layers):
        z = bar.layer * (n + 1)
        angle = math.radians(bar.angles[n % len(bar.angles)])
        direction = np.array([math.cos(angle), math.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        offsets = corners @ normal
        lines += [
            "; CHANGE_LAYER",
            f"; Z_HEIGHT: {z:.3f}",
            f"; LAYER_HEIGHT: {bar.layer}",
            "; FEATURE: Internal solid infill",
            f"; LINE_WIDTH: {bar.line}",
            f"G1 Z{z:.3f} F600",
        ]
        c = offsets.min() + bar.line / 2
        while c < offsets.max():
            piece = _clip(c * normal, direction, size)
            if piece is not None:
                a, b = piece
                length = float(np.linalg.norm(b - a))
                e = length * bar.line * bar.layer / FILAMENT_AREA
                lines += [f"G1 X{a[0]:.4f} Y{a[1]:.4f}", f"G1 X{b[0]:.4f} Y{b[1]:.4f} E{e:.6f}"]
            c += bar.line
    return lines


def bar_voxels(bar: Bar, size: float | None = None) -> VoxelGrid:
    return voxelize(read_toolpath(bar_gcode(bar)), size=size or bar.line)


@dataclass(frozen=True)
class BarComparison:
    load: str
    n1: float  # tip displacement (mm), N1
    n2: float  # the same, N2
    voxels: int

    @property
    def difference(self) -> float:
        return self.n2 / self.n1 - 1


def n1_tip(bar: Bar, force: np.ndarray, divisions: int = 4) -> float:
    """Mean tip displacement along ``force`` of the N1 model (P2 tetrahedra)."""
    h = bar.height / divisions
    axes = [
        np.linspace(0, d, max(1, math.ceil(d / h - 1e-9)) + 1)
        for d in (bar.length, bar.width, bar.height)
    ]
    mesh = MeshTet.init_tensor(*axes)
    cross_ply = in_plane_average(stiffness_matrix(BEAD), angles=bar.angles)
    stiffness = np.broadcast_to(cross_ply, (mesh.nelements, 6, 6))
    facets = mesh.boundary_facets()
    x = mesh.p[0, mesh.facets[:, facets]].mean(axis=0)
    clamped, end = facets[x < 1e-9], facets[x > bar.length - 1e-9]
    result = solve_static(
        mesh, stiffness, [Boundary("fixed", clamped), Boundary("force", end, force)]
    )
    nodes = np.unique(mesh.facets[:, end])
    along = force / np.linalg.norm(force)
    return float((result.nodal_displacement[nodes] @ along).mean())


def n2_tip(bar: Bar, force: np.ndarray, grid: VoxelGrid | None = None) -> tuple[float, int]:
    """Mean tip displacement along ``force`` of the N2 model, and the number of bricks."""
    grid = grid if grid is not None else bar_voxels(bar)
    mesh = hex_mesh(grid)
    stiffness = voxel_stiffness(grid, mesh, stiffness_matrix(BEAD))
    faces = outer_faces(mesh)
    x = faces.centres[:, 0]
    low, high = mesh.nodes[:, 0].min(), mesh.nodes[:, 0].max()
    clamped = np.flatnonzero((faces.normals[:, 0] < -0.5) & (x < low + 1e-9))
    end = np.flatnonzero((faces.normals[:, 0] > 0.5) & (x > high - 1e-9))
    result = solve_voxels(
        mesh, stiffness, faces, [Boundary("fixed", clamped), Boundary("force", end, force)]
    )
    nodes = np.unique(faces.nodes[end])
    along = force / np.linalg.norm(force)
    return float((result.displacement[nodes] @ along).mean()), len(mesh)


def compare(bar: Bar = Bar()) -> list[BarComparison]:
    grid = bar_voxels(bar)
    rows = []
    for name, force in (
        ("bending (Z)", np.array([0.0, 0, -5])),
        ("pulling (X)", np.array([100.0, 0, 0])),
    ):
        n2, count = n2_tip(bar, force, grid)
        rows.append(BarComparison(name, n1_tip(bar, force), n2, count))
    return rows


def main() -> None:
    bar = Bar()
    print(
        f"solid bar {bar.length:g} x {bar.width:g} x {bar.height:g} mm, {bar.layers} layers at "
        f"{bar.angles[0]:g}/{bar.angles[1]:g} degrees, clamped at x = 0"
    )
    print(f"{'load':14s} {'N1 (mm)':>11s} {'N2 (mm)':>11s} {'N2 - N1':>8s} {'bricks':>8s}")
    for row in compare(bar):
        print(
            f"{row.load:14s} {row.n1:11.5g} {row.n2:11.5g} {row.difference:+8.2%} {row.voxels:8d}"
        )


if __name__ == "__main__":
    main()
