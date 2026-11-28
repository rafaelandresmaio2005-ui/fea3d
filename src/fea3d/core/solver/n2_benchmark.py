"""How the N2 solver scales (pedido 25): time and memory of each stage.

``python -m fea3d.core.solver.n2_benchmark [cells ...]`` builds a solid cantilever of
voxels printed at 45/135 degrees with about that many cells, clamps one end, pulls the
other down and solves it, each size in its own process (so the peak memory is that
size's). It prints a table: elements, unknowns, seconds per stage, iterations, peak
memory and the tip deflection against beam theory, as a check that the answer holds.

``--gcode plate.gcode.3mf`` runs a real sliced plate instead: its toolpath in voxels,
the bottom layer clamped and 10 N pushing down on the faces of the top layer (no beam
theory to compare with: the last column is the deflection in mm).
"""

import argparse
import json
import resource
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from fea3d.core.geometry.voxelize import VoxelGrid
from fea3d.core.materials.elasticity import stiffness_matrix
from fea3d.core.solver.static import Boundary
from fea3d.core.verification.n2_beam import BEAD

SIZE, LAYER = 0.5, 0.2
DEFAULT_CELLS = (100_000, 300_000, 1_000_000, 2_000_000, 3_000_000)


@dataclass
class Run:
    cells: int
    unknowns: int
    seconds: dict[str, float]
    iterations: int
    peak_gb: float
    deflection: float
    beam_theory: float


def cantilever(cells: int) -> VoxelGrid:
    """A solid bar, 10 : 2 : 1 in voxels (x : y : z cells in that ratio by length)."""
    # Voxels are 0.5 x 0.5 x 0.2 mm: a bar L x W x H mm with L = 5 W, H = W / 2.
    ny = max(2, round((cells / 6.25) ** (1 / 3)))
    nx, nz = 5 * ny, max(2, round(1.25 * ny))
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    ijk = np.column_stack([i.ravel(), j.ravel(), k.ravel()]).astype(np.int32)
    m = len(ijk)
    volume = np.full(m, SIZE * SIZE * LAYER)
    angle = np.where(ijk[:, 2] % 2 == 0, np.pi / 4, -np.pi / 4)
    return VoxelGrid(
        origin=np.zeros(2),
        size=SIZE,
        z_bounds=np.arange(nz + 1) * LAYER,
        index=ijk,
        volume=volume,
        mass=volume * 1.24e-3,
        angle=angle,
        coherence=np.ones(m),
        feature=np.zeros(m, np.uint16),
        feature_names=("Internal solid infill",),
    )


def run(cells: int) -> Run:
    from fea3d.core.materials.elasticity import in_plane_average
    from fea3d.core.solver.voxel import hex_mesh, outer_faces, solve_voxels, voxel_stiffness

    seconds: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[name] = now - clock
        clock = now

    grid = cantilever(cells)
    lap("grid")
    mesh = hex_mesh(grid)
    lap("mesh")
    bead = stiffness_matrix(BEAD)
    stiffness = voxel_stiffness(grid, mesh, bead)
    lap("materials")
    faces = outer_faces(mesh)
    lap("faces")
    x = faces.centres[:, 0]
    length = mesh.nodes[:, 0].max()
    clamp = np.flatnonzero((faces.normals[:, 0] < -0.5) & (x < 1e-9))
    tip = np.flatnonzero((faces.normals[:, 0] > 0.5) & (x > length - 1e-9))
    load = -1.0  # N, small: linear anyway
    result = solve_voxels(
        mesh,
        stiffness,
        faces,
        [Boundary("fixed", clamp), Boundary("force", tip, np.array([0.0, 0.0, load]))],
        timings=seconds,
    )
    clock = time.perf_counter()
    at_tip = np.isclose(mesh.nodes[:, 0], length)
    deflection = float(-result.displacement[at_tip, 2].mean())
    # Beam theory with the layer-plane mean modulus along x (45/135 layers).
    E = in_plane_average(bead)
    Ex = 1 / np.linalg.inv(E)[0, 0]
    width = mesh.nodes[:, 1].max()
    height = mesh.nodes[:, 2].max()
    inertia = width * height**3 / 12
    theory = abs(load) * length**3 / (3 * Ex * inertia)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / 2**30 if sys.platform == "darwin" else peak / 2**20
    return Run(
        cells=len(mesh),
        unknowns=result.dofs,
        seconds=seconds,
        iterations=result.iterations,
        peak_gb=peak_gb,
        deflection=deflection,
        beam_theory=float(theory),
    )


def run_gcode(path: str, plate: int | None = None) -> Run:
    """A real plate: voxels of its G-code, bottom clamped, 10 N down on the top faces."""
    from fea3d.core.geometry.voxelize import voxelize
    from fea3d.core.slicer.gcode_reader import read_toolpath_file
    from fea3d.core.solver.voxel import hex_mesh, outer_faces, solve_voxels, voxel_stiffness

    seconds: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        seconds[name] = now - clock
        clock = now

    toolpath = read_toolpath_file(path, plate)
    grid = voxelize(toolpath, mask=~toolpath.feature_mask("Custom"))
    lap("grid")
    mesh = hex_mesh(grid)
    lap("mesh")
    stiffness = voxel_stiffness(grid, mesh, stiffness_matrix(BEAD))
    lap("materials")
    faces = outer_faces(mesh)
    lap("faces")
    z = faces.centres[:, 2]
    bottom = np.flatnonzero((faces.normals[:, 2] < -0.5) & (z < mesh.nodes[:, 2].min() + 1e-6))
    top = np.flatnonzero((faces.normals[:, 2] > 0.5) & (z > mesh.nodes[:, 2].max() - 1e-6))
    result = solve_voxels(
        mesh,
        stiffness,
        faces,
        [Boundary("fixed", bottom), Boundary("force", top, np.array([0.0, 0.0, -10.0]))],
        timings=seconds,
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return Run(
        cells=len(mesh),
        unknowns=result.dofs,
        seconds=seconds,
        iterations=result.iterations,
        peak_gb=peak / 2**30 if sys.platform == "darwin" else peak / 2**20,
        deflection=result.max_displacement,
        beam_theory=1.0,
    )


def table(runs: list[Run]) -> str:
    stages = list(runs[0].seconds) if runs else []
    head = ["cells", "unknowns", *stages, "total s", "iter", "peak GB", "tip/beam"]
    lines = ["  ".join(f"{h:>9}" for h in head)]
    for r in runs:
        values = [
            f"{r.cells:>9,}".replace(",", " "),
            f"{r.unknowns:>9,}".replace(",", " "),
            *(f"{r.seconds[s]:9.1f}" for s in stages),
            f"{sum(r.seconds.values()):9.1f}",
            f"{r.iterations:9d}",
            f"{r.peak_gb:9.2f}",
            f"{r.deflection / r.beam_theory:9.3f}",
        ]
        lines.append("  ".join(values))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cells", nargs="*", type=int, default=list(DEFAULT_CELLS))
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gcode", help="a real sliced plate (.gcode or .gcode.3mf) instead")
    parser.add_argument("--plate", type=int)
    parser.add_argument("--json", help="also write the runs to this file")
    args = parser.parse_args(argv)
    if args.one:  # child process: one size, result as JSON on stdout
        one = run_gcode(args.gcode, args.plate) if args.gcode else run(args.cells[0])
        print(json.dumps(asdict(one)))
        return 0
    runs = []
    extra = ["--gcode", args.gcode] if args.gcode else []
    extra += ["--plate", str(args.plate)] if args.plate is not None else []
    for cells in [0] if args.gcode else args.cells:
        out = subprocess.run(
            [sys.executable, "-m", "fea3d.core.solver.n2_benchmark", "--one", str(cells), *extra],
            capture_output=True,
            text=True,
        )
        if out.returncode != 0:
            print(f"{cells} cells failed:\n{out.stderr[-2000:]}", file=sys.stderr)
            break
        runs.append(Run(**json.loads(out.stdout.strip().splitlines()[-1])))
        print(table(runs).splitlines()[-1] if len(runs) > 1 else table(runs), flush=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in runs], f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
