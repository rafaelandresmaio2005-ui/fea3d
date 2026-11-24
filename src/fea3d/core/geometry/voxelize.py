"""Voxels of the printed toolpath (pedido 23): material fraction and bead direction.

The G-code (pedido 21) says where every bead of plastic goes. Here the volume of each
bead is laid into a grid of voxels:

- **XY:** square voxels of side ``size`` (0.5 mm by default, about one line width);
- **Z:** one voxel per printed layer (or ``layers_per_voxel`` layers together), from the
  top of the layer below to the top of the layer: the voxels follow the layers, as
  decided on 19 Nov 2026 for the N2 level.

Each segment's plastic volume (its filament times the filament's cross-section) is
spread along its length, and across its width when the line is wider than half a voxel,
in small samples (6 per voxel side, along and across); each sample adds its volume to
the voxel it falls in. The ends of lines that meet an edge at an angle leave a frayed
edge of nearly empty voxels outside the part: a voxel with less than a quarter of
plastic hands it to its fullest neighbour in the layer. So the volume,
and the mass with each filament's density, is kept exactly: the criterion of the
pedido is that the voxels weigh what the slicer says the print weighs.

Per voxel: material volume and fraction of the voxel (overlapping lines can make it a
little above 1), mass, the bead direction in the layer and how well the beads agree on
it (orientation tensor ``sum V d d^T`` of the beads, in XY: direction of its main axis
and coherence (l1 - l2)/(l1 + l2): 1 when all beads are parallel, 0 when they cross
evenly), and the line type with most volume.

Only voxels with material are stored (sparse), and the toolpath is processed in chunks,
so memory follows the size of the part, not of its bounding box.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fea3d.core.slicer.gcode_reader import Toolpath, read_toolpath_file

DEFAULT_SIZE = 0.5  # mm
#: Samples per voxel side along a line.
SAMPLES_PER_VOXEL = 6
#: A voxel with less plastic than this (fraction) hands it to its fullest neighbour in the
#: layer, if that one has at least FRINGE_INTO: the frayed edge the bead ends leave.
FRINGE = 0.25
FRINGE_INTO = 0.5
CHUNK_SEGMENTS = 100_000


@dataclass(frozen=True)
class VoxelGrid:
    """The voxels holding material, with the grid they belong to.

    Voxel (i, j, k) spans x from ``origin[0] + i * size`` (same for y) and z from
    ``z_bounds[k]`` to ``z_bounds[k + 1]``.
    """

    origin: np.ndarray  # (2,) x, y of the grid corner, mm
    size: float  # mm, in X and Y
    z_bounds: np.ndarray  # (nz + 1,) mm
    index: np.ndarray  # (M, 3) int32 i, j, k
    volume: np.ndarray  # (M,) mm³ of plastic
    mass: np.ndarray  # (M,) g
    angle: np.ndarray  # (M,) bead direction in XY, rad from +X, in (-pi/2, pi/2]
    coherence: np.ndarray  # (M,) 0 (beads cross evenly) to 1 (all parallel)
    feature: np.ndarray  # (M,) line type with most volume, index into feature_names
    feature_names: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.index)

    @property
    def shape(self) -> tuple[int, int, int]:
        top = self.index.max(axis=0) + 1 if len(self) else np.zeros(3, int)
        return int(top[0]), int(top[1]), len(self.z_bounds) - 1

    @property
    def heights(self) -> np.ndarray:
        """Height of each voxel (mm)."""
        return np.diff(self.z_bounds)[self.index[:, 2]]

    @property
    def cell_volumes(self) -> np.ndarray:
        return self.size * self.size * self.heights

    @property
    def fraction(self) -> np.ndarray:
        """Volume of plastic over the volume of the voxel."""
        return self.volume / self.cell_volumes

    @property
    def centres(self) -> np.ndarray:
        xy = self.origin + (self.index[:, :2] + 0.5) * self.size
        z = 0.5 * (self.z_bounds[self.index[:, 2]] + self.z_bounds[self.index[:, 2] + 1])
        return np.column_stack([xy, z])

    @property
    def directions(self) -> np.ndarray:
        """Unit bead direction of each voxel (in the XY plane)."""
        return np.column_stack([np.cos(self.angle), np.sin(self.angle), np.zeros(len(self))])

    def total_volume(self) -> float:
        return float(self.volume.sum())

    def total_mass(self) -> float:
        return float(self.mass.sum())

    def save_vtu(self, path: str | Path) -> None:
        """The voxels as hexahedra with their data (ParaView)."""
        import meshio

        corners = np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
        )
        n = len(self)
        i = self.index[:, None, 0] + corners[None, :, 0]
        j = self.index[:, None, 1] + corners[None, :, 1]
        k = self.index[:, None, 2] + corners[None, :, 2]
        points = np.stack(
            [self.origin[0] + i * self.size, self.origin[1] + j * self.size, self.z_bounds[k]],
            axis=-1,
        ).reshape(-1, 3)
        cells = np.arange(8 * n).reshape(n, 8)
        data = {
            "fraction": self.fraction,
            "mass": self.mass,
            "angle_deg": np.degrees(self.angle),
            "coherence": self.coherence,
            "feature": self.feature.astype(np.int32),
            "direction": self.directions,
        }
        meshio.write(
            path,
            meshio.Mesh(
                points, [("hexahedron", cells)], cell_data={k: [v] for k, v in data.items()}
            ),
        )


def layer_bounds(toolpath: Toolpath, layers_per_voxel: int = 1) -> np.ndarray:
    """Z bounds of the voxel slabs: 0, then the top of every ``layers_per_voxel``-th layer."""
    tops = np.asarray(toolpath.layer_z, dtype=float)
    tops = tops[np.isfinite(tops)]
    if not len(tops):  # no layer markers: the heights the lines are printed at
        tops = np.unique(np.round(toolpath.ends[:, 2].astype(float), 4))
    tops = np.unique(tops[tops > 0])
    if not len(tops):
        raise ValueError("the toolpath has no layers above Z = 0")
    grouped = tops[layers_per_voxel - 1 :: layers_per_voxel]
    if not len(grouped) or grouped[-1] < tops[-1]:  # the last layers, if fewer than a group
        grouped = np.append(grouped, tops[-1])
    return np.concatenate([[0.0], grouped])


def filament_densities(toolpath: Toolpath) -> list[float]:
    """Density (g/cm³) of each filament slot, from the G-code config (1.24, PLA, if none)."""
    text = toolpath.config.get("filament_density", "")
    try:
        values = [float(v) for v in text.split(",") if v.strip()]
    except ValueError:
        values = []
    return values or [1.24]


def voxelize(
    toolpath: Toolpath,
    size: float = DEFAULT_SIZE,
    layers_per_voxel: int = 1,
    mask: np.ndarray | None = None,
    densities: Sequence[float] | None = None,
    fringe: float = FRINGE,
) -> VoxelGrid:
    """Lay the plastic of ``toolpath`` (the segments in ``mask``, default all) in voxels.

    Voxels with less than ``fringe`` of plastic give it to their fullest neighbour in the
    same layer (0 keeps every voxel as laid).
    """
    if size <= 0 or layers_per_voxel < 1:
        raise ValueError("the voxel size and the layers per voxel must be positive")
    select = np.ones(len(toolpath), bool) if mask is None else np.asarray(mask, bool)
    rows = np.flatnonzero(select & (toolpath.extrusion > 0))
    z_bounds = layer_bounds(toolpath, layers_per_voxel)
    density = np.asarray(densities if densities is not None else filament_densities(toolpath))
    areas = np.pi / 4 * np.asarray(toolpath.filament_diameters()) ** 2
    width = np.nan_to_num(toolpath.width[rows].astype(float), nan=size)
    if len(rows):
        lo = np.minimum(toolpath.starts[rows, :2], toolpath.ends[rows, :2]).min(axis=0)
        origin = np.floor((lo - width.max()) / size) * size
    else:
        origin = np.zeros(2)
    n_features = len(toolpath.feature_names)

    parts = []  # per chunk: voxel keys, their sums, (voxel, line type) keys, their volumes
    for start in range(0, len(rows), CHUNK_SEGMENTS):
        chunk = rows[start : start + CHUNK_SEGMENTS]
        chunk_width = width[start : start + len(chunk)]
        parts.append(_chunk(toolpath, chunk, size, origin, z_bounds, areas, density, chunk_width))

    keys = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
    values = np.concatenate([p[1] for p in parts], axis=0) if parts else np.zeros((0, 5))
    voxel, inverse = np.unique(keys, return_inverse=True)
    sums = np.zeros((len(voxel), values.shape[1]))
    for column in range(values.shape[1]):
        sums[:, column] = np.bincount(inverse, weights=values[:, column], minlength=len(voxel))
    if fringe > 0:
        voxel, sums = _absorb_fringe(voxel, sums, size, z_bounds, fringe)
    volume, mass, txx, txy, tyy = sums.T

    # The line type with most volume in each voxel.
    fkeys = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.int64)
    fvolume = np.concatenate([p[3] for p in parts]) if parts else np.zeros(0)
    pair, pair_inverse = np.unique(fkeys, return_inverse=True)
    pair_volume = np.bincount(pair_inverse, weights=fvolume, minlength=len(pair))
    order = np.lexsort((-pair_volume, pair // n_features))
    first = np.r_[True, np.diff(pair[order] // n_features) != 0]
    top_voxel = pair[order][first] // n_features
    top_feature = (pair[order][first] % n_features).astype(np.uint16)
    feature = top_feature[np.searchsorted(top_voxel, voxel)]

    k, rest = np.divmod(voxel, 1 << 42)
    i, j = np.divmod(rest, 1 << 21)
    angle = 0.5 * np.arctan2(2 * txy, txx - tyy)
    trace = txx + tyy
    coherence = np.divide(
        np.hypot(txx - tyy, 2 * txy), trace, out=np.zeros_like(trace), where=trace > 0
    )
    return VoxelGrid(
        origin=origin.astype(float),
        size=float(size),
        z_bounds=z_bounds,
        index=np.column_stack([i, j, k]).astype(np.int32),
        volume=volume,
        mass=mass,
        angle=angle,
        coherence=np.clip(coherence, 0, 1),
        feature=feature,
        feature_names=toolpath.feature_names,
    )


_NEIGHBOURS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]


def _absorb_fringe(voxel, sums, size, z_bounds, fringe):
    """Hand the plastic of nearly empty voxels to their fullest neighbour in the layer."""
    k = voxel >> 42
    cell = size * size * np.diff(z_bounds)[k]
    fraction = sums[:, 0] / cell
    weak = np.flatnonzero(fraction < fringe)
    if not len(weak):
        return voxel, sums
    best = np.full(len(weak), -1)
    best_fraction = np.zeros(len(weak))
    for di, dj in _NEIGHBOURS:
        other = voxel[weak] + (di << 21) + dj
        at = np.clip(np.searchsorted(voxel, other), 0, len(voxel) - 1)
        found = voxel[at] == other
        better = found & (fraction[at] > best_fraction)
        best[better], best_fraction[better] = at[better], fraction[at][better]
    give = (best >= 0) & (best_fraction >= FRINGE_INTO)
    sums = sums.copy()
    np.add.at(sums, best[give], sums[weak[give]])
    keep = np.ones(len(voxel), bool)
    keep[weak[give]] = False
    return voxel[keep], sums[keep]


def _chunk(toolpath, rows, size, origin, z_bounds, areas, density, width):
    """Samples of some segments, already summed per voxel."""
    starts = toolpath.starts[rows].astype(float)
    ends = toolpath.ends[rows].astype(float)
    delta = ends - starts
    length = np.linalg.norm(delta[:, :2], axis=1)
    tools = np.clip(toolpath.tool[rows], 0, len(areas) - 1)
    volume = toolpath.extrusion[rows].astype(float) * areas[tools]
    mass = volume * density[np.clip(toolpath.tool[rows], 0, len(density) - 1)] / 1000.0
    direction = np.divide(
        delta[:, :2], length[:, None], out=np.zeros((len(rows), 2)), where=length[:, None] > 0
    )

    step = size / SAMPLES_PER_VOXEL
    along = np.maximum(np.ceil(length / step).astype(np.int64), 1)
    across = np.maximum(np.ceil(width / step).astype(np.int64), 1)
    counts = along * across
    owner = np.repeat(np.arange(len(rows)), counts)
    local = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    a, b = np.divmod(local, across[owner])
    t = (a + 0.5) / along[owner]
    offset = ((b + 0.5) / across[owner] - 0.5) * width[owner]
    normal = np.column_stack([-direction[:, 1], direction[:, 0]])
    points = starts[owner] + t[:, None] * delta[owner]
    points[:, :2] += offset[:, None] * normal[owner]

    share = 1.0 / counts[owner]
    sample_volume = volume[owner] * share
    i = np.floor((points[:, 0] - origin[0]) / size).astype(np.int64)
    j = np.floor((points[:, 1] - origin[1]) / size).astype(np.int64)
    k = np.searchsorted(z_bounds, points[:, 2] - 1e-6, side="left") - 1
    k = np.clip(k, 0, len(z_bounds) - 2)
    keys = (k << 42) | (i << 21) | j
    dx, dy = direction[owner, 0], direction[owner, 1]
    values = np.column_stack(
        [
            sample_volume,
            mass[owner] * share,
            sample_volume * dx * dx,
            sample_volume * dx * dy,
            sample_volume * dy * dy,
        ]
    )
    voxel, inverse = np.unique(keys, return_inverse=True)
    summed = np.zeros((len(voxel), values.shape[1]))
    for column in range(values.shape[1]):
        summed[:, column] = np.bincount(inverse, weights=values[:, column], minlength=len(voxel))

    n_features = len(toolpath.feature_names)
    feature = toolpath.feature[rows].astype(np.int64)[owner]
    pair, pair_inverse = np.unique(keys * n_features + feature, return_inverse=True)
    pair_volume = np.bincount(pair_inverse, weights=sample_volume, minlength=len(pair))
    return voxel, summed, pair, pair_volume


# ----- command line -----


def format_grid(name: str, grid: VoxelGrid, toolpath: Toolpath, seconds: float) -> str:
    _, _, nz = grid.shape
    lines = [
        f"{name}: {len(grid)} voxels with material of {grid.size:g} mm "
        f"x {grid.size:g} mm x one layer ({nz} layers), in {seconds:.1f} s",
        f"  plastic: {grid.total_volume():.1f} mm³, {grid.total_mass():.3f} g",
    ]
    if "filament_g" in toolpath.declared:
        declared = toolpath.declared["filament_g"]
        lines[-1] += (
            f" (slicer: {declared:.2f} g, {100 * (grid.total_mass() / declared - 1):+.2f} %)"
        )
    fraction = grid.fraction
    lines.append(
        f"  fraction of the voxel: median {np.median(fraction):.2f}, "
        f"95 % below {np.percentile(fraction, 95):.2f}, max {fraction.max():.2f}"
    )
    lines.append("  line type                     voxels  median fraction  median coherence")
    for index, feature in enumerate(grid.feature_names):
        mine = grid.feature == index
        if mine.any():
            lines.append(
                f"  {feature:<28} {int(mine.sum()):>8} {np.median(fraction[mine]):>16.2f}"
                f" {np.median(grid.coherence[mine]):>17.2f}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-voxels",
        description="Lay the toolpath of a G-code (or a sliced .gcode.3mf) into voxels.",
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--plate", type=int)
    parser.add_argument("--size", type=float, default=DEFAULT_SIZE, help="voxel side in mm")
    parser.add_argument("--layers", type=int, default=1, help="layers per voxel")
    parser.add_argument(
        "--exclude", action="append", default=[], help="leave out a line type (e.g. Custom)"
    )
    parser.add_argument("--vtu", type=Path, help="save the voxels for ParaView")
    args = parser.parse_args(argv)
    try:
        toolpath = read_toolpath_file(args.file, args.plate)
        start = time.perf_counter()
        mask = ~toolpath.feature_mask(*args.exclude) if args.exclude else None
        grid = voxelize(toolpath, args.size, args.layers, mask)
        seconds = time.perf_counter() - start
    except (OSError, ValueError) as error:
        print(f"fea3d-voxels: {error}", file=sys.stderr)
        return 1
    print(format_grid(args.file.name, grid, toolpath, seconds))
    if args.vtu:
        grid.save_vtu(args.vtu)
        print(f"saved {args.vtu}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
