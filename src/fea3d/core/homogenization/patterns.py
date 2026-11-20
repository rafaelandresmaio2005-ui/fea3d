"""Infill patterns as periodic voxel cells.

A slicer prints the infill layer by layer: each layer is a 2D path drawn with a line
width. Each pattern here builds one period of that as voxels, solid where the horizontal
distance to the printed line is under half the line width, and says, for each family of
lines, which way the bead runs (the stiff direction of the bead material).

Axes: the **pattern axes** have x along the slicer's infill direction and z up. Most
cells use them directly; the cubic cell is built in the axes of its cubes (frame below).

=========== ====================================================== ===================
pattern     what is printed                                        families of beads
=========== ====================================================== ===================
gyroid      the gyroid surface; the line turns all the time         one, averaged
grid        lines along x and along y, crossing in every layer      2 (0 and 90 deg)
triangles   lines at 0, 60 and 120 deg in every layer               3
cubic       three families of walls; cubes standing on a corner     3 (one per wall)
rectilinear lines along x in one layer, along y in the next         2 (alternating)
=========== ====================================================== ===================

Lattice patterns are built with whole voxels across the line, so their density comes
out close to, not exactly at, the one asked for; :attr:`PatternCell.density` is the real
one. The gyroid hits the density exactly.
"""

import math
from dataclasses import dataclass, field

import numpy as np

#: Largest side of a 3D cell, in voxels (a 96^3 gyroid is about a minute of solving).
MAX_SIDE = 96
#: Largest side of the cubic cell: thin walls, mostly void, so it can be larger.
MAX_SIDE_CUBIC = 128
#: Largest side of a layer pattern's cell (two voxels tall, so cheap).
MAX_SIDE_2D = 600

#: Default layer height / line width, for the rectilinear cell (0.2 mm / 0.45 mm).
LAYER_RATIO = 0.2 / 0.45

_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class PatternCell:
    phases: np.ndarray  # (nx, ny, nz): 0 void, k = family k
    #: (families, 3) bead direction of each family in cell axes; NaN rows: averaged over
    #: every direction of the layer plane.
    directions: np.ndarray
    #: Columns: the cell axes written in pattern axes.
    frame: np.ndarray = field(default_factory=lambda: np.eye(3))
    line_voxels: float = 0.0  # voxels across the printed line

    @property
    def density(self) -> float:
        return float(np.mean(self.phases > 0))

    @property
    def up(self) -> np.ndarray:
        """The vertical (layer stacking) direction in cell axes."""
        return self.frame.T @ _UP


class Pattern:
    name: str = ""
    #: Raise when the cell changes, so that cached results are recomputed.
    version: int = 1

    def cell(self, density: float, voxels_per_line: float = 4.0) -> PatternCell:
        raise NotImplementedError

    def key(self) -> str:
        """Identifies the cell geometry for caching."""
        return f"{self.name}-v{self.version}"

    @staticmethod
    def _check(density: float) -> None:
        if not 0 < density < 1:
            raise ValueError(f"the density must be between 0 and 1 (exclusive), got {density}")


def _fold(value: np.ndarray, period: float) -> np.ndarray:
    """Distance from ``value`` to the nearest multiple of ``period``."""
    r = np.mod(value, period)
    return np.minimum(r, period - r)


def _line_count(
    density: float, voxels_per_line: float, per_line_fraction, max_side: int
) -> tuple[int, int]:
    """Whole-voxel line width and cell side for a lattice pattern, within ``max_side``."""
    width = max(1, math.ceil(voxels_per_line - 1e-9))
    while True:
        side = max(width + 1, round(width / per_line_fraction(density)))
        if side <= max_side or width == 1:
            return width, min(side, max_side)
        width -= 1


class Gyroid(Pattern):
    """The surface sin x cos y + sin y cos z + sin z cos x = 0, printed as a line of constant
    width in each layer. Near-horizontal parts of the surface come out thicker in Z, as
    they do in print. The bead turns all the time: one family, averaged in the plane."""

    name = "gyroid"
    RESOLUTIONS = (32, 48, 64, 80, 96)

    def distance(self, n: int) -> np.ndarray:
        """(n, n, n) horizontal distance to the surface, in voxels."""
        t = (np.arange(n) + 0.5) / n * 2 * math.pi
        x, y, z = np.meshgrid(t, t, t, indexing="ij")
        value = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
        dx = np.cos(x) * np.cos(y) - np.sin(z) * np.sin(x)
        dy = np.cos(y) * np.cos(z) - np.sin(x) * np.sin(y)
        return np.abs(value) / np.maximum(np.hypot(dx, dy), 1e-12) * n / (2 * math.pi)

    def cell(self, density: float, voxels_per_line: float = 4.0) -> PatternCell:
        self._check(density)
        for n in self.RESOLUTIONS:
            distance = self.distance(n).ravel()
            solid = max(1, round(density * distance.size))
            order = np.argsort(distance, kind="stable")
            width = 2 * float(distance[order[solid - 1]])
            if width >= voxels_per_line or n == self.RESOLUTIONS[-1]:
                break
        phases = np.zeros(distance.size, dtype=np.int64)
        phases[order[:solid]] = 1
        return PatternCell(phases.reshape(n, n, n), np.full((1, 3), np.nan), line_voxels=width)


class Grid(Pattern):
    """Lines along x and along y crossing in every layer (square cells)."""

    name = "grid"

    def cell(self, density: float, voxels_per_line: float = 4.0) -> PatternCell:
        self._check(density)
        width, side = _line_count(
            density, voxels_per_line, lambda r: 1 - math.sqrt(1 - r), MAX_SIDE_2D
        )
        on_line = np.arange(side) < width
        along_x = on_line[None, :]  # set by y: lines running along x
        along_y = on_line[:, None]  # set by x
        layer = np.where(along_x, 1, np.where(along_y, 2, 0))
        phases = np.repeat(layer[:, :, None], 2, axis=2)
        directions = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        return PatternCell(phases, directions, line_voxels=width)


class Triangles(Pattern):
    """Lines at 0, 60 and 120 degrees in every layer (a triangular lattice)."""

    name = "triangles"
    version = 2  # 2: line spacing fitted to the density

    @staticmethod
    def _layer(nx: int, width: int) -> np.ndarray:
        """(nx, ny) layer of a cell a x a sqrt(3), a = nx voxels, lines ``width`` wide."""
        ny = max(2, round(nx * math.sqrt(3)))
        x = (np.arange(nx) + 0.5)[:, None]
        # y is stretched by (nx sqrt 3) / ny ~ 1 so that the cell is exactly periodic.
        y = ((np.arange(ny) + 0.5) * nx * math.sqrt(3) / ny)[None, :]
        line_spacing = nx * math.sqrt(3) / 2
        distances = []
        for angle in (0.0, 60.0, 120.0):
            t = math.radians(angle)
            distances.append(_fold(x * -math.sin(t) + y * math.cos(t), line_spacing))
        stack = np.stack(distances)
        return np.where(stack.min(axis=0) <= width / 2, np.argmin(stack, axis=0) + 1, 0)

    def cell(self, density: float, voxels_per_line: float = 4.0) -> PatternCell:
        self._check(density)
        # Spacing L between parallel lines; cell a x a sqrt(3) with L = a sqrt(3) / 2.
        width, spacing = _line_count(
            density, voxels_per_line, lambda r: 1 - (1 - r) ** (1 / 3), MAX_SIDE_2D // 2
        )
        # The estimate ignores where lines cross; try nearby cells, keep the closest density.
        best = None
        for nx in range(
            max(2, round(0.8 * 2 * spacing / math.sqrt(3))),
            round(1.25 * 2 * spacing / math.sqrt(3)) + 2,
        ):
            layer = self._layer(nx, width)
            error = abs(np.mean(layer > 0) - density)
            if best is None or error < best[0]:
                best = (error, layer)
        phases = np.repeat(best[1][:, :, None], 2, axis=2)
        directions = [
            [math.cos(math.radians(a)), math.sin(math.radians(a)), 0.0] for a in (0, 60, 120)
        ]
        return PatternCell(phases, np.array(directions), line_voxels=width)


def _cube_frame() -> np.ndarray:
    """Columns: the cube axes in pattern axes, with the cube's diagonal (1,1,1) up and
    the first cube axis seen along x from above."""
    up = np.ones(3) / math.sqrt(3)
    x = np.array([1.0, 0, 0]) - up / math.sqrt(3)
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    return np.vstack([x, y, up])  # rows: pattern axes in cube axes -> columns: cube in pattern


class Cubic(Pattern):
    """Three families of walls, the faces of cubes standing on a corner (the slicer's
    "cubic"). Each wall is printed with the line width measured horizontally, so its
    true thickness is that times sqrt(2/3). Built in the cube's axes."""

    name = "cubic"

    def cell(self, density: float, voxels_per_line: float = 4.0) -> PatternCell:
        self._check(density)
        frame = _cube_frame()
        up = frame.T @ _UP  # (1, 1, 1) / sqrt 3 in cube axes
        tilt = math.sqrt(2 / 3)  # horizontal component of each wall's normal
        thickness, side = _line_count(
            density, voxels_per_line * tilt, lambda r: 1 - (1 - r) ** (1 / 3), MAX_SIDE_CUBIC
        )
        on_wall = np.arange(side) < thickness
        walls = np.stack(np.meshgrid(on_wall, on_wall, on_wall, indexing="ij"))  # (3, n, n, n)
        # A voxel in several walls (where they cross) belongs to the first one.
        phases = np.where(walls.any(axis=0), np.argmax(walls, axis=0) + 1, 0)
        directions = []
        for k in range(3):
            normal = np.eye(3)[k]
            bead = np.cross(normal, up)
            directions.append(bead / np.linalg.norm(bead))
        return PatternCell(phases, np.array(directions), frame, line_voxels=thickness / tilt)


class Rectilinear(Pattern):
    """Lines along x in one layer and along y in the next (the slicer's rectilinear or
    zig-zag sparse infill). The layer height matters here: ``layer_ratio`` is the layer
    height over the line width."""

    name = "rectilinear"

    def __init__(self, layer_ratio: float = LAYER_RATIO):
        if layer_ratio <= 0:
            raise ValueError("the layer ratio must be positive")
        self.layer_ratio = layer_ratio

    def key(self) -> str:
        return f"{super().key()}-h{self.layer_ratio:.4f}"

    def cell(self, density: float, voxels_per_line: float = 4.0) -> PatternCell:
        self._check(density)
        # Enough voxels across the line for 2+ voxels in the layer height.
        target = max(voxels_per_line, 2 / self.layer_ratio)
        width, side = _line_count(density, target, lambda r: r, MAX_SIDE_2D)
        layer = max(1, round(width * self.layer_ratio))
        on_line = np.arange(side) < width
        phases = np.zeros((side, side, 2 * layer), dtype=np.int64)
        phases[:, on_line, :layer] = 1  # lines along x (set by y)
        phases[on_line, :, layer:] = 2  # lines along y (set by x)
        directions = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        return PatternCell(phases, directions, line_voxels=width)


PATTERNS: dict[str, Pattern] = {
    p.name: p for p in (Gyroid(), Grid(), Triangles(), Cubic(), Rectilinear())
}

#: Slicer pattern names (Bambu Studio / Orca ``sparse_infill_pattern``) -> our pattern,
#: with a note when it is only an approximation.
SLICER_PATTERNS: dict[str, tuple[str, str]] = {
    "gyroid": ("gyroid", ""),
    "grid": ("grid", ""),
    "triangles": ("triangles", ""),
    "tri-hexagon": ("triangles", "tri-hexagon approximated by triangles"),
    "cubic": ("cubic", ""),
    "adaptivecubic": ("cubic", "adaptive cubic approximated by cubic"),
    "quartercubic": ("cubic", "quarter cubic approximated by cubic"),
    "zig-zag": ("rectilinear", ""),
    "rectilinear": ("rectilinear", ""),
    "line": ("rectilinear", ""),
    "alignedrectilinear": ("rectilinear", "aligned rectilinear approximated by rectilinear"),
    "crosshatch": ("rectilinear", "cross hatch approximated by rectilinear"),
}


def get_pattern(name: str) -> Pattern:
    try:
        return PATTERNS[name.lower()]
    except KeyError:
        known = ", ".join(PATTERNS)
        raise ValueError(f"unknown infill pattern '{name}' (known: {known})") from None


def pattern_for_slicer(name: str) -> tuple[Pattern | None, str]:
    """Our pattern for a slicer pattern name, and a note if it is an approximation.

    None when no pattern here is close: the caller falls back (Gibson-Ashby)."""
    key = name.strip().lower().replace(" ", "").replace("_", "")
    if key in SLICER_PATTERNS:
        ours, note = SLICER_PATTERNS[key]
        return PATTERNS[ours], note
    return None, f"no RVE for the '{name}' infill pattern"
