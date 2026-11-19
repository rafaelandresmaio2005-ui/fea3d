"""Infill patterns as periodic voxel cells.

A pattern gives, for each voxel of one period, a distance to the line the slicer prints;
the voxels closest to it, as many as the density asks for, are solid. Measuring the
distance in the layer plane (horizontally) is how a slicer builds the infill: each layer
is a 2D path printed with a line width, and the layers stack up in Z.

Pedido 11 has the gyroid; pedido 12 adds more patterns with the same interface.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pattern:
    name: str
    #: Cell axes, as the slicer lays the pattern: x along the infill direction, z up.
    description: str

    def distance(self, n: int) -> np.ndarray:
        """(n, n, n) horizontal distance from each voxel centre to the printed line, in
        units of the cell size."""
        raise NotImplementedError

    def voxels(self, n: int, density: float) -> np.ndarray:
        """(n, n, n) phase array (1 solid, 0 void) with the given solid fraction."""
        if not 0 < density <= 1:
            raise ValueError(f"the density must be in (0, 1], got {density}")
        distance = self.distance(n).ravel()
        solid = max(1, round(density * distance.size))
        order = np.argsort(distance, kind="stable")
        phases = np.zeros(distance.size, dtype=np.int64)
        phases[order[:solid]] = 1
        return phases.reshape(n, n, n)

    def line_width(self, n: int, density: float) -> float:
        """Width of the printed line (fraction of the cell) that gives ``density``."""
        distance = np.sort(self.distance(n).ravel())
        return 2 * float(distance[max(0, round(density * distance.size) - 1)])


class Gyroid(Pattern):
    """Gyroid infill: the surface sin x cos y + sin y cos z + sin z cos x = 0, printed as a
    line of constant width in each layer. Near-horizontal parts of the surface come out
    thicker in Z, as they do in print."""

    def __init__(self):
        super().__init__("gyroid", "gyroid surface printed layer by layer")

    def distance(self, n: int) -> np.ndarray:
        t = (np.arange(n) + 0.5) / n * 2 * math.pi
        x, y, z = np.meshgrid(t, t, t, indexing="ij")
        value = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
        dx = np.cos(x) * np.cos(y) - np.sin(z) * np.sin(x)
        dy = np.cos(y) * np.cos(z) - np.sin(x) * np.sin(y)
        # First-order distance to the zero level in the layer plane, in cells.
        return np.abs(value) / np.maximum(np.hypot(dx, dy), 1e-12) / (2 * math.pi)


PATTERNS: dict[str, Pattern] = {"gyroid": Gyroid()}


def get_pattern(name: str) -> Pattern:
    try:
        return PATTERNS[name.lower()]
    except KeyError:
        known = ", ".join(PATTERNS)
        raise ValueError(f"unknown infill pattern '{name}' (known: {known})") from None
