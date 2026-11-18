"""Extrusion paths of a G-code file, by line type (feature).

Only moves that extrude (E > 0) are kept: straight G0/G1 moves and arcs G2/G3 (I/J
centre offsets, in the XY plane), with absolute XY (G90) and absolute or relative E
(M82/M83). Arcs are split into short chords. The line type comes from the feature
comment (``; FEATURE:`` in Bambu Studio, ``;TYPE:`` in Orca Slicer).
"""

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

# Largest angle (rad) and length (mm) of a chord that replaces part of an arc.
_ARC_STEP_ANGLE = math.radians(10)
_ARC_STEP_LENGTH = 1.0

_FEATURE = re.compile(r"^;\s*(?:FEATURE|TYPE)\s*:\s*(.+?)\s*$")
_WORD = re.compile(r"([A-Z])\s*(-?(?:\d+\.?\d*|\.\d+))")


@dataclass(frozen=True)
class ExtrusionPaths:
    """Extruding segments: start and end points (mm) and the feature of each one."""

    starts: np.ndarray  # (N, 3)
    ends: np.ndarray  # (N, 3)
    features: np.ndarray  # (N,) index into feature_names
    feature_names: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.ends - self.starts, axis=1)

    def total_length(self) -> dict[str, float]:
        """Extruded length (mm) of each feature."""
        totals = np.bincount(self.features, weights=self.lengths, minlength=len(self.feature_names))
        return {name: float(t) for name, t in zip(self.feature_names, totals, strict=True)}

    def sample(self, spacing: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points every ``spacing`` mm along the paths (at least the midpoint of each segment).

        Returns the points (P, 3), their feature index and the length each one stands for.
        """
        lengths = self.lengths
        counts = np.maximum(np.ceil(lengths / spacing).astype(np.int64), 1)
        owner = np.repeat(np.arange(len(self)), counts)
        local = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        t = ((local + 0.5) / counts[owner])[:, None]
        points = self.starts[owner] + t * (self.ends[owner] - self.starts[owner])
        weights = lengths[owner] / counts[owner]
        return points, self.features[owner], weights


def _arc_points(
    start: tuple[float, float],
    end: tuple[float, float],
    centre: tuple[float, float],
    clockwise: bool,
) -> list[tuple[float, float]]:
    """Points after ``start`` along the arc, ending at ``end``."""
    radius = math.hypot(start[0] - centre[0], start[1] - centre[1])
    a0 = math.atan2(start[1] - centre[1], start[0] - centre[0])
    a1 = math.atan2(end[1] - centre[1], end[0] - centre[0])
    sweep = a1 - a0
    if clockwise:
        sweep = sweep if sweep < 0 else sweep - 2 * math.pi
    else:
        sweep = sweep if sweep > 0 else sweep + 2 * math.pi
    if math.isclose(start[0], end[0], abs_tol=1e-9) and math.isclose(
        start[1], end[1], abs_tol=1e-9
    ):
        sweep = -2 * math.pi if clockwise else 2 * math.pi  # full circle
    steps = max(
        1,
        math.ceil(abs(sweep) / _ARC_STEP_ANGLE),
        math.ceil(abs(sweep) * radius / _ARC_STEP_LENGTH),
    )
    points = [
        (
            centre[0] + radius * math.cos(a0 + sweep * k / steps),
            centre[1] + radius * math.sin(a0 + sweep * k / steps),
        )
        for k in range(1, steps)
    ]
    return [*points, end]


def read_paths(lines: Iterable[str]) -> ExtrusionPaths:
    """Extruding segments of G-code ``lines``."""
    names: dict[str, int] = {}
    starts: list[tuple[float, float, float]] = []
    ends: list[tuple[float, float, float]] = []
    features: list[int] = []
    x = y = z = 0.0
    e_absolute = False
    last_e = 0.0
    feature = names.setdefault("(none)", 0)
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line[0] == ";":
            if match := _FEATURE.match(line):
                feature = names.setdefault(match.group(1), len(names))
            continue
        code = line.split(";", 1)[0].split(None, 1)
        command = code[0].upper()
        if command == "M82":
            e_absolute = True
        elif command == "M83":
            e_absolute = False
        elif command == "G92":
            words = dict(_WORD.findall(code[1].upper())) if len(code) > 1 else {}
            if "E" in words:
                last_e = float(words["E"])
        if command not in ("G0", "G1", "G2", "G3") or len(code) < 2:
            continue
        words = {k: float(v) for k, v in _WORD.findall(code[1].upper())}
        nx, ny, nz = words.get("X", x), words.get("Y", y), words.get("Z", z)
        extruded = 0.0
        if "E" in words:
            extruded = words["E"] - last_e if e_absolute else words["E"]
            if e_absolute:
                last_e = words["E"]
        if (extruded > 0 and (nx, ny) != (x, y)) or (command in ("G2", "G3") and extruded > 0):
            if command in ("G2", "G3"):
                centre = (x + words.get("I", 0.0), y + words.get("J", 0.0))
                points = _arc_points((x, y), (nx, ny), centre, clockwise=command == "G2")
            else:
                points = [(nx, ny)]
            px, py = x, y
            for qx, qy in points:
                starts.append((px, py, nz))
                ends.append((qx, qy, nz))
                features.append(feature)
                px, py = qx, qy
        x, y, z = nx, ny, nz
    feature_names = tuple(sorted(names, key=names.__getitem__))
    return ExtrusionPaths(
        np.array(starts, dtype=float).reshape(-1, 3),
        np.array(ends, dtype=float).reshape(-1, 3),
        np.array(features, dtype=np.int64),
        feature_names,
    )
