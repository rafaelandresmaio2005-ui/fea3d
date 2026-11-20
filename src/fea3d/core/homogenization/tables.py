"""Tables of the effective infill stiffness against density, interpolated and cached.

A table holds the RVE results of one pattern and one bead material at several densities
(:data:`DEFAULT_DENSITIES`). Between them the stiffness is interpolated in the
log-Euclidean sense: the matrix logarithm of each 6x6 stiffness is interpolated entry by
entry with a monotone cubic (PCHIP) in log(density), and turned back with the matrix
exponential. That goes exactly through the computed points, keeps every interpolated
matrix symmetric positive definite, and follows power laws (Gibson-Ashby) exactly.
Outside the table it extrapolates along the end slope, with a warning.

Each RVE result is cached on disk (``FEA3D_CACHE`` or the user cache folder), keyed by the
pattern's geometry, the density, the resolution and the bead stiffness, so a table is
computed once per material.

``fea3d-rve --material pla --pattern all`` builds (or reads) the tables of the five
patterns and checks the interpolation: exact at the computed points, and how far it is
from each interior point when that point is left out.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from fea3d.core.homogenization.patterns import PATTERNS, Pattern, get_pattern
from fea3d.core.homogenization.rve import VOXELS_PER_LINE, InfillStiffness, effective_stiffness
from fea3d.core.homogenization.voxel_fe import CellResult

DEFAULT_DENSITIES = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80)

#: Raise when the solver changes, so that cached results are recomputed.
SOLVER_VERSION = 1


def default_cache_dir() -> Path:
    if folder := os.environ.get("FEA3D_CACHE"):
        return Path(folder)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "FEA3D"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fea3d"


class ResultCache:
    """RVE results on disk, one .npz file per pattern, density, resolution and material."""

    def __init__(self, folder: str | Path | None = None):
        self.folder = Path(folder) if folder is not None else default_cache_dir() / "rve"

    @staticmethod
    def key(pattern: Pattern, density: float, bead: np.ndarray, voxels_per_line: float) -> str:
        bead = np.asarray(bead, dtype=float)
        material = (
            np.round(bead / np.abs(bead).max(), 12).tobytes()
            + repr(float(np.abs(bead).max())).encode()
        )
        text = json.dumps(
            [pattern.key(), round(density, 6), voxels_per_line, SOLVER_VERSION]
        ).encode()
        return f"{pattern.name}-{density:.4f}-" + hashlib.sha256(text + material).hexdigest()[:16]

    def load(self, key: str) -> InfillStiffness | None:
        path = self.folder / f"{key}.npz"
        if not path.exists():
            return None
        try:
            with np.load(path) as data:
                cell = CellResult(
                    data["stiffness_cell"],
                    tuple(data["fractions"].tolist()),
                    int(data["dofs"]),
                    tuple(data["iterations"].tolist()),
                    int(data["free_groups"]),
                )
                return InfillStiffness(
                    pattern=str(data["pattern"]),
                    density=float(data["density"]),
                    stiffness=data["stiffness"],
                    lower=data["lower"],
                    upper=data["upper"],
                    shape=tuple(int(s) for s in data["shape"]),
                    line_voxels=float(data["line_voxels"]),
                    cell=cell,
                )
        except (OSError, KeyError, ValueError):
            return None  # a damaged file is computed again

    def save(self, key: str, result: InfillStiffness) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self.folder / f"{key}.tmp.npz"
        np.savez(
            temporary,
            pattern=result.pattern,
            density=result.density,
            stiffness=result.stiffness,
            lower=result.lower,
            upper=result.upper,
            shape=np.array(result.shape),
            line_voxels=result.line_voxels,
            stiffness_cell=result.cell.stiffness,
            fractions=np.array(result.cell.fractions),
            dofs=result.cell.dofs,
            iterations=np.array(result.cell.iterations),
            free_groups=result.cell.free_groups,
        )
        temporary.replace(self.folder / f"{key}.npz")


def _spd_log(C: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((C + C.T) / 2)
    if values.min() <= 0:
        raise ValueError("an effective stiffness is not positive definite")
    return (vectors * np.log(values)) @ vectors.T


def _spd_exp(L: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((L + L.T) / 2)
    return (vectors * np.exp(values)) @ vectors.T


@dataclass(frozen=True)
class InfillTable:
    pattern: str
    densities: np.ndarray  # (k,) increasing, the real densities of the cells
    stiffness: np.ndarray  # (k, 6, 6) pattern axes
    results: tuple[InfillStiffness, ...] = field(default=(), repr=False)

    def __post_init__(self):
        if len(self.densities) < 2:
            raise ValueError("a table needs at least two densities")
        if np.any(np.diff(self.densities) <= 0):
            raise ValueError("the densities of a table must increase")

    def _logs(self) -> np.ndarray:
        return np.array([_spd_log(C) for C in self.stiffness])

    def __call__(self, density: float) -> np.ndarray:
        """Effective stiffness at ``density`` (0-1)."""
        return self.interpolate(density)[0]

    def interpolate(self, density: float) -> tuple[np.ndarray, str]:
        """Effective stiffness at ``density`` and a note when it is extrapolated."""
        if not 0 < density <= 1:
            raise ValueError(f"the density must be in (0, 1], got {density}")
        x = np.log(self.densities)
        logs = self._logs().reshape(len(x), -1)
        t = np.log(density)
        note = ""
        if x[0] <= t <= x[-1]:
            value = PchipInterpolator(x, logs, axis=0)(t)
        else:
            # Along the end slope: a power law from the last two points.
            end = slice(0, 2) if t < x[0] else slice(-2, None)
            (x0, x1), (y0, y1) = x[end], logs[end]
            value = y0 + (y1 - y0) * (t - x0) / (x1 - x0)
            low, high = self.densities[0], self.densities[-1]
            note = (
                f"density {density:.1%} is outside the {self.pattern} table "
                f"({low:.1%}-{high:.1%}): extrapolated"
            )
        return _spd_exp(value.reshape(6, 6)), note

    def node_error(self) -> float:
        """Largest relative difference between the table and the computed points."""
        return max(
            float(np.linalg.norm(self(d) - C) / np.linalg.norm(C))
            for d, C in zip(self.densities, self.stiffness, strict=True)
        )

    def leave_one_out(self) -> dict[float, float]:
        """For each interior point: relative error of the table built without it."""
        errors = {}
        for i in range(1, len(self.densities) - 1):
            keep = np.arange(len(self.densities)) != i
            table = InfillTable(self.pattern, self.densities[keep], self.stiffness[keep])
            C = self.stiffness[i]
            errors[float(self.densities[i])] = float(
                np.linalg.norm(table(self.densities[i]) - C) / np.linalg.norm(C)
            )
        return errors


def build_table(
    pattern: Pattern | str,
    bead_stiffness: np.ndarray,
    densities: Sequence[float] = DEFAULT_DENSITIES,
    *,
    cache: ResultCache | None = None,
    voxels_per_line: float = VOXELS_PER_LINE,
    progress: Callable[[str], None] | None = None,
) -> InfillTable:
    """RVE results of ``pattern`` at ``densities`` (cached when ``cache`` is given)."""
    if isinstance(pattern, str):
        pattern = get_pattern(pattern)
    results = []
    for density in sorted(densities):
        key = ResultCache.key(pattern, density, bead_stiffness, voxels_per_line)
        result = cache.load(key) if cache is not None else None
        if result is None:
            start = time.perf_counter()
            result = effective_stiffness(pattern, density, bead_stiffness, voxels_per_line)
            if cache is not None:
                cache.save(key, result)
            if progress:
                progress(
                    f"{pattern.name} {result.density:.1%}: computed in "
                    f"{time.perf_counter() - start:.1f} s"
                )
        results.append(result)
    # Two densities can give the same cell; keep one of each.
    unique: dict[float, InfillStiffness] = {}
    for result in results:
        unique.setdefault(round(result.density, 9), result)
    kept = sorted(unique.values(), key=lambda r: r.density)
    return InfillTable(
        pattern.name,
        np.array([r.density for r in kept]),
        np.array([r.stiffness for r in kept]),
        tuple(kept),
    )


def format_table(table: InfillTable, bead_modulus: float) -> str:
    lines = [
        f"{table.pattern}",
        "  density  cell             Ex      Ey      Ez     G23    G13    G12  (MPa) Ex/E1  bounds",
    ]
    for r in table.results:
        ex, ey, ez = r.moduli
        g23, g13, g12 = r.shear_moduli
        cell = "x".join(str(s) for s in r.shape)
        lines.append(
            f"  {r.density:6.1%}  {cell:14s} {ex:7.1f} {ey:7.1f} {ez:7.1f} "
            f"{g23:6.1f} {g13:6.1f} {g12:6.1f}        {ex / bead_modulus:6.4f} "
            f"{'ok' if not r.bound_problems() else 'OUT'}"
        )
        lines.extend(f"    warning: {w}" for w in r.warnings)
    lines.append(f"  interpolation at the computed points: largest error {table.node_error():.1e}")
    loo = table.leave_one_out()
    if loo:
        worst = max(loo, key=loo.get)
        lines.append(
            f"  leaving one point out: largest error {loo[worst]:.1%} (at {worst:.0%}), "
            f"mean {np.mean(list(loo.values())):.1%}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from fea3d.core.materials.elasticity import stiffness_matrix
    from fea3d.core.materials.library import MaterialError, load_library

    parser = argparse.ArgumentParser(
        prog="fea3d-rve",
        description="Effective stiffness of infill patterns against density (RVE tables).",
    )
    parser.add_argument("--material", default="pla", help="material id in the library")
    parser.add_argument("--pattern", default="all", help=f"one of {', '.join(PATTERNS)}, or all")
    parser.add_argument(
        "--densities",
        default=",".join(f"{d * 100:g}" for d in DEFAULT_DENSITIES),
        help="percentages, comma separated",
    )
    parser.add_argument("--voxels-per-line", type=float, default=VOXELS_PER_LINE)
    parser.add_argument("--cache", type=Path, help="cache folder (default: the user cache)")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)
    try:
        densities = [float(d) / 100 for d in args.densities.split(",") if d.strip()]
        if len(densities) < 2:
            raise ValueError("give at least two densities")
        names = list(PATTERNS) if args.pattern == "all" else [get_pattern(args.pattern).name]
        material = load_library()[args.material]
        bead = stiffness_matrix(material.elasticity)
    except (ValueError, KeyError, MaterialError) as error:
        message = error.args[0] if isinstance(error, KeyError) else error
        print(f"fea3d-rve: {message}", file=sys.stderr)
        return 1
    cache = None if args.no_cache else ResultCache(args.cache)
    print(material.name)
    status = 0
    for name in names:
        table = build_table(
            name,
            bead,
            densities,
            cache=cache,
            voxels_per_line=args.voxels_per_line,
            progress=lambda text: print(f"  {text}", file=sys.stderr, flush=True),
        )
        print(format_table(table, material.elasticity.E1))
        if any(r.bound_problems() for r in table.results):
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
