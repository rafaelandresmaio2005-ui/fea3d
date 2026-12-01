"""Analyse tensile tests (pedido 33): modulus, strength and characteristic values.

One CSV per specimen (time s, force N, displacement mm, as :mod:`fea3d.lab.bench`
records). With the specimen's cross-section and gauge length:

- **stress** = force / area, **strain** = displacement / gauge length (the bench's
  displacement includes the grips' slack and compliance: an extensometer, or the
  displacement of the gauge length, gives the true modulus);
- **modulus**: least squares slope of stress over strain between 0.05 % and 0.25 %
  strain (as ISO 527-1), or over a window given;
- **strength**: the largest stress; **strain at break**: the last strain before the
  force fell below half its peak.

For a set of specimens: mean, standard deviation and the **characteristic value**
mean - k·s, the 5 % fractile with 75 % confidence when the spread is not known
beforehand (k from EN 1990 Annex D, table D1, "Vx unknown").
"""

import argparse
import csv
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

#: EN 1990 Annex D, table D1, 5 % fractile, Vx unknown: k_n for n specimens.
K_FRACTILE = {3: 3.37, 4: 2.63, 5: 2.33, 6: 2.18, 8: 2.00, 10: 1.92, 20: 1.76, 30: 1.73}
K_INFINITE = 1.64
MODULUS_WINDOW = (0.0005, 0.0025)


@dataclass(frozen=True)
class Specimen:
    """Cross-section (mm) and gauge length (mm) of a tensile specimen."""

    width: float
    thickness: float
    gauge_length: float

    @property
    def area(self) -> float:
        return self.width * self.thickness


@dataclass(frozen=True)
class TestResult:
    __test__ = False  # not a pytest test class

    name: str
    modulus: float  # MPa
    strength: float  # MPa
    strain_at_break: float  # -
    points: int


@dataclass(frozen=True)
class Statistic:
    mean: float
    std: float
    count: int
    characteristic: float  # mean - k s (5 % fractile)

    @property
    def cov(self) -> float:
        return self.std / self.mean if self.mean else math.nan


def read_test(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(force N, displacement mm) of a recorded test."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no samples")
    force = np.array([float(r["force_n"]) for r in rows])
    displacement = np.array([float(r["displacement_mm"]) for r in rows])
    return force, displacement


def analyse(
    force: np.ndarray,
    displacement: np.ndarray,
    specimen: Specimen,
    window: tuple[float, float] = MODULUS_WINDOW,
    name: str = "",
) -> TestResult:
    stress = np.asarray(force, float) / specimen.area
    strain = np.asarray(displacement, float) / specimen.gauge_length
    peak = int(np.argmax(stress))
    loading = slice(0, peak + 1)
    inside = (strain[loading] >= window[0]) & (strain[loading] <= window[1])
    if inside.sum() < 3:
        raise ValueError(
            f"{name or 'test'}: fewer than 3 points between {window[0]:.2%} and "
            f"{window[1]:.2%} strain; record faster or widen the window"
        )
    slope, _ = np.polyfit(strain[loading][inside], stress[loading][inside], 1)
    after = np.flatnonzero(stress[peak:] < 0.5 * stress[peak])
    end = peak + (after[0] - 1 if len(after) else len(stress) - 1 - peak)
    return TestResult(name, float(slope), float(stress[peak]), float(strain[end]), len(stress))


def k_fractile(n: int) -> float:
    """k_n for ``n`` specimens (interpolated in 1/n between the tabulated ones)."""
    if n < 3:
        raise ValueError("at least 3 specimens for a characteristic value")
    if n in K_FRACTILE:
        return K_FRACTILE[n]
    known = sorted(K_FRACTILE)
    if n > known[-1]:
        x0, x1, y0, y1 = 1 / known[-1], 0.0, K_FRACTILE[known[-1]], K_INFINITE
    else:
        upper = next(k for k in known if k > n)
        lower = max(k for k in known if k < n)
        x0, x1, y0, y1 = 1 / lower, 1 / upper, K_FRACTILE[lower], K_FRACTILE[upper]
    return y0 + (1 / n - x0) * (y1 - y0) / (x1 - x0)


def statistic(values: Sequence[float]) -> Statistic:
    values = np.asarray(values, float)
    n = len(values)
    std = float(values.std(ddof=1)) if n > 1 else math.nan
    characteristic = float(values.mean() - k_fractile(n) * std) if n >= 3 else math.nan
    return Statistic(float(values.mean()), std, n, characteristic)


def summary(results: Sequence[TestResult]) -> dict[str, Statistic]:
    return {
        "modulus": statistic([r.modulus for r in results]),
        "strength": statistic([r.strength for r in results]),
        "strain_at_break": statistic([r.strain_at_break for r in results]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-tests", description="Record tensile tests on the bench, or analyse them."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("record", help="record a test from the bench into a CSV")
    rec.add_argument("port", help="serial port, e.g. /dev/cu.usbserial-0001")
    rec.add_argument("output", type=Path)
    rec.add_argument("--tare", action="store_true", help="tare before starting")
    ana = commands.add_parser("analyse", help="modulus, strength, characteristic values")
    ana.add_argument("tests", nargs="+", type=Path, help="CSV files, one per specimen")
    ana.add_argument("--width", type=float, required=True, help="mm")
    ana.add_argument("--thickness", type=float, required=True, help="mm")
    ana.add_argument("--gauge", type=float, required=True, help="gauge length, mm")
    ana.add_argument("--yaml", type=Path, help="also write the results here")
    args = parser.parse_args(argv)

    if args.command == "record":
        from fea3d.lab.bench import Bench, break_detector, record

        bench = Bench(args.port)
        if args.tare:
            print(bench.tare())
        bench.send("S")
        print("Recording; it stops when the specimen breaks (Ctrl+C to stop sooner).")
        try:
            count = record(bench.lines(), args.output, break_detector())
        except KeyboardInterrupt:
            count = -1
        finally:
            bench.close()
        print(f"{args.output}: {count} samples" if count >= 0 else "stopped")
        return 0

    specimen = Specimen(args.width, args.thickness, args.gauge)
    results = []
    for path in args.tests:
        force, displacement = read_test(path)
        results.append(analyse(force, displacement, specimen, name=path.stem))
    print(f"{'specimen':<20}{'E (MPa)':>12}{'strength (MPa)':>16}{'strain at break':>18}")
    for r in results:
        print(f"{r.name:<20}{r.modulus:>12.0f}{r.strength:>16.2f}{r.strain_at_break:>18.4f}")
    stats = summary(results)
    for key, s in stats.items():
        line = f"{key}: mean {s.mean:.4g}, s {s.std:.3g} (CoV {s.cov:.1%}), n {s.count}"
        if s.count >= 3:
            line += f", characteristic (5 %) {s.characteristic:.4g}"
        print(line)
    if args.yaml:
        import yaml

        data = {
            "specimen": asdict(specimen),
            "tests": [asdict(r) for r in results],
            "summary": {k: {**asdict(v), "cov": v.cov} for k, v in stats.items()},
        }
        args.yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
