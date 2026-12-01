"""Predicted against measured (pedido 38): does FEA3D's safety factor match real parts?

A validation case is a part analysed in FEA3D under a load, then printed and loaded to
failure on the bench. The analysis is linear, so the load it predicts the part breaks
at is the applied load times the safety factor (nominal, and the interval's ends). The
ratio measured / predicted says how good the model is: 1 is perfect, above 1 the model
is on the safe side. Per material: the mean ratio, its spread, and how many measured
failures fell inside the predicted interval.

``fea3d-validate cases.yaml`` reads a list of cases::

    cases:
      - name: bracket 1
        material: pla
        results: "bracket FEA3D/20270801-101500"   # the analysis' folder
        measured_failure_n: 412
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Case:
    name: str
    material: str
    applied: float  # N, the load of the analysis (magnitude of the loads' sum)
    safety: tuple[float, float, float]  # (low, nominal, high)
    measured: float  # N, failure load on the bench

    @property
    def predicted(self) -> float:
        return self.applied * self.safety[1]

    @property
    def interval(self) -> tuple[float, float]:
        return self.applied * self.safety[0], self.applied * self.safety[2]

    @property
    def ratio(self) -> float:
        return self.measured / self.predicted

    @property
    def inside(self) -> bool:
        low, high = self.interval
        return low <= self.measured <= high


def applied_load(summary: dict) -> float:
    """The magnitude of the applied loads' sum, from the inputs of the results."""
    total = np.zeros(3)
    for case in summary.get("inputs", {}).get("load_cases", []):
        if case["name"] != summary.get("load_case"):
            continue
        for item in case["items"]:
            value = item.get("value", "")
            if item["kind"] == "force" and value.startswith("("):
                total += np.array([float(v) for v in value.strip("() N").split(",")])
    return float(np.linalg.norm(total))


def read_cases(path: str | Path) -> list[Case]:
    path = Path(path)
    data = yaml.safe_load(path.read_text("utf-8")) or {}
    cases = []
    for entry in data.get("cases", []):
        folder = (path.parent / entry["results"]).resolve()
        summary = yaml.safe_load((folder / "results.yaml").read_text("utf-8"))
        sf = summary["safety_factor"]
        applied = float(entry.get("applied_n") or applied_load(summary))
        if applied <= 0:
            raise ValueError(f"{entry['name']}: no force in the analysis; give applied_n")
        cases.append(
            Case(
                entry["name"],
                entry.get("material") or summary.get("inputs", {}).get("material", {}).get("id"),
                applied,
                (sf["low"], sf["nominal"], sf["high"]),
                float(entry["measured_failure_n"]),
            )
        )
    return cases


def by_material(cases: Sequence[Case]) -> dict[str, dict[str, float]]:
    out = {}
    for material in sorted({c.material for c in cases}):
        mine = [c for c in cases if c.material == material]
        ratios = np.array([c.ratio for c in mine])
        out[material] = {
            "cases": len(mine),
            "mean_ratio": float(ratios.mean()),
            "std_ratio": float(ratios.std(ddof=1)) if len(mine) > 1 else 0.0,
            "inside_interval": sum(c.inside for c in mine) / len(mine),
        }
    return out


def table(cases: Sequence[Case]) -> str:
    lines = [f"{'case':<22}{'material':<10}{'predicted N':>12}{'measured N':>12}{'ratio':>8}  in"]
    for c in cases:
        lines.append(
            f"{c.name:<22}{c.material:<10}{c.predicted:>12.1f}{c.measured:>12.1f}"
            f"{c.ratio:>8.2f}  {'yes' if c.inside else 'no'}"
        )
    for material, s in by_material(cases).items():
        lines.append(
            f"{material}: {s['cases']} cases, measured/predicted {s['mean_ratio']:.2f} "
            f"± {s['std_ratio']:.2f}, {s['inside_interval']:.0%} inside the interval"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-validate", description="Predicted against measured failure loads."
    )
    parser.add_argument("cases", type=Path)
    parser.add_argument("--yaml", type=Path, help="also write the summary here")
    args = parser.parse_args(argv)
    cases = read_cases(args.cases)
    if not cases:
        print("no cases", file=sys.stderr)
        return 2
    print(table(cases))
    if args.yaml:
        args.yaml.write_text(yaml.safe_dump(by_material(cases), sort_keys=False), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
