"""Calibrate a material from tests (pedido 36), and use it at its service conditions (37).

**Calibration.** Tensile tests (:mod:`fea3d.lab.analysis`) in three directions give the
moduli and strengths along the bead (1), across it in the layer (2) and across the
layers (3). :func:`calibrate` takes a base material and the test results by direction
and returns a new material with:

- E1, E2, E3 = the mean moduli measured (the other constants scaled with them);
- Xt, Yt, Zt = the characteristic strengths (5 % fractile) times the reduction factors,
  or the mean when there are fewer than 3 specimens (and then it stays "not calibrated");
- the measured statistics kept in ``calibration`` (mean, spread, count, fractile), which
  the safety factor's interval uses (pedido 38).

:func:`save_user_material` adds or replaces it in the user's library (a YAML file next
to the app's preferences), which the app reads after the default one.

**Service conditions.** :func:`at_service` scales stiffness and strength to a
temperature and a relative humidity, from the material's ``service`` points (piecewise
linear, clamped). The library's values are provisional literature values.
"""

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import yaml

from fea3d.core.schemas.material import (
    Calibration,
    Material,
    Measured,
    ReductionFactors,
)

DIRECTIONS = {"1": ("E1", "Xt"), "2": ("E2", "Yt"), "3": ("E3", "Zt")}


def user_library_path() -> Path:
    """The user's material file, in FEA3D's folder of user data (:mod:`fea3d.paths`)."""
    from fea3d.paths import user_data

    return user_data() / "materials.yaml"


def _measured(values: Sequence[float]) -> Measured:
    from fea3d.lab.analysis import statistic

    s = statistic(values)
    std = 0.0 if not np.isfinite(s.std) else s.std
    char = s.characteristic if np.isfinite(s.characteristic) else None
    return Measured(mean=s.mean, std=std, count=s.count, characteristic=char)


def calibrate(
    base: Material,
    tests: Mapping[str, Sequence],
    new_id: str,
    name: str,
    reductions: ReductionFactors | None = None,
    source: str = "",
) -> Material:
    """``base`` with the moduli and strengths of ``tests`` ({"1"|"2"|"3": [TestResult]})."""
    reductions = reductions or ReductionFactors()
    measured: dict[str, Measured] = {}
    elastic = base.elasticity.model_dump()
    strength = base.strength.model_dump()
    complete = True
    for direction, results in tests.items():
        if direction not in DIRECTIONS or not results:
            continue
        modulus_key, strength_key = DIRECTIONS[direction]
        moduli = _measured([r.modulus for r in results])
        strengths = _measured([r.strength for r in results])
        measured[modulus_key] = moduli
        measured[strength_key] = strengths
        ratio = moduli.mean / elastic[modulus_key]
        elastic[modulus_key] = moduli.mean
        # Shear moduli follow the moduli they share (a first estimate until shear tests).
        for shear, pair in (("G12", "12"), ("G13", "13"), ("G23", "23")):
            if direction in pair:
                elastic[shear] *= ratio**0.5
        if strengths.characteristic is None:
            complete = False
            value = strengths.mean
        else:
            value = strengths.characteristic
        strength[strength_key] = value * reductions.total
    missing = [d for d in DIRECTIONS if d not in tests or not tests[d]]
    calibration = Calibration(
        measured=measured,
        reductions=reductions,
        source=source,
        date=dt.date.today().isoformat(),
    )
    return base.model_copy(
        update={
            "id": new_id,
            "name": name,
            "calibrated": complete and not missing,
            "elasticity": type(base.elasticity)(**elastic),
            "strength": type(base.strength)(**strength),
            "calibration": calibration,
        }
    )


def save_user_material(material: Material, path: str | Path | None = None) -> Path:
    """Add or replace ``material`` (by id) in the user's library file."""
    from fea3d.core.materials.elasticity import stability_problems

    if problems := stability_problems(material.elasticity):
        raise ValueError("the calibrated material is not stable: " + "; ".join(problems))
    path = Path(path) if path is not None else user_library_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"materials": []}
    if path.exists():
        data = yaml.safe_load(path.read_text("utf-8")) or {"materials": []}
    entries = [m for m in data.get("materials", []) if m.get("id") != material.id]
    entries.append(material.model_dump(mode="json", exclude_none=True))
    data["materials"] = entries
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def strength_cov(material: Material) -> float | None:
    """The largest coefficient of variation of the measured strengths, if measured."""
    if material.calibration is None:
        return None
    covs = [m.cov for key, m in material.calibration.measured.items() if key in ("Xt", "Yt", "Zt")]
    return max(covs) if covs else None


# ----- service conditions (pedido 37) -----


def _factor(points, at: float) -> tuple[float, float]:
    if not points:
        return 1.0, 1.0
    xs = [p.at for p in points]
    stiffness = float(np.interp(at, xs, [p.stiffness for p in points]))
    strength = float(np.interp(at, xs, [p.strength for p in points]))
    return stiffness, strength


def service_factors(material: Material, temperature: float, humidity: float) -> tuple[float, float]:
    """(stiffness, strength) factors at ``temperature`` °C and ``humidity`` % RH."""
    t_stiff, t_strength = _factor(material.service.temperature, temperature)
    h_stiff, h_strength = _factor(material.service.humidity, humidity)
    return t_stiff * h_stiff, t_strength * h_strength


def at_service(material: Material, temperature: float = 23.0, humidity: float = 0.0) -> Material:
    """``material`` with its moduli and strengths scaled to the service conditions."""
    stiff, strong = service_factors(material, temperature, humidity)
    if stiff == 1.0 and strong == 1.0:
        return material
    elastic = {
        k: (v * stiff if k.startswith(("E", "G")) else v)
        for k, v in material.elasticity.model_dump().items()
    }
    strength = {k: v * strong for k, v in material.strength.model_dump().items()}
    return material.model_copy(
        update={
            "elasticity": type(material.elasticity)(**elastic),
            "strength": type(material.strength)(**strength),
        }
    )
