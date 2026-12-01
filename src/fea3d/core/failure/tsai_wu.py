"""Tsai-Wu failure criterion, exact safety factor and critical points.

Stresses are in the local axes of the bead (1 along the bead, 2 across it in the layer,
3 up), Voigt order (11, 22, 33, 23, 13, 12), MPa. With the strengths of the material
(all positive magnitudes):

    F1 = 1/Xt - 1/Xc, F11 = 1/(Xt Xc), the same for 2 (Y) and 3 (Z),
    F44 = 1/R^2 (23), F55 = 1/S^2 (13), F66 = 1/T^2 (12),
    F12 = -1/2 sqrt(F11 F22), and likewise F13 and F23.

The material fails when F_i s_i + F_ij s_i s_j = 1. Scaling the stress by SF gives
a SF^2 + b SF - 1 = 0 with a = F_ij s_i s_j and b = F_i s_i; the positive root is

    SF = 2 / (b + sqrt(b^2 + 4 a)),

exact also when a = 0 (SF = 1/b). (The specification of 17 Nov 2026 writes
2a / (-b + sqrt(b^2 + 4a)), which is 1/SF.)

Where the material comes from:

- **walls**: the bead strengths, the Z ones (Zt, R, S) times the interlayer bond factor;
- **solid**: the same; cross-ply elements hold layers at 0 and 90 degrees, and the safety
  factor is the smaller of the two;
- **infill**: no strengths are measured for an infill, so the bead strengths are scaled by
  how much stiffer the bead is than the infill in each direction (C_eff_ii / C_bead_ii):
  the beads strain like the infill does. A first approximation, to replace when infill
  specimens are tested.

The safety factor is reported as a range (specification: no single number): the strengths
are uncertain, ±:data:`UNCERTAINTY_UNCALIBRATED` for materials not calibrated, and the
safety factor scales exactly with them.
"""

from dataclasses import dataclass

import numpy as np

from fea3d.core.geometry.regions import Region
from fea3d.core.materials.elasticity import rotation_about_z, stress_to_local
from fea3d.core.schemas.material import Strength

#: Relative uncertainty of the strengths of a material that is not calibrated.
UNCERTAINTY_UNCALIBRATED = 0.30
#: ... and of a calibrated one, until pedido 36 gives each material its own scatter.
UNCERTAINTY_CALIBRATED = 0.10

#: Names of the stress components, Voigt order.
COMPONENTS = ("s11", "s22", "s33", "t23", "t13", "t12")
_MODES = (
    "along the bead",
    "across the bead",
    "between layers (Z)",
    "shear 2-3 (between layers)",
    "shear 1-3 (between layers)",
    "shear in the layer",
)


@dataclass(frozen=True)
class TsaiWu:
    """Strengths in the order Xt, Xc, Yt, Yc, Zt, Zc and shears R (23), S (13), T (12)."""

    tension: np.ndarray  # (3,) Xt, Yt, Zt
    compression: np.ndarray  # (3,) Xc, Yc, Zc
    shear: np.ndarray  # (3,) R, S, T

    @classmethod
    def from_strength(cls, strength: Strength, interlayer_factor: float = 1.0) -> "TsaiWu":
        """From a material; Zt, R and S are multiplied by the interlayer bond factor."""
        f = interlayer_factor
        return cls(
            np.array([strength.Xt, strength.Yt, strength.Zt * f]),
            np.array([strength.Xc, strength.Yc, strength.Zc]),
            np.array([strength.R * f, strength.S * f, strength.T]),
        )

    def scaled(self, ratios: np.ndarray) -> "TsaiWu":
        """Strengths times ``ratios`` (6,), in Voigt order."""
        ratios = np.asarray(ratios, dtype=float)
        return TsaiWu(
            self.tension * ratios[:3], self.compression * ratios[:3], self.shear * ratios[3:]
        )

    @property
    def linear(self) -> np.ndarray:
        """F_i (6,)."""
        return np.concatenate([1 / self.tension - 1 / self.compression, np.zeros(3)])

    @property
    def quadratic(self) -> np.ndarray:
        """F_ij (6, 6)."""
        diagonal = np.concatenate([1 / (self.tension * self.compression), 1 / self.shear**2])
        F = np.diag(diagonal)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            F[i, j] = F[j, i] = -0.5 * np.sqrt(diagonal[i] * diagonal[j])
        return F

    def safety_factor(self, stress: np.ndarray) -> np.ndarray:
        """Exact safety factor of each local stress (..., 6); inf where there is no stress."""
        stress = np.asarray(stress, dtype=float)
        a = np.einsum("...i,ij,...j->...", stress, self.quadratic, stress)
        b = stress @ self.linear
        denominator = b + np.sqrt(np.maximum(b**2 + 4 * a, 0))
        with np.errstate(divide="ignore"):
            return np.where(denominator > 0, 2 / np.maximum(denominator, 1e-300), np.inf)

    def failure_mode(self, stress: np.ndarray) -> np.ndarray:
        """Index (0-5) of the component that weighs most in the failure index."""
        stress = np.asarray(stress, dtype=float)
        terms = np.abs(stress * self.linear) + stress**2 * np.diag(self.quadratic)
        return np.argmax(terms, axis=-1)


def mode_name(index: int) -> str:
    return _MODES[int(index)]


@dataclass(frozen=True)
class ElementSafety:
    safety_factor: np.ndarray  # (M,)
    local_stress: np.ndarray  # (M, 6) in each element's own axes (for cross-ply: governing ply)
    mode: np.ndarray  # (M,) index of the governing component


def element_safety(
    stress: np.ndarray,
    axes: np.ndarray,
    regions: np.ndarray,
    cross_ply: np.ndarray,
    criterion: TsaiWu,
    bead_stiffness: np.ndarray,
    infill_stiffness: np.ndarray,
) -> ElementSafety:
    """Safety factor of every element from its global stress (M, 6) (see module docstring)."""
    local = stress_to_local(stress, axes)
    sf = np.full(len(stress), np.inf)
    governing = local.copy()
    beads = regions != Region.INFILL
    sf[beads] = criterion.safety_factor(local[beads])
    # The other ply of cross-ply elements: the same stress seen from axes turned 90 degrees.
    cross = beads & np.asarray(cross_ply, dtype=bool)
    if cross.any():
        turned = stress_to_local(
            local[cross], np.broadcast_to(rotation_about_z(90), (cross.sum(), 3, 3))
        )
        other = criterion.safety_factor(turned)
        worse = other < sf[cross]
        index = np.flatnonzero(cross)[worse]
        sf[index] = other[worse]
        governing[index] = turned[worse]
    infill = regions == Region.INFILL
    if infill.any():
        ratios = np.diag(infill_stiffness) / np.diag(np.asarray(bead_stiffness, dtype=float))
        infill_criterion = criterion.scaled(np.clip(ratios, 1e-6, 1))
        sf[infill] = infill_criterion.safety_factor(local[infill])
        mode = np.empty(len(stress), dtype=np.int64)
        mode[infill] = infill_criterion.failure_mode(local[infill])
        mode[~infill] = criterion.failure_mode(governing[~infill])
    else:
        mode = criterion.failure_mode(governing)
    return ElementSafety(sf, governing, mode)


@dataclass(frozen=True)
class CriticalPoint:
    element: int
    position: np.ndarray  # (3,) mm
    region: Region
    safety_factor: float
    local_stress: np.ndarray  # (6,) MPa
    mode: str


def critical_points(
    safety: ElementSafety,
    centroids: np.ndarray,
    regions: np.ndarray,
    count: int = 5,
    spacing: float | None = None,
) -> list[CriticalPoint]:
    """The ``count`` lowest safety factors, at least ``spacing`` mm apart (default: a tenth
    of the part's size), so that one hot spot is listed once."""
    if spacing is None:
        spacing = 0.1 * float(np.linalg.norm(np.ptp(centroids, axis=0)))
    order = np.argsort(safety.safety_factor, kind="stable")
    chosen: list[int] = []
    for element in order:
        if not np.isfinite(safety.safety_factor[element]) or len(chosen) == count:
            break
        if all(np.linalg.norm(centroids[element] - centroids[c]) >= spacing for c in chosen):
            chosen.append(int(element))
    return [
        CriticalPoint(
            element=e,
            position=centroids[e],
            region=Region(int(regions[e])),
            safety_factor=float(safety.safety_factor[e]),
            local_stress=safety.local_stress[e],
            mode=mode_name(safety.mode[e]),
        )
        for e in chosen
    ]


def safety_range(
    minimum: float, calibrated: bool, cov: float | None = None
) -> tuple[float, float, float]:
    """(low, nominal, high) of the part's safety factor, from the strength uncertainty.

    Pedido 38: with the measured spread of the strengths (``cov``, from the calibration),
    the interval is ±1.645 CoV (90 % of parts, normal strengths), at least the
    calibrated ±10 % (the model's own error); without measurements, ±30 %.
    """
    if cov is not None and calibrated:
        u = max(UNCERTAINTY_CALIBRATED, 1.645 * cov)
    else:
        u = UNCERTAINTY_CALIBRATED if calibrated else UNCERTAINTY_UNCALIBRATED
    u = min(u, 0.95)
    return (minimum * (1 - u), minimum, minimum * (1 + u))
