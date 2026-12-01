"""Independent semi-analytical references for printed sections (composite beam theory).

The bead constants come from the material file; rotations and averages are written here
again (not FEA3D's). Only the infill's effective stiffness is taken from FEA3D's RVE
tables, because there is no closed form for it (said so in the report).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fea3d.core.materials.library import load_library


def compliance(el) -> np.ndarray:
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / el.E1, 1 / el.E2, 1 / el.E3
    S[0, 1] = S[1, 0] = -el.nu12 / el.E1
    S[0, 2] = S[2, 0] = -el.nu13 / el.E1
    S[1, 2] = S[2, 1] = -el.nu23 / el.E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / el.G23, 1 / el.G13, 1 / el.G12
    return S


def bond_z(theta_deg: float) -> np.ndarray:
    """Stress transformation T (Voigt 11 22 33 23 13 12) for axes turned theta about z:
    sigma_global = T @ sigma_local."""
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    T = np.zeros((6, 6))
    T[0, 0], T[0, 1], T[0, 5] = c * c, s * s, -2 * c * s
    T[1, 0], T[1, 1], T[1, 5] = s * s, c * c, 2 * c * s
    T[2, 2] = 1
    T[3, 3], T[3, 4] = c, s
    T[4, 3], T[4, 4] = -s, c
    T[5, 0], T[5, 1], T[5, 5] = c * s, -c * s, c * c - s * s
    return T


def rotate_C(C_local: np.ndarray, theta_deg: float) -> np.ndarray:
    T = bond_z(theta_deg)
    # strain transform for engineering strains: eps_local = T^T eps_global
    return T @ C_local @ T.T


def moduli(C: np.ndarray) -> dict:
    S = np.linalg.inv(C)
    return {"Ex": 1 / S[0, 0], "Ey": 1 / S[1, 1], "Ez": 1 / S[2, 2],
            "Gyz": 1 / S[3, 3], "Gxz": 1 / S[4, 4], "Gxy": 1 / S[5, 5]}  # fmt: skip


class Print:
    """The regions' stiffness for a material, a print setting and the bead direction."""

    def __init__(self, material: str, materials_file: str | None = None, pattern="grid",
                 density=0.15, infill_direction=45.0, solid_direction=45.0, rve=4.0):  # fmt: skip
        files = (materials_file,) if materials_file else ()
        self.material = load_library(*files)[material]
        self.C = np.linalg.inv(compliance(self.material.elasticity))
        self.density, self.pattern = density, pattern
        self.infill_direction, self.solid_direction = infill_direction, solid_direction
        self.rve = rve
        self._infill = None

    def bead(self, theta: float) -> np.ndarray:
        return rotate_C(self.C, theta)

    def solid(self) -> np.ndarray:
        """Cross-ply solid layers: theta and theta+90, equal parts (iso-strain in plane)."""
        a = self.solid_direction
        return 0.5 * (rotate_C(self.C, a) + rotate_C(self.C, a + 90))

    def infill_local(self) -> tuple[np.ndarray, str]:
        if self._infill is None:
            from fea3d.compute.pipeline import table_densities
            from fea3d.core.homogenization.patterns import pattern_for_slicer
            from fea3d.core.homogenization.tables import ResultCache, build_table
            from fea3d.core.materials.elasticity import stiffness_matrix

            bead = stiffness_matrix(self.material.elasticity)
            pattern, _ = pattern_for_slicer(self.pattern)
            if pattern is None or self.density <= 0:
                self._infill = (max(self.density, 1e-3) ** 2 * bead, "Gibson-Ashby")
            else:
                table = build_table(pattern, bead, table_densities(self.density),
                                    cache=ResultCache(), voxels_per_line=self.rve)  # fmt: skip
                C, note = table.interpolate(self.density)
                self._infill = (C, note)
        return self._infill

    def infill(self) -> np.ndarray:
        return rotate_C(self.infill_local()[0], self.infill_direction)


@dataclass
class Rect:
    y0: float
    y1: float
    z0: float
    z1: float
    E: float  # axial modulus (along the beam)
    G: float = 0.0  # transverse shear modulus for the shear term

    @property
    def A(self):
        return (self.y1 - self.y0) * (self.z1 - self.z0)

    @property
    def yc(self):
        return (self.y0 + self.y1) / 2

    @property
    def zc(self):
        return (self.z0 + self.z1) / 2


def section_props(rects: list[Rect]) -> dict:
    EA = sum(r.E * r.A for r in rects)
    yb = sum(r.E * r.A * r.yc for r in rects) / EA
    zb = sum(r.E * r.A * r.zc for r in rects) / EA
    EIy = sum(r.E * (r.A * (r.z1 - r.z0) ** 2 / 12 + r.A * (r.zc - zb) ** 2) for r in rects)
    EIz = sum(r.E * (r.A * (r.y1 - r.y0) ** 2 / 12 + r.A * (r.yc - yb) ** 2) for r in rects)
    GA = sum(r.G * r.A for r in rects)
    return {"EA": EA, "yb": yb, "zb": zb, "EIy": EIy, "EIz": EIz, "GA": GA}


def wall_thickness(loops: int, outer=0.42, inner=0.45, h=0.2) -> float:
    sp = lambda w: w - h * (1 - math.pi / 4)  # noqa: E731
    return 0.0 if loops <= 0 else sp(outer) + (loops - 1) * sp(inner)


def flat_rect_section(pr: Print, b: float, h: float, loops=2, top=5, bottom=3, hl=0.2):
    """Rectangular b (y) x h (z) section of a bar along x, printed flat (layers in z)."""
    tw = min(wall_thickness(loops), b / 2)
    E1 = moduli(pr.bead(0))["Ex"]  # walls along x
    Gw = moduli(pr.bead(0))["Gxz"]
    sol = moduli(pr.solid())
    inf = moduli(pr.infill())
    zb, zt = min(bottom * hl, h / 2), max(h - top * hl, h / 2)
    rects = [Rect(0, tw, 0, h, E1, Gw), Rect(b - tw, b, 0, h, E1, Gw)]
    if b - 2 * tw > 0:
        rects += [Rect(tw, b - tw, 0, zb, sol["Ex"], sol["Gxz"]),
                  Rect(tw, b - tw, zt, h, sol["Ex"], sol["Gxz"])]  # fmt: skip
        if zt > zb:
            rects.append(Rect(tw, b - tw, zb, zt, inf["Ex"], inf["Gxz"]))
    return rects, {"tw": tw, "E_wall": E1, "E_solid": sol["Ex"], "E_infill": inf["Ex"]}


def standing_rect_section(pr: Print, b: float, d: float, loops=2):
    """Rectangular b (x) x d (y) section of a bar along z (standing): walls all round,
    beads horizontal, so the axial modulus is E3 in the walls; infill Ez."""
    tw = min(wall_thickness(loops), b / 2, d / 2)
    E3 = pr.material.elasticity.E3
    inf = moduli(pr.infill())
    # In the (y=x-axis, z=y-axis) naming of Rect: y in [0,b], z in [0,d]
    rects = [Rect(0, b, 0, tw, E3), Rect(0, b, d - tw, d, E3),
             Rect(0, tw, tw, d - tw, E3), Rect(b - tw, b, tw, d - tw, E3)]  # fmt: skip
    if b > 2 * tw and d > 2 * tw:
        rects.append(Rect(tw, b - tw, tw, d - tw, inf["Ez"]))
    return rects, {"tw": tw, "E_wall": E3, "E_infill": inf["Ez"]}


def timoshenko_cantilever(F, L, EI, GA=None, kappa=5 / 6):
    d = F * L**3 / (3 * EI)
    return d + (F * L / (kappa * GA) if GA else 0.0)


def tsai_wu_uniaxial(sigma: float, Xt: float, Xc: float) -> float:
    """Exact SF for a uniaxial stress along one material axis."""
    F1, F11 = 1 / Xt - 1 / Xc, 1 / (Xt * Xc)
    a, b = F11 * sigma**2, F1 * sigma
    return 2 / (b + math.sqrt(b * b + 4 * a))
