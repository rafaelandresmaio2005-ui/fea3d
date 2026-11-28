"""How well each layer welds to the one below (pedido 35), from the thermal history.

Two layers bond as polymer chains cross the interface. With the reptation model
(de Gennes; Wool & O'Connor for welding) the degree of healing at constant temperature
grows as ``chi = (t / t_rep(T)) ** (1/4)`` up to 1, and over a varying temperature

    chi(t) = ( integral of dt / t_rep(T(t)) ) ** (1/4),   only while T > Tg,

with ``t_rep(T) = t_ref * a_T(T)``. The shift factor ``a_T`` is WLF (above Tg) or
Arrhenius. The interface temperature is the mean of the voxel and the one under it,
from the moment both exist.

The bond then scales the material of each voxel: the strength across the layers (Zt,
and the shears in Z) by chi, and the stiffness in Z by ``s0 + (1 - s0) chi`` (a poor
weld is weaker much sooner than it is softer). The parameters are indicative for PLA
until the calibration of pedido 36.
"""

from dataclasses import dataclass

import numpy as np

from fea3d.core.geometry.voxelize import VoxelGrid

R_GAS = 8.314462618  # J/(mol K)


@dataclass(frozen=True)
class Healing:
    """Reptation time at a reference temperature, its shift with temperature, and how
    the bond scales the stiffness. Indicative PLA values, not calibrated."""

    glass_transition: float = 60.0  # °C, no healing below
    reference_temperature: float = 220.0  # °C
    reference_time: float = 0.05  # s, reptation time at the reference temperature
    law: str = "wlf"  # "wlf" or "arrhenius"
    c1: float = 17.44  # WLF constants referred to Tg (the "universal" ones), so that
    c2: float = 51.6  # a_T = 10^(wlf(T) - wlf(Tref)), wlf(T) = -c1 (T - Tg) / (c2 + T - Tg)
    activation_energy: float = 180e3  # J/mol, for Arrhenius
    stiffness_floor: float = 0.8  # s0: stiffness in Z with no healing, relative

    def shift(self, temperature) -> np.ndarray:
        """a_T: how much slower the chains move at ``temperature`` than at the reference."""
        T = np.asarray(temperature, float)
        if self.law == "arrhenius":
            kelvin, reference = T + 273.15, self.reference_temperature + 273.15
            return np.exp(self.activation_energy / R_GAS * (1 / kelvin - 1 / reference))
        if self.law != "wlf":
            raise ValueError(f"unknown healing law '{self.law}'")

        def wlf(x):
            d = x - self.glass_transition
            return -self.c1 * d / (self.c2 + d)

        above = self.glass_transition - self.c2 + 1e-9 < T
        exponent = np.minimum(wlf(np.where(above, T, self.reference_temperature)), 300.0)
        exponent -= wlf(self.reference_temperature)
        return np.where(above, 10.0 ** np.minimum(exponent, 300.0), np.inf)

    def reptation_time(self, temperature) -> np.ndarray:
        return self.reference_time * self.shift(temperature)

    def rate(self, temperature) -> np.ndarray:
        """d(chi⁴)/dt: 1 / t_rep above Tg, 0 below."""
        T = np.asarray(temperature, float)
        above = self.glass_transition < T
        out = np.zeros_like(T)
        out[above] = 1.0 / self.reptation_time(T[above])
        return out


#: Indicative healing parameters per plastic (Tg, reference temperature, t_rep there).
PRESETS = {
    "pla": Healing(glass_transition=60.0, reference_temperature=220.0),
    "petg": Healing(glass_transition=80.0, reference_temperature=240.0),
    "abs": Healing(glass_transition=105.0, reference_temperature=250.0),
    "asa": Healing(glass_transition=100.0, reference_temperature=250.0),
}


def isothermal_healing(healing: Healing, temperature: float, seconds: float) -> float:
    if temperature <= healing.glass_transition:
        return 0.0
    return min(1.0, (seconds / float(healing.reptation_time(temperature))) ** 0.25)


def voxel_below(grid: VoxelGrid) -> np.ndarray:
    """For each voxel, the voxel under it (same i, j, layer below), or -1."""
    ijk = grid.index.astype(np.int64)
    span = ijk.max(axis=0) + 2
    key = ijk[:, 0] + span[0] * (ijk[:, 1] + span[1] * ijk[:, 2])
    below = key - span[0] * span[1]
    order = np.argsort(key)
    pos = np.minimum(np.searchsorted(key[order], below), len(key) - 1)
    found = (key[order][pos] == below) & (ijk[:, 2] > 0)
    return np.where(found, order[pos], -1)


class InterfaceHealing:
    """An observer of :func:`fea3d.core.thermal.model.simulate`: integrates the healing
    of the interface under every voxel. ``degree`` is chi (1 for voxels on the bed or
    with nothing under them: there is no layer interface there)."""

    def __init__(self, grid: VoxelGrid, healing: Healing = Healing()):
        self.healing = healing
        self.below = voxel_below(grid)
        self.has_interface = self.below >= 0
        self.integral = np.zeros(len(grid))  # integral of dt / t_rep

    def __call__(self, t: float, dt: float, T: np.ndarray, active: np.ndarray) -> None:
        v = np.flatnonzero(self.has_interface & active)
        if not len(v):
            return
        under = self.below[v]
        both = active[under]
        v, under = v[both], under[both]
        interface = (T[v] + T[under]) / 2
        self.integral[v] += dt * self.healing.rate(interface)

    @property
    def degree(self) -> np.ndarray:
        chi = np.minimum(1.0, self.integral**0.25)
        return np.where(self.has_interface, chi, 1.0)


def bond_stiffness(stiffness: np.ndarray, degree, healing: Healing = Healing()) -> np.ndarray:
    """(M, 6, 6) stiffness with the terms across the layers scaled by the bond: the Z
    row and column (normal and shears 2-3, 1-3), by s0 + (1 - s0) chi, symmetrically."""
    C = np.array(stiffness, dtype=float, copy=True)
    factor = healing.stiffness_floor + (1 - healing.stiffness_floor) * np.asarray(degree, float)
    root = np.sqrt(factor)
    scale = np.ones((len(C), 6))
    for k in (2, 3, 4):  # Voigt: s33, t23, t13
        scale[:, k] = root
    return C * scale[:, :, None] * scale[:, None, :]


def strength_factor(degree) -> np.ndarray:
    """Interlayer bond factor of each voxel for the failure criterion (Zt, R, S)."""
    return np.clip(np.asarray(degree, float), 0.0, 1.0)


def summary(degree: np.ndarray, grid: VoxelGrid) -> dict[str, float]:
    has = voxel_below(grid) >= 0
    chi = degree[has]
    if not len(chi):
        return {"interfaces": 0}
    return {
        "interfaces": len(chi),
        "mean": float(chi.mean()),
        "minimum": float(chi.min()),
        "below_half": float((chi < 0.5).mean()),
        "fully_healed": float((chi >= 1 - 1e-9).mean()),
    }


def describe(healing: Healing) -> str:
    law = "WLF" if healing.law == "wlf" else "Arrhenius"
    return (
        f"{law}, t_rep {healing.reference_time:g} s at {healing.reference_temperature:g} °C, "
        f"no healing below {healing.glass_transition:g} °C"
    )


def main(argv=None) -> int:
    """``fea3d-thermal placa.gcode.3mf``: thermal history and layer healing of a print."""
    import argparse
    import time

    from fea3d.core.geometry.voxelize import voxelize
    from fea3d.core.slicer.gcode_reader import read_toolpath_file
    from fea3d.core.thermal.model import (
        PrintConditions,
        ThermalMaterial,
        deposition_times,
        simulate,
        thermal_grid,
    )

    parser = argparse.ArgumentParser(prog="fea3d-thermal", description=main.__doc__)
    parser.add_argument("file")
    parser.add_argument("--plate", type=int)
    parser.add_argument("--size", type=float, default=0.5, help="voxel side, mm")
    parser.add_argument("--nozzle", type=float, help="°C (default: from the G-code)")
    parser.add_argument("--bed", type=float, help="°C (default: from the G-code)")
    parser.add_argument("--air", type=float, default=30.0, help="°C around the part")
    parser.add_argument("--plastic", choices=sorted(PRESETS), default="pla")
    parser.add_argument("--vtu", help="save peak temperature and healing per voxel")
    args = parser.parse_args(argv)
    start = time.perf_counter()
    toolpath = read_toolpath_file(args.file, args.plate)
    grid = voxelize(toolpath, args.size, mask=~toolpath.feature_mask("Custom"))
    extruding = np.asarray(toolpath.extrusion) > 0
    nozzle = args.nozzle or float(np.nanmedian(np.asarray(toolpath.nozzle_temperature)[extruding]))
    bed = args.bed or float(np.nanmedian(np.asarray(toolpath.bed_temperature)[extruding]))
    conditions = PrintConditions(nozzle=nozzle, bed=bed, air=args.air)
    activation = deposition_times(toolpath, grid)
    thermal = thermal_grid(grid)
    healing = PRESETS[args.plastic]
    material = ThermalMaterial(glass_transition=healing.glass_transition)
    welds = InterfaceHealing(grid, healing)
    result = simulate(thermal, activation, conditions, material, observers=[welds])
    stats = summary(welds.degree, grid)
    print(
        f"{len(grid)} voxels, {activation.max() / 60:.1f} min of printing, "
        f"{len(result.times)} steps in {time.perf_counter() - start:.0f} s"
    )
    print(f"nozzle {nozzle:g} °C, bed {bed:g} °C, air {args.air:g} °C; {describe(welds.healing)}")
    for key, value in stats.items():
        print(f"  {key}: {value:.3g}" if isinstance(value, float) else f"  {key}: {value}")
    if args.vtu:
        import pyvista as pv

        centres = np.column_stack(
            [
                grid.origin[0] + (grid.index[:, 0] + 0.5) * grid.size,
                grid.origin[1] + (grid.index[:, 1] + 0.5) * grid.size,
                (grid.z_bounds[grid.index[:, 2]] + grid.z_bounds[grid.index[:, 2] + 1]) / 2,
            ]
        )
        cloud = pv.PolyData(centres)
        cloud["healing"] = welds.degree
        cloud["reheat_peak_C"] = np.where(
            np.isfinite(result.peak_after_deposition), result.peak_after_deposition, np.nan
        )
        cloud["time_above_tg_s"] = result.time_above_tg
        cloud.save(args.vtu)
        print(args.vtu)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
