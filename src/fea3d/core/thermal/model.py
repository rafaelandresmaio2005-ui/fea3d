"""Transient heat conduction on the voxels of a print, switched on as the G-code lays
them down (pedido 34).

Finite volumes on the voxel grid of :mod:`fea3d.core.geometry.voxelize`: each voxel is
one temperature, with the heat capacity of its plastic; neighbouring voxels exchange
heat by conduction through their shared face; faces with no active neighbour lose heat
to the air by convection (the part fan raises ``h``); voxels of the first layer touch
the bed, held at the bed temperature through a contact conductance.

A voxel is **active** from the moment the nozzle lays its plastic, at the nozzle
temperature; before that it does not exist (no heat, no conduction). The time of each
voxel is the time the nozzle reaches it, from the toolpath: the extruding segments in
order at their own speed (travel moves and accelerations are left out, so the times
are a little short; :func:`deposition_times` can scale them to the slicer's estimate).

Time stepping is explicit (forward Euler) with the stable step of the smallest voxel,
which for 0.5 x 0.5 x 0.2 mm voxels of PLA is about a third of a second: cheap per step
(a sparse product) and no linear solve as the active set changes. Observers get every
step (pedido 35 integrates the healing of the layer interfaces with one).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from fea3d.core.geometry.voxelize import VoxelGrid


@dataclass(frozen=True)
class ThermalMaterial:
    """Of the printed plastic, in mm, s, J, K units. Defaults: PLA, indicative."""

    conductivity: float = 0.13e-3  # W/(mm K)
    density: float = 1.24e-3  # g/mm³
    specific_heat: float = 1.8  # J/(g K)
    glass_transition: float = 60.0  # °C

    @property
    def diffusivity(self) -> float:  # mm²/s
        return self.conductivity / (self.density * self.specific_heat)


@dataclass(frozen=True)
class PrintConditions:
    nozzle: float = 220.0  # °C, plastic leaving the nozzle
    bed: float = 60.0  # °C
    air: float = 30.0  # °C, around the part (the chamber)
    convection: float = 25e-6  # W/(mm² K): about 25 W/(m² K), with the part fan on
    bed_contact: float = 200e-6  # W/(mm² K), plastic on the bed sheet


@dataclass
class ThermalGrid:
    """Conductances and capacities of the voxels (built once)."""

    capacity: np.ndarray  # (M,) J/K
    conduction: sp.csr_matrix  # (M, M) W/K, symmetric, zero diagonal
    face_area: sp.csr_matrix  # (M, M) mm², the face shared by each pair
    outer_area: np.ndarray  # (M,) mm², all six faces of the voxel
    bed_area: np.ndarray  # (M,) mm², bottom face on the bed (first layer)
    volume: np.ndarray  # (M,) mm³ of the voxel cell


def thermal_grid(grid: VoxelGrid, material: ThermalMaterial = ThermalMaterial()) -> ThermalGrid:
    """Conductances between face neighbours and capacities of the voxels of ``grid``."""
    ijk = grid.index.astype(np.int64)
    m = len(ijk)
    dz = np.diff(grid.z_bounds)[ijk[:, 2]]
    dx = grid.size
    plastic = np.clip(grid.fraction, 0.0, 1.0)
    capacity = material.density * material.specific_heat * grid.volume
    span = ijk.max(axis=0) + 2
    key = ijk[:, 0] + span[0] * (ijk[:, 1] + span[1] * ijk[:, 2])
    order = np.argsort(key)
    sorted_keys = key[order]
    rows, cols, conductance, areas = [], [], [], []
    for axis in range(3):
        step = np.zeros(3, dtype=np.int64)
        step[axis] = 1
        other = ijk + step
        okey = other[:, 0] + span[0] * (other[:, 1] + span[1] * other[:, 2])
        pos = np.searchsorted(sorted_keys, okey)
        pos = np.minimum(pos, m - 1)
        found = sorted_keys[pos] == okey
        a = np.flatnonzero(found)
        b = order[pos[found]]
        if axis < 2:
            area = dx * np.minimum(dz[a], dz[b])
            distance = np.full(len(a), dx)
        else:
            area = np.full(len(a), dx * dx)
            distance = (dz[a] + dz[b]) / 2
        # The plastic in each voxel conducts; the voids of a partial voxel do not.
        share = np.sqrt(plastic[a] * plastic[b])
        g = material.conductivity * area * share / distance
        rows += [a, b]
        cols += [b, a]
        conductance += [g, g]
        areas += [area, area]
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    conduction = sp.csr_matrix((np.concatenate(conductance), (rows, cols)), shape=(m, m))
    face_area = sp.csr_matrix((np.concatenate(areas), (rows, cols)), shape=(m, m))
    outer = 2 * dx * dx + 4 * dx * dz
    bed = np.where(ijk[:, 2] == ijk[:, 2].min(), dx * dx, 0.0)
    return ThermalGrid(capacity, conduction, face_area, outer, bed, dx * dx * dz)


def deposition_times(toolpath, grid: VoxelGrid, total: float | None = None) -> np.ndarray:
    """When the nozzle lays each voxel (s from the start of the print).

    Each voxel takes the time of the extruding segment of its layer that passes
    nearest its centre. ``total``: the print time the slicer estimates, to scale to.
    """
    from scipy.spatial import cKDTree

    starts = np.asarray(toolpath.starts, float)
    ends = np.asarray(toolpath.ends, float)
    mask = np.asarray(toolpath.extrusion) > 0
    length = np.linalg.norm(ends - starts, axis=1)
    speed = np.maximum(np.asarray(toolpath.speed, float), 1e-3)
    duration = np.where(mask, length / speed, 0.0)
    finish = np.cumsum(duration)
    if total is not None and finish[-1] > 0:
        finish *= total / finish[-1]
    middle = (starts + ends) / 2
    centres = np.column_stack(
        [
            grid.origin[0] + (grid.index[:, 0] + 0.5) * grid.size,
            grid.origin[1] + (grid.index[:, 1] + 0.5) * grid.size,
            (grid.z_bounds[grid.index[:, 2]] + grid.z_bounds[grid.index[:, 2] + 1]) / 2,
        ]
    )
    times = np.full(len(grid), np.inf)
    layer_of_segment = np.searchsorted(grid.z_bounds, middle[:, 2]) - 1
    for k in np.unique(grid.index[:, 2]):
        voxels = np.flatnonzero(grid.index[:, 2] == k)
        segments = np.flatnonzero(mask & (layer_of_segment == k))
        if not len(segments):
            continue
        tree = cKDTree(middle[segments, :2])
        _, nearest = tree.query(centres[voxels, :2])
        times[voxels] = finish[segments[nearest]]
    # A voxel no segment reached (rare: a lone fringe voxel) comes with its layer.
    missing = ~np.isfinite(times)
    if missing.any():
        for k in np.unique(grid.index[missing, 2]):
            layer = grid.index[:, 2] == k
            known = times[layer & ~missing]
            times[layer & missing] = known.max() if len(known) else np.nanmax(times[~missing])
    return times


@dataclass
class ThermalResult:
    times: np.ndarray  # (steps + 1,) s
    temperature: np.ndarray  # (M,) °C at the end
    peak_after_deposition: np.ndarray  # (M,) °C, hottest reheat after the voxel cooled
    time_above_tg: np.ndarray  # (M,) s spent above the glass transition
    history: dict[int, np.ndarray] = field(default_factory=dict)  # voxel -> T per step


Observer = Callable[[float, float, np.ndarray, np.ndarray], None]  # (t, dt, T, active)


def stable_step(thermal: ThermalGrid, conditions: PrintConditions, safety: float = 0.9) -> float:
    """The largest stable explicit step: capacity over the sum of conductances out."""
    out = np.asarray(thermal.conduction.sum(axis=1)).ravel()
    out += conditions.convection * thermal.outer_area + conditions.bed_contact * thermal.bed_area
    return float(safety * np.min(thermal.capacity / np.maximum(out, 1e-300)))


def simulate(
    thermal: ThermalGrid,
    activation: np.ndarray,
    conditions: PrintConditions = PrintConditions(),
    material: ThermalMaterial = ThermalMaterial(),
    end: float | None = None,
    dt: float | None = None,
    watch: Sequence[int] = (),
    observers: Sequence[Observer] = (),
) -> ThermalResult:
    """Temperatures from the first voxel to ``end`` (default: 60 s after the last one)."""
    activation = np.asarray(activation, float)
    m = len(activation)
    dt = dt or stable_step(thermal, conditions)
    end = activation.max() + 60.0 if end is None else end
    steps = int(np.ceil((end - activation.min()) / dt))
    t = float(activation.min())
    T = np.full(m, conditions.air)
    active = np.zeros(m, dtype=bool)
    G = thermal.conduction
    A = thermal.face_area
    peak = np.full(m, -np.inf)
    cooled = np.zeros(m, dtype=bool)
    above = np.zeros(m)
    history = {v: np.empty(steps + 1) for v in watch}
    times = np.empty(steps + 1)
    order = np.argsort(activation, kind="stable")
    next_up = 0
    for n in range(steps + 1):
        while next_up < m and activation[order[next_up]] <= t:
            v = order[next_up]
            active[v] = True
            T[v] = conditions.nozzle
            next_up += 1
        a = active.astype(float)
        times[n] = t
        for v in watch:
            history[v][n] = T[v] if active[v] else np.nan
        if n == steps:
            break
        aT = a * T
        conduction = G @ aT - (G @ a) * T
        exposed = thermal.outer_area - A @ a - thermal.bed_area
        convection = conditions.convection * exposed * (conditions.air - T)
        bed = conditions.bed_contact * thermal.bed_area * (conditions.bed - T)
        T = T + dt * a * (conduction + convection + bed) / thermal.capacity
        for observer in observers:
            observer(t, dt, T, active)
        above += dt * (active & (material.glass_transition < T))
        cooled |= active & (material.glass_transition > T)
        peak = np.where(cooled, np.maximum(peak, T), peak)
        t += dt
    return ThermalResult(times, T, peak, above, history)
