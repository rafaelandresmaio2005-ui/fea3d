"""The N1 analysis of one object of a 3MF, from the file to the results on disk.

Stages (each reports its progress and may be stopped between steps):

1. read the 3MF and the object's settings;
2. turn the part to the requested orientation (pedido 20) and put it back on the bed;
3. regions (walls, top/bottom, infill) as the slicer prints them;
4. tetrahedral mesh with the bead axes of every element;
5. infill stiffness from the RVE tables (cached on disk);
6. element stiffness, faces of the load case, solve;
7. Tsai-Wu safety factor, critical points;
8. write ``results.yaml`` (the summary, as the project schema) and ``fields.vtu`` (every
   field, for the result maps).

Loads and supports refer to triangles of the object's surface, and forces to the part's
own axes: turning the part turns them with it.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
from annotated_types import Gt
from pydantic import Field

from fea3d.core.schemas.base import Schema
from fea3d.core.schemas.loads import LoadCase
from fea3d.core.schemas.printing import Orientation

Report = Callable[[str, float, str], None]


class Cancelled(Exception):
    """The analysis was stopped on request."""


class AnalysisRequest(Schema):
    """Everything the compute process needs, as a file it can read on its own."""

    project_3mf: str
    object: str = Field(description="object name or id in the 3MF")
    material: str = "pla"
    material_files: tuple[str, ...] = ()
    load_case: LoadCase
    orientation: Orientation = Orientation()
    edge_length: Annotated[float, Gt(0)] = Field(default=2.0, description="element size, mm")
    order: Annotated[int, Field(ge=1, le=2)] = 2
    critical_points: Annotated[int, Field(ge=1)] = 5
    rve_voxels_per_line: Annotated[float, Gt(0)] = Field(
        default=4.0, description="RVE resolution; lower only to make tests quick"
    )


@dataclass(frozen=True)
class AnalysisOutput:
    summary_file: Path
    fields_file: Path
    safety_factor: tuple[float, float, float]
    max_displacement: float
    notes: tuple[str, ...]


def rotation_matrix(orientation: Orientation) -> np.ndarray:
    """About X, then Y, then Z (fixed axes), degrees."""
    from scipy.spatial.transform import Rotation

    angles = [orientation.rx, orientation.ry, orientation.rz]
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


def run_analysis(
    request: AnalysisRequest,
    output: str | Path,
    report: Report | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> AnalysisOutput:
    """Run the analysis and write its results to the folder ``output``."""
    from fea3d.core.failure.tsai_wu import (
        TsaiWu,
        critical_points,
        element_safety,
        safety_range,
    )
    from fea3d.core.geometry.regions import RegionSettings, segment
    from fea3d.core.geometry.tetmesh import build_tetmesh
    from fea3d.core.homogenization.patterns import pattern_for_slicer
    from fea3d.core.homogenization.tables import ResultCache, build_table
    from fea3d.core.materials.elasticity import stiffness_matrix
    from fea3d.core.materials.library import load_library
    from fea3d.core.slicer.model3mf import read_3mf
    from fea3d.core.solver import static
    from fea3d.core.solver.model import (
        boundaries_for_load_case,
        element_stiffness,
        skfem_mesh,
    )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []

    def step(stage: str, fraction: float, message: str = "") -> None:
        if should_stop is not None and should_stop():
            raise Cancelled(stage)
        if report is not None:
            report(stage, fraction, message)

    step("read", 0.0, request.project_3mf)
    model = read_3mf(request.project_3mf)
    key = int(request.object) if request.object.isdigit() else request.object
    obj = model.object(key)
    values = model.settings_for(obj)
    surface = obj.mesh()
    notes += model.warnings

    step("orient", 0.05)
    R = rotation_matrix(request.orientation)
    if not np.allclose(R, np.eye(3)):
        centre = surface.bounds.mean(axis=0)
        surface = surface.copy()
        surface.vertices = (surface.vertices - centre) @ R.T + centre
        surface.vertices[:, 2] -= surface.vertices[:, 2].min()
    load_case = _turned_load_case(request.load_case, R)

    step("regions", 0.1)
    settings = RegionSettings.from_slicer(values)
    segmentation = segment(surface, settings)

    step("mesh", 0.2, f"edge length {request.edge_length:g} mm")
    tetmesh, mesh_notes = build_tetmesh(surface, segmentation, request.edge_length)
    notes += mesh_notes

    step("materials", 0.45)
    library = load_library(*request.material_files)
    material = library[request.material]
    bead = stiffness_matrix(material.elasticity)
    pattern_name = str(values.get("sparse_infill_pattern", "gyroid"))
    density_text = str(values.get("sparse_infill_density", "15%")).strip().rstrip("%")
    density = float(density_text) / 100
    pattern, pattern_note = pattern_for_slicer(pattern_name)
    if pattern_note:
        notes.append(pattern_note)
    if pattern is None or density <= 0:
        # Gibson-Ashby fallback: bending-dominated foam, E ~ density^2.
        infill = max(density, 1e-3) ** 2 * bead
        notes.append("infill stiffness from Gibson-Ashby (density squared)")
    else:
        table = build_table(
            pattern,
            bead,
            table_densities(density),
            cache=ResultCache(),
            voxels_per_line=request.rve_voxels_per_line,
        )
        infill, extrapolated = table.interpolate(density)
        if extrapolated:
            notes.append(extrapolated)
    stiffness = element_stiffness(tetmesh, bead, infill)

    step("solve", 0.55, f"{len(tetmesh)} elements")
    mesh = skfem_mesh(tetmesh)
    boundaries = boundaries_for_load_case(mesh, surface, load_case)
    result = static.solve_static(mesh, stiffness, boundaries, request.order)
    notes += result.notes

    step("safety", 0.9)
    criterion = TsaiWu.from_strength(material.strength, material.interlayer_bond_factor)
    safety = element_safety(
        result.stress, tetmesh.axes, tetmesh.regions, tetmesh.cross_ply, criterion, bead, infill
    )
    centroids = tetmesh.centroids
    points = critical_points(safety, centroids, tetmesh.regions, request.critical_points)
    minimum = float(np.min(safety.safety_factor))
    sf_range = safety_range(minimum, material.calibrated) if math.isfinite(minimum) else None

    step("write", 0.95)
    fields_file = output / "fields.vtu"
    _write_fields(fields_file, tetmesh, result, safety)
    summary_file = output / "results.yaml"
    _write_summary(summary_file, request, result, safety, points, sf_range, notes)
    step("done", 1.0)
    return AnalysisOutput(
        summary_file,
        fields_file,
        sf_range or (math.inf, math.inf, math.inf),
        result.max_displacement,
        tuple(notes),
    )


def table_densities(density: float) -> list[float]:
    """The table densities around ``density`` (two below and above when there are)."""
    from fea3d.core.homogenization.tables import DEFAULT_DENSITIES

    grid = list(DEFAULT_DENSITIES)
    below = [d for d in grid if d <= density][-2:]
    above = [d for d in grid if d >= density][:2]
    chosen = sorted(set(below + above))
    if len(chosen) < 2:
        chosen = grid[:2] if density < grid[0] else grid[-2:]
    return chosen


def _turned_load_case(load_case: LoadCase, R: np.ndarray) -> LoadCase:
    if np.allclose(R, np.eye(3)):
        return load_case
    loads = []
    for load in load_case.loads:
        if load.type == "force":
            turned = R @ np.array(load.force, dtype=float)
            load = load.model_copy(update={"force": tuple(float(f) for f in turned)})
        loads.append(load)
    supports = []
    for support in load_case.supports:
        if support.type == "fixed" and not all(support.axes):
            # The orientations are quarter turns: each part axis lands on a global one.
            axes = [False, False, False]
            for a in range(3):
                if support.axes[a]:
                    axes[int(np.argmax(np.abs(R[:, a])))] = True
            support = support.model_copy(update={"axes": tuple(axes)})
        supports.append(support)
    return load_case.model_copy(update={"loads": tuple(loads), "supports": tuple(supports)})


def _write_fields(path: Path, tetmesh, result, safety) -> None:
    import meshio

    from fea3d.core.failure.tsai_wu import COMPONENTS

    nodes = tetmesh.nodes
    u = result.nodal_displacement[: len(nodes)]
    sf = np.where(np.isfinite(safety.safety_factor), safety.safety_factor, 1e6)
    cell_data = {
        "region": [tetmesh.regions.astype(np.int32)],
        "safety_factor": [sf],
        "von_mises": [result.von_mises],
        "stress_global": [result.stress],
        "failure_mode": [safety.mode.astype(np.int32)],
        "axis_1": [tetmesh.axes[:, :, 0]],
    }
    for k, name in enumerate(COMPONENTS):
        cell_data[name] = [safety.local_stress[:, k]]
    meshio.write(
        path,
        meshio.Mesh(
            nodes,
            [("tetra", tetmesh.tets)],
            point_data={"displacement": u, "displacement_magnitude": np.linalg.norm(u, axis=1)},
            cell_data=cell_data,
        ),
    )


def _write_summary(path, request, result, safety, points, sf_range, notes) -> None:
    import yaml

    from fea3d.core.geometry.regions import Region

    region_names = {Region.WALL: "walls", Region.SOLID: "top_bottom", Region.INFILL: "infill"}
    summary = {
        "load_case": request.load_case.name,
        "orientation": [request.orientation.rx, request.orientation.ry, request.orientation.rz],
        "safety_factor": None
        if sf_range is None
        else {"low": sf_range[0], "nominal": sf_range[1], "high": sf_range[2]},
        "max_displacement_mm": result.max_displacement,
        "max_von_mises_mpa": float(result.von_mises.max()),
        "max_s33_mpa": float(safety.local_stress[:, 2].max()),
        "equilibrium_error": result.equilibrium_error,
        "critical_points": [
            {
                "position_mm": [float(v) for v in p.position],
                "region": region_names[p.region],
                "safety_factor": p.safety_factor,
                "mode": p.mode,
                "local_stress_mpa": [float(v) for v in p.local_stress],
            }
            for p in points
        ],
        "notes": list(notes),
        "fields_file": "fields.vtu",
    }
    path.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
