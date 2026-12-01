"""The N1 analysis of one object of a 3MF, from the file to the results on disk.

Stages (each reports its progress and may be stopped between steps):

1. read the 3MF and the object's settings;
2. turn the part to the requested orientation (pedido 20) and put it back on the bed;
3. regions (walls, top/bottom, infill) as the slicer prints them;
4. tetrahedral mesh with the bead axes of every element;
5. infill stiffness from the RVE tables (cached on disk);
6. element stiffness, then for each load case (pedido 26: several per project, on the
   same mesh) its faces and bolts, solve;
7. Tsai-Wu safety factor, critical points;
8. write ``results.yaml`` (the summary, as the project schema) and ``fields.vtu`` (every
   field, for the result maps). With several load cases each gets its own folder in
   ``cases/``, and the top level holds the governing one (the lowest safety factor) with
   the list of all of them.

Loads and supports refer to triangles of the object's surface, and forces to the part's
own axes: turning the part turns them with it.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from annotated_types import Gt
from pydantic import Field, model_validator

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
    load_case: LoadCase | None = None
    #: Several load cases (pedido 26); ``load_case`` alone is the same as one here.
    load_cases: tuple[LoadCase, ...] = ()
    orientation: Orientation = Orientation()
    #: Service conditions (pedido 37): the material is scaled to them.
    service_temperature: float = Field(default=23.0, description="°C")
    humidity: float = Field(default=0.0, ge=0, le=100, description="% relative humidity")
    #: N1 (regions from the settings, tetrahedra) or N2 (the G-code in voxels, bricks).
    level: Literal["n1", "n2"] = "n1"
    #: N2: the sliced plate (.gcode or .gcode.3mf) and, for a .gcode.3mf, its plate.
    gcode: str | None = None
    plate: int | None = None
    #: N2: soften the layer interfaces by their healing, from a thermal history (35).
    healing: bool = False
    #: Slicer settings to change from the 3MF's, by name (pedido 27: e.g. wall_loops,
    #: sparse_infill_density), as the slicer writes them.
    settings: dict[str, str] = Field(default_factory=dict)
    edge_length: Annotated[float, Gt(0)] = Field(default=2.0, description="element size, mm")
    order: Annotated[int, Field(ge=1, le=2)] = 2
    critical_points: Annotated[int, Field(ge=1)] = 5
    rve_voxels_per_line: Annotated[float, Gt(0)] = Field(
        default=4.0, description="RVE resolution; lower only to make tests quick"
    )

    @model_validator(mode="after")
    def _some_load_case(self):
        if self.load_case is None and not self.load_cases:
            raise ValueError("the analysis needs a load case")
        names = [case.name for case in self.cases]
        if len(set(names)) != len(names):
            raise ValueError("load case names must differ")
        return self

    @property
    def cases(self) -> tuple[LoadCase, ...]:
        return self.load_cases or (self.load_case,)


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
        safety_range,
    )
    from fea3d.core.geometry.regions import RegionSettings, segment
    from fea3d.core.geometry.tetmesh import build_tetmesh
    from fea3d.core.homogenization.patterns import pattern_for_slicer
    from fea3d.core.homogenization.tables import ResultCache, build_table
    from fea3d.core.materials.calibration import strength_cov
    from fea3d.core.materials.elasticity import stiffness_matrix
    from fea3d.core.materials.library import load_library
    from fea3d.core.slicer.model3mf import read_3mf
    from fea3d.core.solver import static
    from fea3d.core.solver.model import (
        boundaries_for_load_case,
        element_stiffness,
        region_fractions,
        region_stiffness,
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
    values = {**model.settings_for(obj), **request.settings}
    surface = obj.mesh()
    notes += model.warnings

    step("orient", 0.05)
    R = rotation_matrix(request.orientation)
    if not np.allclose(R, np.eye(3)):
        centre = surface.bounds.mean(axis=0)
        surface = surface.copy()
        surface.vertices = (surface.vertices - centre) @ R.T + centre
        surface.vertices[:, 2] -= surface.vertices[:, 2].min()
    cases = [_turned_load_case(case, R) for case in request.cases]

    if request.level == "n2":
        from fea3d.compute.n2 import run_n2, write_fields
        from fea3d.core.materials.library import load_library as library_of
        from fea3d.core.solver.static import SolverError

        if not np.allclose(R, np.eye(3)):
            raise SolverError("N2 analyses the part as the G-code prints it: no orientation")
        material = _service_material(
            library_of(*request.material_files)[request.material], request, notes
        )
        solved, mesh, regions, mass = run_n2(request, surface, material, cases, step, notes)
        inputs = _inputs(request, obj, material, values, len(mesh))
        inputs["level"] = "N2"
        inputs["gcode"] = Path(request.gcode).name
        return _write_outputs(
            output,
            request,
            solved,
            lambda path, result, safety: write_fields(path, mesh, regions, result, safety),
            mass,
            inputs,
            step,
        )

    step("regions", 0.1)
    settings = RegionSettings.from_slicer(values)
    segmentation = segment(surface, settings)

    step("mesh", 0.2, f"edge length {request.edge_length:g} mm")
    tetmesh, mesh_notes = build_tetmesh(surface, segmentation, request.edge_length)
    notes += mesh_notes

    step("materials", 0.45)
    library = load_library(*request.material_files)
    material = _service_material(library[request.material], request, notes)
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
    parts = region_stiffness(tetmesh, bead, infill)
    shares = region_fractions(tetmesh)

    mesh = skfem_mesh(tetmesh)
    criterion = TsaiWu.from_strength(material.strength, material.interlayer_bond_factor)
    centroids = tetmesh.centroids
    solved = []
    for k, load_case in enumerate(cases):
        share = 0.35 / len(cases)
        name = load_case.name
        step("solve", 0.55 + k * share, f"{name}: {len(tetmesh)} elements")
        boundaries = boundaries_for_load_case(mesh, surface, load_case)
        result = static.solve_static(mesh, stiffness, boundaries, request.order)
        step("safety", 0.55 + (k + 0.8) * share, name)
        safety, governing = mixed_safety(
            result.stress, tetmesh, stiffness, parts, shares, criterion, bead, infill
        )
        points = critical_points(safety, centroids, governing, request.critical_points)
        minimum = float(np.min(safety.safety_factor))
        sf_range = (
            safety_range(minimum, material.calibrated, strength_cov(material))
            if math.isfinite(minimum)
            else None
        )
        case_notes = notes + list(result.notes) + _bolt_notes(surface, load_case)
        solved.append((load_case, result, safety, points, sf_range, case_notes))

    step("write", 0.95)
    mass = _mass(tetmesh, density, material.density)
    inputs = _inputs(request, obj, material, values, len(tetmesh))

    return _write_outputs(
        output,
        request,
        solved,
        lambda path, result, safety: _write_fields(path, tetmesh, result, safety),
        mass,
        inputs,
        step,
    )


def _write_outputs(output, request, solved, write_fields, mass, inputs, step) -> AnalysisOutput:
    """Each load case in its folder (when there are several), the governing one on top."""

    def nominal(entry) -> float:
        return math.inf if entry[4] is None else entry[4][1]

    governing = min(range(len(solved)), key=lambda k: nominal(solved[k]))
    listing = []
    if len(solved) > 1:
        for k, (load_case, result, safety, points, sf_range, case_notes) in enumerate(solved):
            folder = output / "cases" / f"{k + 1:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            write_fields(folder / "fields.vtu", result, safety)
            _write_summary(
                folder / "results.yaml", request, load_case, result, safety, points, sf_range,
                case_notes, mass=mass, inputs=inputs,
            )  # fmt: skip
            listing.append(
                {
                    "name": load_case.name,
                    "folder": f"cases/{k + 1:02d}",
                    "safety_factor": None if sf_range is None else sf_range[1],
                    "max_displacement_mm": result.max_displacement,
                }
            )
    load_case, result, safety, points, sf_range, case_notes = solved[governing]
    fields_file = output / "fields.vtu"
    write_fields(fields_file, result, safety)
    summary_file = output / "results.yaml"
    _write_summary(
        summary_file,
        request,
        load_case,
        result,
        safety,
        points,
        sf_range,
        case_notes,
        listing,
        mass=mass,
        inputs=inputs,
    )
    step("done", 1.0)
    return AnalysisOutput(
        summary_file,
        fields_file,
        sf_range or (math.inf, math.inf, math.inf),
        result.max_displacement,
        tuple(case_notes),
    )


#: Slicer settings the report shows (pedido 29).
REPORT_SETTINGS = (
    "layer_height",
    "wall_loops",
    "top_shell_layers",
    "bottom_shell_layers",
    "sparse_infill_density",
    "sparse_infill_pattern",
    "nozzle_diameter",
)


def _inputs(request, obj, material, values, elements: int) -> dict:
    """What went into the analysis, for the report."""
    return {
        "project": Path(request.project_3mf).name,
        "object": obj.name,
        "material": {
            "id": material.id,
            "name": material.name,
            "calibrated": material.calibrated,
            "E1_mpa": material.elasticity.E1,
            "E2_mpa": material.elasticity.E2,
            "E3_mpa": material.elasticity.E3,
            "Xt_mpa": material.strength.Xt,
            "Zt_mpa": material.strength.Zt,
        },
        "slicer": {k: str(values[k]) for k in REPORT_SETTINGS if k in values},
        "mesh": {
            "edge_length_mm": request.edge_length,
            "order": request.order,
            "elements": elements,
        },
        "load_cases": [_describe_case(case) for case in request.cases],
    }


def _describe_case(case: LoadCase) -> dict:
    def force(v) -> str:
        return "(" + ", ".join(f"{float(x):g}" for x in v) + ") N"

    items = []
    for s in case.supports:
        kind = "fixed" if s.type == "fixed" else "sliding"
        axes = (
            ""
            if s.type != "fixed" or all(s.axes)
            else " " + "".join("xyz"[i] for i in range(3) if s.axes[i])
        )
        items.append({"name": s.name, "kind": kind + axes, "value": "", "faces": len(s.faces)})
    for load in case.loads:
        value = force(load.force) if load.type == "force" else f"{float(load.pressure):g} MPa"
        items.append(
            {"name": load.name, "kind": load.type, "value": value, "faces": len(load.faces)}
        )
    for bolt in case.bolts:
        value = "holds" if bolt.holds else force(bolt.force)
        if bolt.preload:
            value += f", preload {float(bolt.preload):g} N"
        items.append({"name": bolt.name, "kind": "bolt", "value": value, "faces": len(bolt.faces)})
    return {"name": case.name, "items": items}


#: Share of an element below which a region it holds is left out of its safety factor
#: (one of the 20 sample points is 5 %).
MIN_SHARE = 0.05


def mixed_safety(stress, tetmesh, stiffness, parts, shares, criterion, bead, infill):
    """Safety factor of every element, worst over the regions it holds.

    The regions of a mixed element strain together (as in its stiffness): the strain is
    the element's stress through its mixed stiffness, and each region's stress is its own
    stiffness times that strain; each region is checked with its own axes and strengths.
    Returns the safety and the region that governs each element.
    """
    from fea3d.core.failure.tsai_wu import ElementSafety, element_safety
    from fea3d.core.geometry.regions import Region

    regions = np.asarray(tetmesh.regions)
    if tetmesh.region_axes is None:
        safety = element_safety(
            stress, tetmesh.axes, regions, tetmesh.cross_ply, criterion, bead, infill
        )
        return safety, regions
    strain = np.linalg.solve(stiffness, stress[..., None])[..., 0]
    sf = np.full(len(stress), np.inf)
    local = np.zeros_like(stress)
    mode = np.zeros(len(stress), dtype=np.int64)
    governing = regions.copy()
    for k, region in enumerate((Region.WALL, Region.SOLID, Region.INFILL)):
        present = (shares[:, k] >= MIN_SHARE) | (regions == region)
        if not present.any():
            continue
        own = np.einsum("mij,mj->mi", parts[k][present], strain[present])
        cross = (
            np.asarray(tetmesh.tall)[present]
            if region == Region.SOLID
            else np.zeros(int(present.sum()), bool)
        )
        part = element_safety(
            own,
            tetmesh.region_axes[present, k],
            np.full(int(present.sum()), int(region)),
            cross,
            criterion,
            bead,
            infill,
        )
        index = np.flatnonzero(present)
        worse = part.safety_factor < sf[index]
        chosen = index[worse]
        sf[chosen] = part.safety_factor[worse]
        local[chosen] = part.local_stress[worse]
        mode[chosen] = part.mode[worse]
        governing[chosen] = int(region)
    return ElementSafety(sf, local, mode), governing


def _service_material(material, request, notes: list[str]):
    """The material at the request's temperature and humidity (pedido 37)."""
    from fea3d.core.materials.calibration import at_service, service_factors

    stiff, strong = service_factors(material, request.service_temperature, request.humidity)
    if (stiff, strong) != (1.0, 1.0):
        notes.append(
            f"at {request.service_temperature:g} °C and {request.humidity:g} % RH: stiffness "
            f"x{stiff:.2f}, strength x{strong:.2f}"
            + (" (provisional values)" if material.service.provisional else "")
        )
    return at_service(material, request.service_temperature, request.humidity)


def _mass(tetmesh, infill_density: float, density: float) -> float:
    """Grams of plastic: walls and top/bottom solid, the infill at its density (each
    element by its share of each region)."""
    from fea3d.core.solver.model import region_fractions

    volumes = tetmesh.volumes()
    shares = region_fractions(tetmesh)
    plastic = float((volumes * (shares[:, 0] + shares[:, 1] + infill_density * shares[:, 2])).sum())
    return float(plastic * density * 1e6)  # t/mm³ -> g/mm³


def _bolt_notes(surface, load_case: LoadCase) -> list[str]:
    """Bearing pressure of each bolt's preload under the head and the nut."""
    from fea3d.core.geometry.holes import fit_hole

    notes = []
    for bolt in load_case.bolts:
        if bolt.preload <= 0:
            continue
        hole = fit_hole(surface, bolt.faces, bolt.washer)
        for side, area in zip(("head", "nut"), hole.bearing_areas, strict=True):
            if area > 0:
                notes.append(
                    f"{bolt.name}: preload {bolt.preload:g} N on {area:.1f} mm² under the "
                    f"{side}, {bolt.preload / area:.1f} MPa"
                )
    return notes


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
    bolts = []
    for bolt in load_case.bolts:
        turned = R @ np.array(bolt.force, dtype=float)
        bolts.append(bolt.model_copy(update={"force": tuple(float(f) for f in turned)}))
    return load_case.model_copy(
        update={"loads": tuple(loads), "supports": tuple(supports), "bolts": tuple(bolts)}
    )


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


def _write_summary(
    path,
    request,
    load_case,
    result,
    safety,
    points,
    sf_range,
    notes,
    cases=(),
    mass=None,
    inputs=None,
) -> None:
    import yaml

    from fea3d.core.geometry.regions import Region

    region_names = {Region.WALL: "walls", Region.SOLID: "top_bottom", Region.INFILL: "infill"}
    summary = {
        "load_case": load_case.name,
        "orientation": [request.orientation.rx, request.orientation.ry, request.orientation.rz],
        "safety_factor": None
        if sf_range is None
        else {"low": sf_range[0], "nominal": sf_range[1], "high": sf_range[2]},
        "max_displacement_mm": result.max_displacement,
        "mass_g": mass,
        "settings": dict(request.settings),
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
    if inputs:
        summary["inputs"] = inputs
    if cases:
        summary["cases"] = list(cases)
    path.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8")
