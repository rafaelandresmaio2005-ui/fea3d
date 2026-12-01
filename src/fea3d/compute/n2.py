"""The N2 analysis of one object, from its sliced G-code (pedidos 23-25, in the app).

Same request, load cases and results as N1 (:mod:`fea3d.compute.pipeline`), but the
part is the plastic the G-code lays: the toolpath in voxels (pedido 23), one brick per
voxel with the bead direction of its lines (24), solved at scale (25). Optionally the
layer interfaces are softened by their healing (35), from a thermal history (34).

- Only the voxels inside the object's box are kept (a plate may hold other objects).
- Supports and loads go on the outer faces of the bricks that lie on the picked faces
  of the 3MF surface (as in N1; 3MF and G-code share the bed's coordinates).
- Safety: Tsai-Wu in the bead axes of each voxel, with the stress of the brick (spread
  over the voxel) divided by its fraction of plastic: the stress in the beads.
- The G-code fixes the orientation and the print settings: the request's orientation
  and settings do not apply, and bolts are not supported yet.
"""

import math
from pathlib import Path

import numpy as np

from fea3d.core.geometry.regions import Region
from fea3d.core.schemas.loads import LoadCase

#: Line types (Bambu and Orca names) and the region they count as in the results.
SOLID_FEATURES = ("top", "bottom", "solid", "bridge", "ironing")
INFILL_FEATURES = ("sparse", "infill")


def feature_regions(names) -> np.ndarray:
    """Region of each line type, by its name."""
    regions = []
    for name in names:
        low = name.lower()
        if "wall" in low or "perimeter" in low:
            regions.append(Region.WALL)
        elif any(word in low for word in SOLID_FEATURES):
            regions.append(Region.SOLID)
        elif any(word in low for word in INFILL_FEATURES):
            regions.append(Region.INFILL)
        else:
            regions.append(Region.WALL)
    return np.array(regions, dtype=np.int64)


def object_voxels(grid, surface, margin: float = 1.0) -> np.ndarray:
    """Rows of ``grid`` whose centre lies in the object's box (grown by ``margin`` mm)."""
    low, high = surface.bounds[0] - margin, surface.bounds[1] + margin
    centres = voxel_centres(grid)
    inside = np.all((centres >= low) & (centres <= high), axis=1)
    return np.flatnonzero(inside)


def voxel_centres(grid) -> np.ndarray:
    k = grid.index[:, 2]
    return np.column_stack(
        [
            grid.origin[0] + (grid.index[:, 0] + 0.5) * grid.size,
            grid.origin[1] + (grid.index[:, 1] + 0.5) * grid.size,
            (grid.z_bounds[k] + grid.z_bounds[k + 1]) / 2,
        ]
    )


def subset(grid, rows: np.ndarray):
    """The voxels ``rows`` of ``grid`` as a grid of their own."""
    from dataclasses import replace

    return replace(
        grid,
        index=grid.index[rows],
        volume=grid.volume[rows],
        mass=grid.mass[rows],
        angle=grid.angle[rows],
        coherence=grid.coherence[rows],
        feature=grid.feature[rows],
    )


def run_n2(request, surface, material, cases: list[LoadCase], step, notes: list[str]):
    """Solve every load case on the voxels of the object; the per-case tuples the
    pipeline writes: (load_case, result, safety, points, sf_range, notes), plus the
    mesh for the fields and the mass."""
    from fea3d.core.failure.tsai_wu import (
        ElementSafety,
        TsaiWu,
        critical_points,
        safety_range,
    )
    from fea3d.core.geometry.voxelize import voxelize
    from fea3d.core.materials.calibration import strength_cov
    from fea3d.core.materials.elasticity import (
        rotation_about_z,
        stiffness_matrix,
        stress_to_local,
    )
    from fea3d.core.slicer.gcode_reader import read_toolpath_file
    from fea3d.core.solver.static import Boundary, SolverError
    from fea3d.core.solver.voxel import (
        faces_on_surface,
        hex_mesh,
        outer_faces,
        solve_voxels,
        voxel_stiffness,
    )

    if not request.gcode:
        raise SolverError("N2 needs the sliced G-code of the plate (.gcode or .gcode.3mf)")
    if any(case.bolts for case in cases):
        raise SolverError("bolts are not in N2 yet: use N1 for load cases with bolts")
    if request.settings:
        notes.append("N2 uses the settings of the G-code; the changed settings do not apply")
    step("read", 0.05, Path(request.gcode).name)
    toolpath = read_toolpath_file(request.gcode, request.plate)
    step("voxels", 0.15)
    grid = voxelize(toolpath, mask=~toolpath.feature_mask("Custom"))
    rows = object_voxels(grid, surface)
    if not len(rows):
        raise SolverError("no plastic of the G-code falls on this object: is it the same plate?")
    grid = subset(grid, rows)
    mesh = hex_mesh(grid)
    bead = stiffness_matrix(material.elasticity)
    bond = None
    if request.healing:
        from fea3d.core.thermal.healing import PRESETS, InterfaceHealing
        from fea3d.core.thermal.model import (
            PrintConditions,
            ThermalMaterial,
            deposition_times,
            simulate,
            thermal_grid,
        )

        step("thermal", 0.25, "layer healing")
        healing = PRESETS.get(material.id.split("_")[0], PRESETS["pla"])
        extruding = np.asarray(toolpath.extrusion) > 0
        conditions = PrintConditions(
            nozzle=float(np.nanmedian(np.asarray(toolpath.nozzle_temperature)[extruding])),
            bed=float(np.nanmedian(np.asarray(toolpath.bed_temperature)[extruding])),
        )
        welds = InterfaceHealing(grid, healing)
        simulate(
            thermal_grid(grid),
            deposition_times(toolpath, grid),
            conditions,
            ThermalMaterial(glass_transition=healing.glass_transition),
            observers=[welds],
        )
        bond = welds.degree
        notes.append(f"layer healing: mean {bond.mean():.2f} (indicative parameters)")
    stiffness = voxel_stiffness(grid, mesh, bead, bond=bond)
    faces = outer_faces(mesh)
    tolerance = 1.5 * max(grid.size, float(np.diff(grid.z_bounds).max()))
    regions = feature_regions(grid.feature_names)[grid.feature[mesh.voxels]]
    axes = rotation_about_z(np.degrees(grid.angle[mesh.voxels]))
    fraction = np.clip(grid.fraction[mesh.voxels], 0.1, 1.0)
    interlayer = material.interlayer_bond_factor
    criterion = TsaiWu.from_strength(material.strength, interlayer)
    centres = mesh.centres
    solved = []
    for k, load_case in enumerate(cases):
        share = 0.6 / len(cases)
        step("solve", 0.35 + k * share, f"{load_case.name}: {len(mesh)} bricks")
        boundaries = []
        for support in load_case.supports:
            chosen = faces_on_surface(faces, surface, support.faces, tolerance)
            if support.type == "fixed":
                boundaries.append(Boundary("fixed", chosen, name=support.name, axes=support.axes))
            else:
                boundaries.append(Boundary("sliding", chosen, name=support.name))
        for load in load_case.loads:
            chosen = faces_on_surface(faces, surface, load.faces, tolerance)
            if load.type == "force":
                value = np.array(load.force, dtype=float)
            else:
                value = float(load.pressure)
            boundaries.append(Boundary(load.type, chosen, value, name=load.name))
        result = solve_voxels(mesh, stiffness, faces, boundaries)
        local = stress_to_local(result.stress, axes) / fraction[:, None]
        if bond is not None:
            factor = np.clip(bond[mesh.voxels], 0.05, 1.0)
            sf = np.empty(len(local))
            mode = np.empty(len(local), dtype=np.int64)
            for level in np.unique(np.round(factor, 2)):
                which = np.round(factor, 2) == level
                weld = TsaiWu.from_strength(material.strength, interlayer * level)
                sf[which] = weld.safety_factor(local[which])
                mode[which] = weld.failure_mode(local[which])
        else:
            sf = criterion.safety_factor(local)
            mode = criterion.failure_mode(local)
        safety = ElementSafety(sf, local, mode)
        points = critical_points(safety, centres, regions, request.critical_points)
        minimum = float(np.min(sf))
        cov = strength_cov(material)
        sf_range = (
            safety_range(minimum, material.calibrated, cov) if math.isfinite(minimum) else None
        )
        solved.append((load_case, result, safety, points, sf_range, notes + list(result.notes)))
    mass = float(grid.mass.sum())
    return solved, mesh, regions, mass


def write_fields(path: Path, mesh, regions, result, safety) -> None:
    """The N2 fields as the N1 ones (same names), on hexahedra."""
    import meshio

    from fea3d.core.failure.tsai_wu import COMPONENTS

    u = result.displacement
    sf = np.where(np.isfinite(safety.safety_factor), safety.safety_factor, 1e6)
    cell_data = {
        "region": [np.asarray(regions, np.int32)],
        "safety_factor": [sf],
        "von_mises": [result.von_mises],
        "stress_global": [result.stress],
        "failure_mode": [safety.mode.astype(np.int32)],
    }
    for k, name in enumerate(COMPONENTS):
        cell_data[name] = [safety.local_stress[:, k]]
    meshio.write(
        path,
        meshio.Mesh(
            mesh.nodes,
            [("hexahedron", mesh.elements)],
            point_data={"displacement": u, "displacement_magnitude": np.linalg.norm(u, axis=1)},
            cell_data=cell_data,
        ),
    )
