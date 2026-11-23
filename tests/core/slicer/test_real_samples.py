"""Real files in amostras/ (not in git: third-party models). Skipped when absent."""

import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.mesh_check import check_mesh
from fea3d.core.geometry.mesh_repair import repair_mesh
from fea3d.core.geometry.regions import Region, RegionSettings, segment
from fea3d.core.geometry.tetmesh import build_tetmesh, check_tetmesh
from fea3d.core.slicer.archive import read_slicer_file
from fea3d.core.slicer.compare import compare, read_gcode_paths
from fea3d.core.slicer.gcode_markers import Dialect, Marker
from fea3d.core.slicer.gcode_reader import read_toolpath_file
from fea3d.core.slicer.model3mf import read_3mf
from fea3d.core.slicer.settings import SlicerSettings

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
#: Bambu Studio decides these while slicing a plate (no prime tower for one filament).
SET_WHEN_SLICING = {"enable_prime_tower", "filament_nozzle_map"}

SAMPLES = Path(__file__).resolve().parents[3] / "amostras"
SLICED = sorted(SAMPLES.glob("*.gcode.3mf")) if SAMPLES.is_dir() else []
PROJECTS = (
    sorted(p for p in SAMPLES.glob("*.3mf") if not p.name.endswith(".gcode.3mf"))
    if SAMPLES.is_dir()
    else []
)
MESHES = sorted(SAMPLES.glob("*.stl")) if SAMPLES.is_dir() else []


@pytest.mark.skipif(not SLICED, reason="no .gcode.3mf in amostras/")
@pytest.mark.parametrize("path", SLICED, ids=lambda p: p.name)
def test_sliced_file_has_every_marker(path):
    info = read_slicer_file(path)
    assert info.kind == "sliced 3MF"
    assert info.gcode
    for report in info.gcode.values():
        assert report.dialect in (Dialect.BAMBU, Dialect.ORCA)
        assert report.missing() == []
        if report.declared_layers is not None:
            assert report.layers == report.declared_layers
        assert "Outer wall" in report.features


@pytest.mark.skipif(not SLICED, reason="no .gcode.3mf in amostras/")
@pytest.mark.parametrize("path", SLICED, ids=lambda p: p.name)
def test_bambu_files_use_bambu_names_only(path):
    info = read_slicer_file(path)
    if "Bambu" not in info.model_metadata.get("Application", ""):
        pytest.skip("not from Bambu Studio")
    for report in info.gcode.values():
        assert report.dialect is Dialect.BAMBU
        for marker in Marker:
            assert report.count(marker, Dialect.ORCA) == 0


@pytest.mark.skipif(not PROJECTS, reason="no project .3mf in amostras/")
@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.name)
def test_project_file_has_settings_and_objects(path):
    info = read_slicer_file(path)
    assert info.kind == "project 3MF"
    assert info.settings
    assert info.mesh_files
    assert info.objects
    for obj in info.objects:
        assert obj.parts >= 1
        assert obj.filament is not None
        assert obj.plates, f"{obj.name} is on no plate"


# --- Pedido 06: geometry and settings read without losing data -----------------------------


def _xml_meshes(path: Path) -> dict[tuple[str, int], tuple[np.ndarray, int]]:
    """Vertices (float32, as stored) and triangle count of every mesh, parsed directly."""
    found = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not (name.startswith("3D/") and name.endswith(".model")):
                continue
            root = ElementTree.fromstring(archive.read(name))
            for obj in root.iter(f"{{{CORE}}}object"):
                vertices = [[float(v.get(a)) for a in "xyz"] for v in obj.iter(f"{{{CORE}}}vertex")]
                triangles = sum(1 for _ in obj.iter(f"{{{CORE}}}triangle"))
                if triangles:
                    found[(name, int(obj.get("id")))] = (
                        np.array(vertices, dtype=np.float32),
                        triangles,
                    )
    return found


@pytest.mark.skipif(not PROJECTS, reason="no project .3mf in amostras/")
@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.name)
def test_project_geometry_is_read_exactly(path):
    model = read_3mf(path)
    assert model.warnings == []
    assert model.objects
    meshes = _xml_meshes(path)
    parts = [part for obj in model.objects for part in obj.parts]
    assert len(parts) == len(meshes)
    # Bambu Studio numbers the part meshes uniquely across the 3D/Objects files.
    stored = {object_id: value for (_, object_id), value in meshes.items()}
    assert len(stored) == len(meshes)
    for obj in model.objects:
        for part in obj.parts:
            vertices, triangles = stored[part.settings.id]
            assert len(part.mesh.faces) == triangles
            # Undo the build transform: the vertices must be the stored float32 values.
            local = trimesh.transformations.transform_points(
                part.mesh.vertices, np.linalg.inv(obj.transform)
            )
            np.testing.assert_allclose(local, vertices, atol=1e-4)
        assert obj.mesh().bounds[0][2] == pytest.approx(0, abs=1e-3), "not resting on the bed"


@pytest.mark.skipif(not PROJECTS, reason="no project .3mf in amostras/")
@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.name)
def test_project_face_counts_match_the_slicer(path):
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("Metadata/model_settings.config"))
    expected = {
        int(part.get("id")): int(stat.get("face_count"))
        for part in root.iter("part")
        if (stat := part.find("mesh_stat")) is not None
    }
    model = read_3mf(path)
    found = {part.settings.id: len(part.mesh.faces) for o in model.objects for part in o.parts}
    assert found == expected


@pytest.mark.skipif(not PROJECTS, reason="no project .3mf in amostras/")
@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.name)
def test_project_objects_sit_where_the_slicer_put_them(path):
    """plate_N.json has each object's footprint on the bed (brim included)."""
    model = read_3mf(path)
    margin = float(model.settings.raw.get("brim_width", 0)) + 1
    checked = 0
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not re.fullmatch(r"Metadata/plate_\d+\.json", name):
                continue
            for box in json.loads(archive.read(name)).get("bbox_objects", []):
                lo, hi = model.object(box["name"]).mesh().bounds
                x0, y0, x1, y1 = box["bbox"]
                assert x0 - 1e-3 <= lo[0] <= x0 + margin
                assert y0 - 1e-3 <= lo[1] <= y0 + margin
                assert x1 - margin <= hi[0] <= x1 + 1e-3
                assert y1 - margin <= hi[1] <= y1 + 1e-3
                checked += 1
    if not checked:
        pytest.skip("no plate_N.json with object boxes")


@pytest.mark.skipif(not PROJECTS, reason="no project .3mf in amostras/")
@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.name)
def test_project_settings_convert_to_the_schema(path):
    model = read_3mf(path)
    raw = model.settings.raw
    for obj in model.objects:
        values = model.settings_for(obj)
        assert values.keys() >= raw.keys()  # nothing dropped
        schema = model.print_settings(obj)
        assert schema.layer_height == float(raw["layer_height"])
        assert schema.nozzle_temperature == float(values["nozzle_temperature"])
        assert values["filament_type"] == raw["filament_type"][obj.filament - 1]
        for part in obj.modifiers:
            model.print_settings(obj, part)


def _gcode_value(text: str) -> list[str]:
    return [t.strip().strip('"') for t in re.split(r"[,;]", text)]


@pytest.mark.skipif(not SLICED, reason="no .gcode.3mf in amostras/")
@pytest.mark.parametrize("path", SLICED, ids=lambda p: p.name)
def test_resolved_settings_match_the_gcode_config_block(path):
    info = read_slicer_file(path)
    resolved = SlicerSettings(info.settings).resolved()
    for report in info.gcode.values():
        compared, different = 0, []
        for key, text in report.config.items():
            # Custom G-code is escaped differently; these two are decided while slicing.
            if key not in resolved or key.endswith("gcode") or key in SET_WHEN_SLICING:
                continue
            value = resolved[key]
            joined = ",".join(map(str, value)) if isinstance(value, list) else str(value)
            compared += 1
            if _gcode_value(joined) != _gcode_value(text):
                different.append(key)
        assert different == []
        assert compared > 100


@pytest.mark.skipif(not PROJECTS, reason="no project 3MF in amostras/")
@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.name)
def test_project_objects_are_valid_solids(path):
    for obj in read_3mf(path).objects:
        report = check_mesh(obj.mesh())
        assert report.is_solid, (obj.name, report.problems())


@pytest.mark.skipif(not MESHES, reason="no STL in amostras/")
@pytest.mark.parametrize("path", MESHES, ids=lambda p: p.name)
def test_real_stl_is_repaired_without_moving_the_surface(path):
    mesh = trimesh.load(path, process=False)
    result = repair_mesh(mesh)
    assert result.after.is_solid, result.after.problems()
    assert not result.geometry_changed
    if result.before.volume is not None:
        assert result.after.volume == pytest.approx(result.before.volume, rel=1e-6)


TRAVEL_CASE = SAMPLES / "travel_case.3mf"
TRAVEL_CASE_GCODE = SAMPLES / "travel_case_plate_1.gcode.3mf"


@pytest.mark.skipif(
    not (TRAVEL_CASE.exists() and TRAVEL_CASE_GCODE.exists()), reason="no travel_case in amostras/"
)
def test_regions_match_the_bambu_gcode():
    """Pedido 09's acceptance test: the regions of a real part match the slicer's G-code."""
    model = read_3mf(TRAVEL_CASE)
    obj = model.object("Q-tip Case (1).stl")
    mesh = obj.mesh()
    segmentation = segment(mesh, RegionSettings.from_slicer(model.settings_for(obj)))
    agreement = compare(segmentation, read_gcode_paths(TRAVEL_CASE_GCODE, plate=1), mesh.bounds)
    # Measured 18 Nov 2026: walls 99.0 %, solid 98.4 %, infill 98.9 %, all 98.7 %.
    assert agreement.overall > 0.98
    for region in (Region.WALL, Region.SOLID, Region.INFILL):
        assert agreement.by_region[region] > 0.97, region
    # The slicer's layers are the ones the segmentation made.
    assert len(segmentation.layers) == 80


@pytest.mark.skipif(not TRAVEL_CASE_GCODE.exists(), reason="no travel_case G-code in amostras/")
def test_whole_p2s_gcode_is_read_as_a_stream():
    """Pedido 21's acceptance test: a whole P2S G-code, with the slicer's own totals."""
    toolpath = read_toolpath_file(TRAVEL_CASE_GCODE, plate=1)
    # Measured 23 Nov 2026: 79 182 lines, 71 842 segments, 9672.8 mm as declared.
    assert len(toolpath) > 70_000
    assert toolpath.deposited_length() == pytest.approx(toolpath.declared["filament_mm"], abs=0.05)
    assert toolpath.layers == toolpath.declared["layers"] == 80
    assert toolpath.nbytes < 80 * len(toolpath)
    printed = toolpath.layer >= 0
    assert np.all(np.isfinite(toolpath.width[printed]))
    assert np.all(np.isfinite(toolpath.nozzle_temperature[printed]))
    assert np.all(toolpath.speed[printed] > 0)
    assert np.all((toolpath.fan >= 0) & (toolpath.fan <= 1))
    # Every printed line type of the slicer is there.
    for feature in ("Outer wall", "Inner wall", "Sparse infill", "Internal solid infill"):
        assert toolpath.feature_mask(feature).any(), feature


@pytest.mark.skipif(not TRAVEL_CASE.exists(), reason="no travel_case in amostras/")
def test_real_part_gets_a_valid_tetrahedral_mesh():
    """Pedido 10's acceptance test: the mesh of a real part is valid."""
    model = read_3mf(TRAVEL_CASE)
    obj = model.object("Q-tip Case (1).stl")
    mesh = obj.mesh()
    segmentation = segment(mesh, RegionSettings.from_slicer(model.settings_for(obj)))
    tetmesh, _ = build_tetmesh(mesh, segmentation, edge_length=3.0)
    assert check_tetmesh(tetmesh, mesh.volume) == []
    # The regions of the elements add up close to those of the layers.
    for region, volume in tetmesh.region_volumes().items():
        assert volume == pytest.approx(segmentation.volumes()[region], rel=0.25), region


@pytest.mark.skipif(not TRAVEL_CASE.exists(), reason="no travel_case in amostras/")
def test_real_part_is_solved_from_end_to_end():
    """Pedido 13 on a real part: regions, mesh, materials, faces, solve."""
    from fea3d.core.homogenization.patterns import pattern_for_slicer
    from fea3d.core.homogenization.tables import build_table
    from fea3d.core.materials.elasticity import stiffness_matrix
    from fea3d.core.materials.library import load_library
    from fea3d.core.solver.model import element_stiffness, facets_for_faces, skfem_mesh
    from fea3d.core.solver.static import Boundary, solve_static

    model = read_3mf(TRAVEL_CASE)
    obj = model.object("Q-tip Case (1).stl")
    mesh = obj.mesh()
    values = model.settings_for(obj)
    segmentation = segment(mesh, RegionSettings.from_slicer(values))
    tetmesh, _ = build_tetmesh(mesh, segmentation, edge_length=3.0)
    bead = stiffness_matrix(load_library()["abs"].elasticity)
    pattern, _ = pattern_for_slicer(values["sparse_infill_pattern"])
    table = build_table(pattern, bead, [0.05, 0.1])
    stiffness = element_stiffness(tetmesh, bead, table(0.05))
    sk = skfem_mesh(tetmesh)
    normals, centres = mesh.face_normals, mesh.triangles_center
    bottom = np.flatnonzero((normals[:, 2] < -0.99) & (centres[:, 2] < 1e-3))
    top = np.flatnonzero((normals[:, 2] > 0.99) & (centres[:, 2] > mesh.bounds[1, 2] - 1e-3))
    conditions = [
        Boundary("fixed", facets_for_faces(sk, mesh, bottom)),
        Boundary("force", facets_for_faces(sk, mesh, top), np.array([0, 0, -20.0])),
    ]
    result = solve_static(sk, stiffness, conditions)
    assert result.notes == ()
    assert result.equilibrium_error < 1e-8
    assert 0 < result.max_displacement < 0.1
