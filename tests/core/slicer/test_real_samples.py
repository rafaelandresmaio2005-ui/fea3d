"""Real slicer files in amostras/ (not in git: third-party models). Skipped when absent."""

from pathlib import Path

import pytest

from fea3d.core.slicer.archive import read_slicer_file
from fea3d.core.slicer.gcode_markers import Dialect, Marker

SAMPLES = Path(__file__).resolve().parents[3] / "amostras"
SLICED = sorted(SAMPLES.glob("*.gcode.3mf")) if SAMPLES.is_dir() else []
PROJECTS = (
    sorted(p for p in SAMPLES.glob("*.3mf") if not p.name.endswith(".gcode.3mf"))
    if SAMPLES.is_dir()
    else []
)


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
