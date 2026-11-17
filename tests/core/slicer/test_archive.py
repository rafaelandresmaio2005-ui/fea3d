"""Reading 3MF projects, sliced .gcode.3mf and plain G-code."""

import json

import pytest

from fea3d.core.slicer.archive import SlicerFileError, read_slicer_file
from fea3d.core.slicer.gcode_markers import Dialect


def test_sliced_3mf(sliced_3mf):
    info = read_slicer_file(sliced_3mf)
    assert info.kind == "sliced 3MF"
    assert info.model_metadata == {
        "Application": "BambuStudio-02.08.04.57",
        "Title": "Test part",
        "Designer": "Someone",
    }
    assert info.printer_model == "Bambu Lab P2S"
    assert info.settings_source == "Metadata/project_settings.config"
    assert info.settings["nozzle_temperature"] == ["220"] * 18
    assert [(p.index, p.gcode_file) for p in info.plates] == [
        (1, "Metadata/plate_1.gcode"),
        (2, None),
    ]
    assert [o.name for o in info.objects] == ["bracket.stl"]
    assert info.filaments_used == [{"id": "1", "type": "PLA", "used_m": "1.50", "used_g": "4.47"}]
    assert list(info.gcode) == ["Metadata/plate_1.gcode"]
    assert info.gcode["Metadata/plate_1.gcode"].dialect is Dialect.BAMBU
    assert "Metadata/plate_1.png" in [e.name for e in info.entries]


def test_project_3mf_with_modifier(project_3mf):
    info = read_slicer_file(project_3mf)
    assert info.kind == "project 3MF"
    assert info.model_metadata["Application"] == "OrcaSlicer-2.3.1"
    assert info.mesh_files == ["3D/Objects/object_1.model"]
    assert info.gcode == {}
    (obj,) = info.objects
    assert obj.name == "bracket.stl"
    assert obj.parts == 2
    assert obj.overrides == {
        "sparse_infill_density": "40%",
        "modifier_part 'Generic-Cube'": "",
        "modifier_part 'Generic-Cube': wall_loops": "5",
    }
    assert obj.filament == 1
    assert obj.plates == [1]


def test_plain_gcode(orca_gcode):
    info = read_slicer_file(orca_gcode)
    assert info.kind == "G-code"
    assert info.entries == []
    assert info.settings_source == "G-code config block"
    assert info.printer_model == "Generic Klipper Printer"
    assert info.gcode["part.gcode"].dialect is Dialect.ORCA


def test_settings_fall_back_to_the_gcode_config_block(make_zip, bambu_text, model_xml):
    path = make_zip(
        "old.gcode.3mf",
        {
            "3D/3dmodel.model": model_xml.format(application="BambuStudio"),
            "Metadata/plate_1.gcode": bambu_text,
        },
    )
    info = read_slicer_file(path)
    assert info.settings_source == "G-code config block"
    assert info.settings["wall_loops"] == "2"


def test_errors(tmp_path, make_zip):
    with pytest.raises(SlicerFileError, match="does not exist"):
        read_slicer_file(tmp_path / "missing.3mf")

    text = tmp_path / "notes.txt"
    text.write_text("hello")
    with pytest.raises(SlicerFileError, match="neither a 3MF"):
        read_slicer_file(text)

    with pytest.raises(SlicerFileError, match="not a 3MF"):
        read_slicer_file(make_zip("photos.zip", {"a.jpg": b"x"}).rename(tmp_path / "photos.3mf"))

    bad_json = make_zip(
        "bad.3mf", {"3D/3dmodel.model": "<model/>", "Metadata/project_settings.config": "{oops"}
    )
    with pytest.raises(SlicerFileError, match="not valid JSON"):
        read_slicer_file(bad_json)

    bad_xml = make_zip("bad_xml.3mf", {"3D/3dmodel.model": "<model"})
    with pytest.raises(SlicerFileError, match="not valid XML"):
        read_slicer_file(bad_xml)

    not_object = make_zip(
        "list.3mf",
        {"3D/3dmodel.model": "<model/>", "Metadata/project_settings.config": json.dumps([1])},
    )
    with pytest.raises(SlicerFileError, match="settings object"):
        read_slicer_file(not_object)
